"""Hierarchical RAG over a directory of images (handwritten notes, scans, etc.).

Pipeline
--------
    PNG/JPG ──OCR (macOS Vision)──► text ──HierarchicalChunker──► children
                                                                 │
                                                    FAISS ◄──────embed
                                                                 │
                                                  query ──► small-to-big

Defaults are tuned for handwritten notes:

    parent_size   = 200 words
    child_size    =  60 words
    child_overlap =  15 words

Usage
-----
    python main.py docs/
    python main.py docs/ --show-children
    python main.py docs/ --spell-correct --show-ocr
    python main.py page1.png page2.png --recursive

Once ingested, you get an interactive REPL; type a question and see the top-k
parent chunks (with optional child matches via ``--show-children``).
"""

from __future__ import annotations

# Importing the package first runs hierarchical_rag/_bootstrap.py, which fixes
# SSL/offline config BEFORE sentence_transformers is imported.
from hierarchical_rag import (
    HierarchicalChunker,
    HierarchicalRetriever,
    OcrResult,
    SpellCorrector,
    ocr_image,
)

import argparse
import glob
import sys
import time
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np
from sentence_transformers import SentenceTransformer


# --- Built-in domain vocabulary for the optional spell corrector. ---------
# Covers ML/LLM terms plus a few plain English words missing from
# pyspellchecker's base dictionary. Users can extend with --vocab.
_DEFAULT_EXTRA_VOCAB: tuple = (
    "llm", "llms", "transformer", "transformers", "attention", "softmax",
    "tokenizer", "tokenization", "embedding", "embeddings", "encoder",
    "decoder", "relu", "sigmoid", "backprop", "backpropagation", "pretrained",
    "finetune", "finetuning", "finetuned", "lora", "qlora", "rlhf", "ppo",
    "dpo", "sft", "mha", "gqa", "mla", "kv", "mlp", "cnn", "rnn", "lstm",
    "gpu", "tpu", "fp16", "bf16", "alexnet", "resnet", "pytorch", "tensorflow",
    "huggingface", "openai", "deepseek", "anthropic", "claude", "chatgpt",
    "convolutional", "dataset", "overfit", "underfit", "epoch", "epochs",
    "perplexity", "benchmark", "benchmarks", "hyperparameter",
    "hyperparameters", "gradient", "optimizer", "optimizers",
    "neural", "neurons", "neuroscientist", "neuroscientists", "data",
    "access", "final", "multi", "ambiguous", "contextual", "contextually",
    "projection", "projections", "latent", "vector", "vectors",
)


_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".heic", ".tif", ".tiff", ".bmp", ".gif"}


# --- path helpers ---------------------------------------------------------

def expand_image_paths(patterns: Sequence[str], recursive: bool) -> List[Path]:
    """Resolve files, directories, and glob patterns to a deduped image list."""
    out: List[Path] = []
    for pat in patterns:
        p = Path(pat).expanduser()
        if p.is_file():
            if p.suffix.lower() in _IMAGE_EXTS:
                out.append(p)
            else:
                print(f"warning: skipping non-image file: {p}", file=sys.stderr)
            continue
        if p.is_dir():
            pattern = "**/*" if recursive else "*"
            for candidate in p.glob(pattern):
                if candidate.is_file() and candidate.suffix.lower() in _IMAGE_EXTS:
                    out.append(candidate)
            continue
        matches = [Path(m) for m in glob.glob(str(p), recursive=recursive)]
        image_matches = [
            m for m in matches
            if m.is_file() and m.suffix.lower() in _IMAGE_EXTS
        ]
        if not image_matches:
            print(f"warning: no images matched: {pat}", file=sys.stderr)
        out.extend(image_matches)

    seen: set = set()
    unique: List[Path] = []
    for p in out:
        rp = p.resolve()
        if rp not in seen:
            seen.add(rp)
            unique.append(p)
    return unique


def truncate(text: str, n: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= n else text[: n - 1] + "…"


# --- args -----------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Hierarchical RAG over handwritten notes (macOS Vision OCR)."
    )
    p.add_argument("paths", nargs="+",
                   help="image files, directories, or glob patterns")
    p.add_argument("--recursive", action="store_true",
                   help="recurse into subdirectories when a directory is given")
    p.add_argument("--parent-size", type=int, default=200,
                   help="target words per parent chunk (default: 200)")
    p.add_argument("--child-size", type=int, default=60,
                   help="target words per child chunk (default: 60)")
    p.add_argument("--child-overlap", type=int, default=15,
                   help="word overlap between adjacent children (default: 15)")
    p.add_argument("-k", type=int, default=3,
                   help="number of parent contexts to return per query (default: 3)")
    p.add_argument("--show-children", action="store_true",
                   help="also show the matched child sentences")
    p.add_argument("--show-ocr", action="store_true",
                   help="print the OCR text for each image during ingest")
    p.add_argument("--min-confidence", type=float, default=0.0,
                   help="skip images with mean OCR confidence below this "
                        "(0.0-1.0)")
    p.add_argument("--spell-correct", action="store_true",
                   help="run a conservative spell-correction pass on OCR "
                        "text. Preserves acronyms (LLM, MHA), CamelCase "
                        "(AlexNet), and domain vocabulary.")
    p.add_argument("--vocab", type=Path, default=None,
                   help="text file (one word per line) of extra domain terms "
                        "the spell-corrector should keep as-is. Merged with "
                        "the built-in ML vocabulary.")
    p.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2",
                   help="sentence-transformers model id")
    return p.parse_args()


# --- components -----------------------------------------------------------

def build_spell_corrector(args: argparse.Namespace) -> Optional[SpellCorrector]:
    if not args.spell_correct:
        return None
    extra: List[str] = list(_DEFAULT_EXTRA_VOCAB)
    if args.vocab:
        if not args.vocab.is_file():
            sys.exit(f"--vocab file not found: {args.vocab}")
        extra.extend(
            w.strip() for w in args.vocab.read_text(encoding="utf-8").splitlines()
            if w.strip() and not w.startswith("#")
        )
    print(f"Loading spell corrector ({len(extra)} domain terms)...")
    return SpellCorrector(extra_vocab=extra)


def build_retriever(args: argparse.Namespace) -> HierarchicalRetriever:
    print(f"Loading embedding model: {args.model}")
    model = SentenceTransformer(args.model)

    def embed(texts: Sequence[str]) -> np.ndarray:
        return np.asarray(
            model.encode(list(texts), convert_to_numpy=True,
                         show_progress_bar=False),
            dtype=np.float32,
        )

    return HierarchicalRetriever(
        embedder=embed,
        chunker=HierarchicalChunker(
            parent_size=args.parent_size,
            child_size=args.child_size,
            child_overlap=args.child_overlap,
        ),
    )


# --- flow -----------------------------------------------------------------

def _print_word_diff(before: str, after: str, max_edits: int = 8) -> None:
    edits: List[str] = []
    for bw, aw in zip(before.split(), after.split()):
        if bw != aw:
            edits.append(f"{bw!r} -> {aw!r}")
        if len(edits) >= max_edits:
            break
    print("  " + ("; ".join(edits) if edits else "(no changes)"))


def ingest(
    retriever: HierarchicalRetriever,
    images: List[Path],
    args: argparse.Namespace,
    corrector: Optional[SpellCorrector] = None,
) -> None:
    total_children = 0
    total_chars = 0
    ocr_total = 0.0
    fix_total = 0.0

    print(f"\nRunning OCR on {len(images)} image(s)...")
    for img in images:
        t0 = time.time()
        try:
            result: OcrResult = ocr_image(img)
        except Exception as e:  # noqa: BLE001
            print(f"  FAILED {img}: {e}", file=sys.stderr)
            continue
        ocr_total += time.time() - t0

        text = result.text
        if corrector is not None and text.strip():
            t1 = time.time()
            corrected = corrector.correct(text)
            fix_total += time.time() - t1
            if args.show_ocr and corrected != text:
                print(f"\n--- OCR DIFF (spell): {img} ---")
                _print_word_diff(text, corrected)
                print("--- end diff ---")
            text = corrected

        if args.show_ocr:
            print(f"\n--- OCR: {img} (conf={result.confidence:.2f}) ---")
            print(text or "(empty)")
            print("--- end OCR ---")

        if not text.strip():
            print(f"  skip (empty OCR): {img}")
            continue
        if result.confidence < args.min_confidence:
            print(
                f"  skip (low conf {result.confidence:.2f}<"
                f"{args.min_confidence}): {img}"
            )
            continue

        n = retriever.add_document(text, doc_id=str(img))
        total_children += n
        total_chars += len(text)
        print(
            f"  {img.name:<40s}  conf={result.confidence:.2f}  "
            f"chars={len(text):>5d}  children={n}"
        )

    n_parents = sum(
        1 for c in retriever.doc_store._data.values() if c.level == 1
    )
    timing = f"OCR={ocr_total:.1f}s"
    if corrector is not None:
        timing += f", spell={fix_total:.1f}s"
    print(
        f"\nIngest done. {timing}, {total_chars:,} chars, "
        f"{total_children} children across {n_parents} parents.\n"
    )


def repl(retriever: HierarchicalRetriever, args: argparse.Namespace) -> None:
    if len(retriever.doc_store) == 0:
        print("Nothing was indexed. Exiting.")
        return
    print("Type a question (blank line / 'quit' / Ctrl-D to exit).\n")
    while True:
        try:
            query = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not query or query.lower() in {"quit", "exit", "q"}:
            return

        t0 = time.time()
        results = retriever.retrieve(query, k=args.k)
        dt = (time.time() - t0) * 1000

        if not results:
            print("  (no results)\n")
            continue

        print(f"  ({dt:.0f} ms, {len(results)} parent context(s))\n")
        for rank, ctx in enumerate(results, start=1):
            src = Path(ctx.parent.doc_id).name if ctx.parent.doc_id else "?"
            print(
                f"  [{rank}] score={ctx.score:.3f}  "
                f"parent={ctx.parent.metadata.get('word_count', '?')}w  "
                f"image={src}"
            )
            print(f"      {truncate(ctx.parent.text, 280)}")
            if args.show_children:
                for c in ctx.matched_children[:3]:
                    print(f"        ↳ matched: {truncate(c.text, 160)}")
            print()


def main() -> None:
    args = parse_args()

    if sys.platform != "darwin":
        sys.exit(
            "main.py uses the macOS Vision OCR backend. Swap "
            "hierarchical_rag/ocr.py for another backend on other OSes."
        )

    images = expand_image_paths(args.paths, recursive=args.recursive)
    if not images:
        sys.exit("no image files found.")

    print(f"Found {len(images)} image(s).")
    retriever = build_retriever(args)
    corrector = build_spell_corrector(args)
    ingest(retriever, images, args, corrector=corrector)
    repl(retriever, args)


if __name__ == "__main__":
    main()
