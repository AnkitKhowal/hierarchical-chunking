# Hierarchical RAG for Handwritten Notes

Turn a folder of images (handwritten notes, scanned pages, slides) into a
searchable knowledge base you can ask questions against — all locally, no API
keys, no cloud.

- **OCR**: macOS Vision framework (handwriting-aware, built into the OS)
- **Chunking**: parent/child hierarchical splitter
- **Retrieval**: small-to-big over a FAISS index of child chunks
- **Embeddings**: `sentence-transformers/all-MiniLM-L6-v2` (≈90 MB, CPU-fast)

## Why hierarchical chunking?

Flat RAG forces a bad trade-off:

| Chunk size | Retrieval precision | LLM context quality |
| ---------- | ------------------- | ------------------- |
| Small      | High                | Poor (fragments)    |
| Large      | Low                 | Good (rich)         |

Hierarchical chunking keeps **both**:

1. Split each document into large **parents** (~200 words, paragraph-aware).
2. Split each parent into small overlapping **children** (~60 words).
3. Embed and index **children** — precise vector matching.
4. At query time, return the **parent** that owns each top child — rich context.

You pay the storage cost of the small chunks but answer with the large ones.

## Requirements

- **macOS 13+** (uses the built-in Vision framework for OCR)
- **Python 3.9+**

```bash
pip install -r requirements.txt
```

On the first run, `sentence-transformers/all-MiniLM-L6-v2` is downloaded to
`~/.cache/huggingface/`. Every subsequent run is fully offline.

The package also auto-handles SSL behind corporate proxies on macOS by
exporting your system keychain to `~/.cache/hierarchical_rag/macos_certs.pem`
— no manual cert wrangling required.

## Usage

```bash
# Ingest a directory of images, then drop into an interactive REPL.
python main.py docs/

# Inspect what was OCR'd and which child chunks matched.
python main.py docs/ --show-ocr --show-children

# Noisy handwriting? Enable the conservative spell-corrector.
python main.py docs/ --spell-correct

# Supply domain-specific vocabulary (one word per line, '#' for comments).
python main.py docs/ --spell-correct --vocab my_terms.txt
```

Example session:

```
Found 8 image(s).
Loading embedding model: sentence-transformers/all-MiniLM-L6-v2

Running OCR on 8 image(s)...
  Week 1 - DAY 1.png    conf=0.93  chars= 3610  children=20
  Week 2 - Day 1 (1).png conf=0.94  chars= 4939  children=24
  ...

Ingest done. OCR=9.6s, 27,934 chars, 128 children across 32 parents.

> how does attention work
  (1151 ms, 2 parent context(s))

  [1] score=0.575  parent=110w  image=Week 2 - Day 1 (1).png
      → The other words "push" the meaning of an ambiguous word "plant"
        into a direction in the vector space → This is similar to how
        human beings use nearby words to clear ambiguous forms ...
```

### CLI reference

| Flag                 | Default | What it does                                        |
| -------------------- | ------- | --------------------------------------------------- |
| `paths`              | —       | image files, directories, or glob patterns          |
| `--recursive`        | off     | recurse into subdirectories                         |
| `-k`                 | 3       | number of parent contexts returned per query        |
| `--parent-size`      | 200     | target words per parent chunk                       |
| `--child-size`       | 60      | target words per child chunk                        |
| `--child-overlap`    | 15      | word overlap between adjacent children              |
| `--show-children`    | off     | print the matched child sentences per result        |
| `--show-ocr`         | off     | print OCR output for each ingested image            |
| `--min-confidence`   | 0.0     | drop images whose mean OCR confidence is below this |
| `--spell-correct`    | off     | apply the conservative OCR cleanup pass             |
| `--vocab`            | —       | extra domain-specific terms for the spell-corrector |
| `--model`            | MiniLM  | any `sentence-transformers` model id                |

## Interpreting scores

Scores are cosine similarity in `[-1, 1]` (mostly `[0, 1]` in practice):

| Score        | Reading                                  |
| ------------ | ---------------------------------------- |
| `> 0.6`      | Strong topical match                     |
| `0.4 – 0.6`  | Related, probably useful context         |
| `0.3 – 0.4`  | Weak, sometimes tangential               |
| `< 0.3`      | Likely noise — the corpus may not cover this |

The **gap** between ranks matters too: a top hit at `0.57` with rank-2 at
`0.48` is a much more confident retrieval than `0.42` → `0.41`. Large gaps
indicate one clear best context; small gaps indicate the query is diffusely
spread across the corpus.

If scores are consistently low on handwritten notes, the most common culprit
is OCR noise — a single mangled keyword (e.g. `contential` vs `contextual`)
can quietly drop a score by 0.1+ because the embedder no longer recognises
the term. Pass `--spell-correct` to recover most of that loss.

## Repository layout

```
.
├── hierarchical_rag/          # library package
│   ├── __init__.py            # public API
│   ├── _bootstrap.py          # SSL / offline setup (side effects on import)
│   ├── chunker.py             # HierarchicalChunker (parent/child splitting)
│   ├── ocr.py                 # macOS Vision OCR + SpellCorrector
│   ├── retriever.py           # small-to-big retrieval over FAISS
│   └── store.py               # InMemoryDocStore, FaissVectorStore
├── docs/                      # sample handwritten notes (PNG)
├── main.py                    # single CLI entry point
├── requirements.txt
└── README.md
```

## How it works (under the hood)

1. **OCR**: each image is passed to Apple's `VNRecognizeTextRequest` with
   `setRecognitionLevel_(Accurate)` and automatic language detection.
   Bounding-box vertical gaps are used to insert paragraph breaks so the
   chunker has real structure to work with.

2. **Optional spell-correction** (`--spell-correct`): a
   `pyspellchecker`-backed pass that **preserves** acronyms (`LLM`, `MHA`),
   CamelCase (`AlexNet`, `OpenAI`), tokens with digits/punctuation, and any
   word in the domain vocabulary. Domain words are loaded with boosted
   frequency so they win ties against similar English words
   (e.g. `ambigious` → `ambiguous`, not `ambitious`).

3. **Chunking**: the text is split on blank lines into parents, then parents
   are split by sentence into overlapping children. Oversized paragraphs
   fall back to a sliding word window.

4. **Embedding + FAISS**: children are embedded with MiniLM, L2-normalised,
   and added to a `faiss.IndexFlatIP` (cosine similarity via inner product).

5. **Small-to-big retrieval**: at query time the top-N child hits are
   grouped by parent ID. Each unique parent becomes one result, scored by
   its best child match, with the list of matched children attached for
   inspection.

## Limitations

- macOS-only today (OCR depends on Apple's Vision framework). Dropping in
  another OCR backend (Tesseract, Paddle, cloud APIs) only requires
  replacing `hierarchical_rag/ocr.py::ocr_image`.
- No re-ranker and no LLM generation step: this is a retrieval layer. Wire
  the returned parent contexts into your LLM of choice.
- The spell corrector uses edit-distance + corpus frequency — it can still
  make mistakes on truly unknown words. Add those to `--vocab` as you find
  them.
