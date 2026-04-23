"""macOS Vision OCR backend for handwritten (and printed) images.

Uses the system Vision framework via pyobjc. No model downloads, no network,
no API keys — Vision is built into macOS. Handwriting recognition is enabled
automatically when available (macOS 13+ for Latin scripts).

Public surface
--------------
    OcrResult             dataclass carrying path, text, mean confidence.
    ocr_image(path)       -> OcrResult for a single image.
    ocr_images(paths)     -> list[OcrResult] (lazy iterator-friendly input).

Implementation notes
--------------------
Recognized lines come back in Vision's inferred reading order. We turn that
into paragraph-friendly text by inserting a blank line whenever the vertical
gap between consecutive lines is much larger than the line heights on either
side — the same heuristic most document pipelines use. That gives the existing
paragraph splitter in ``chunker.py`` something real to work with.

Non-macOS platforms are guarded: importing this module succeeds but calling
any function raises ``RuntimeError`` with a clear message.
"""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Sequence

__all__ = [
    "OcrResult",
    "ocr_image",
    "ocr_images",
    "SpellCorrector",
    "clean_ocr_text",
]


@dataclass
class OcrResult:
    """Output of a single-image OCR pass.

    Attributes
    ----------
    path       : original image path.
    text       : recognized text with paragraph-style line breaks.
    confidence : mean per-observation confidence in [0, 1]. Handy for
                 filtering out images where recognition clearly failed.
    """

    path: Path
    text: str
    confidence: float


# --------------------------------------------------------------------- backend


_BACKEND_ERROR = (
    "macOS Vision OCR is only available on macOS (darwin). "
    "Install pyobjc-framework-Vision + pyobjc-framework-Quartz or plug in a "
    "different OCR backend."
)


def _require_macos() -> None:
    if sys.platform != "darwin":
        raise RuntimeError(_BACKEND_ERROR)


def _load_cg_image(path: Path):
    """Load an image file into a CoreGraphics CGImage.

    Kept in its own function so the heavy pyobjc imports happen lazily —
    users on non-macOS systems can still ``import hierarchical_rag`` without
    failing, as long as they don't call these OCR functions.
    """
    from Quartz import (  # type: ignore
        CGImageSourceCreateWithURL,
        CGImageSourceCreateImageAtIndex,
    )
    from Foundation import NSURL  # type: ignore

    url = NSURL.fileURLWithPath_(str(path))
    source = CGImageSourceCreateWithURL(url, None)
    if source is None:
        raise ValueError(f"could not open image: {path}")
    image = CGImageSourceCreateImageAtIndex(source, 0, None)
    if image is None:
        raise ValueError(f"could not decode image: {path}")
    return image


def _group_lines_into_paragraphs(observations) -> str:
    """Heuristic: insert blank line when vertical gap >> line height.

    Vision observations come with a normalized bounding box (origin at the
    bottom-left, y increases upward). We sort by y descending (top of page
    first) and insert a paragraph break whenever the gap between consecutive
    lines is bigger than ~1.5x the local line height.
    """
    # Build a list of (y_top, height, text) tuples.
    items: List[tuple] = []
    for obs in observations:
        candidate = obs.topCandidates_(1)
        if not candidate or len(candidate) == 0:
            continue
        text = candidate[0].string()
        if not text:
            continue
        bbox = obs.boundingBox()
        # bbox is CGRect: origin.(x,y) + size.(width,height), normalized [0,1]
        y = bbox.origin.y
        h = bbox.size.height
        items.append((y + h, h, text))

    if not items:
        return ""

    # Top of page first.
    items.sort(key=lambda t: -t[0])

    lines: List[str] = [items[0][2]]
    for i in range(1, len(items)):
        prev_top, prev_h, _ = items[i - 1]
        cur_top, cur_h, cur_text = items[i]
        gap = (prev_top - prev_h) - cur_top  # distance below prev line's baseline
        # Paragraph break when the gap exceeds 0.7 * average line height.
        avg_h = (prev_h + cur_h) / 2.0
        if gap > 0.7 * avg_h:
            lines.append("")  # blank line -> paragraph break
        lines.append(cur_text)

    return "\n".join(lines).strip()


def _mean_confidence(observations) -> float:
    scores: List[float] = []
    for obs in observations:
        candidate = obs.topCandidates_(1)
        if candidate and len(candidate) > 0:
            scores.append(float(candidate[0].confidence()))
    if not scores:
        return 0.0
    return sum(scores) / len(scores)


def ocr_image(path: Path | str) -> OcrResult:
    """OCR a single image file using the macOS Vision framework."""
    _require_macos()
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(p)

    # Lazy imports so non-macOS users can still import the package root.
    from Vision import (  # type: ignore
        VNImageRequestHandler,
        VNRecognizeTextRequest,
        VNRequestTextRecognitionLevelAccurate,
    )

    cg_image = _load_cg_image(p)
    handler = VNImageRequestHandler.alloc().initWithCGImage_options_(cg_image, None)

    request = VNRecognizeTextRequest.alloc().init()
    request.setRecognitionLevel_(VNRequestTextRecognitionLevelAccurate)
    request.setUsesLanguageCorrection_(True)
    # Enable automatic language detection when supported (macOS 14+). This is
    # what lets Vision pick up handwriting models for Latin scripts.
    if hasattr(request, "setAutomaticallyDetectsLanguage_"):
        request.setAutomaticallyDetectsLanguage_(True)

    success, error = handler.performRequests_error_([request], None)
    if not success:
        raise RuntimeError(f"Vision OCR failed for {p}: {error}")

    observations = request.results() or []
    text = _group_lines_into_paragraphs(observations)
    confidence = _mean_confidence(observations)
    return OcrResult(path=p, text=text, confidence=confidence)


def ocr_images(paths: Iterable[Path | str]) -> List[OcrResult]:
    """OCR multiple images. Errors on a single image propagate — fail fast."""
    _require_macos()
    return [ocr_image(p) for p in paths]


# ---------------------------------------------------------------- spell fixup
# Handwriting OCR routinely mangles ~5-10% of words. Even one bad word per
# sentence can silently drop retrieval scores by 0.1+ because the embedder no
# longer sees the expected keyword. This module provides an OPTIONAL cleanup
# pass that corrects plain English words while preserving:
#
#   * Acronyms (LLM, MHA, GQA, CNN, RLHF)
#   * CamelCase / mixed-case terms (AlexNet, OpenAI, PyTorch)
#   * Tokens that contain digits or punctuation
#   * Tokens in a user-supplied domain vocabulary (e.g. "LoRA", "transformer")
#
# We deliberately keep the behavior conservative: a word is only replaced when
# (a) it is clearly a plain lowercase English-looking token, (b) it is NOT in
# the spellchecker's dictionary, and (c) there is a correction within a small
# edit distance. Anything ambiguous is left alone.


_TOKEN_RE = re.compile(r"[A-Za-z]+(?:[\u2019']s)?|\S|\s+", re.UNICODE)


def _is_probably_technical(token: str) -> bool:
    """True if the token should be preserved as-is (acronym / CamelCase / etc.)."""
    if not token.isalpha():
        return True
    # All-caps acronyms (LLM, MHA). Single letters also protected.
    if token.isupper():
        return True
    # Mixed case (AlexNet, OpenAI, PyTorch, iPhone).
    if any(c.isupper() for c in token[1:]):
        return True
    return False


class SpellCorrector:
    """Wrap ``pyspellchecker`` with conservative rules for OCR cleanup.

    Parameters
    ----------
    extra_vocab : iterable of domain-specific words to treat as correctly
                  spelled (e.g. ``["lora", "rlhf", "transformer", "softmax"]``).
    max_distance : maximum edit distance for a correction candidate. Keep small
                   (default 2) to avoid wild "corrections" on genuinely unknown
                   words.
    min_length : don't touch tokens shorter than this. Short words are easy to
                 mis-correct and OCR errors on them are rarely impactful.
    """

    def __init__(
        self,
        extra_vocab: Optional[Sequence[str]] = None,
        max_distance: int = 2,
        min_length: int = 4,
    ) -> None:
        try:
            from spellchecker import SpellChecker  # type: ignore
        except ImportError as e:  # pragma: no cover
            raise ImportError(
                "Spell correction requires `pyspellchecker`. "
                "Install with: pip install pyspellchecker"
            ) from e

        self._checker = SpellChecker(distance=max_distance)
        self._min_length = min_length
        if extra_vocab:
            # pyspellchecker picks the candidate with highest corpus frequency
            # at the same edit distance. If we just `load_words` the domain
            # terms they get frequency 1 and lose ties to common English words
            # (e.g. "ambigious" -> "ambitious" instead of "ambiguous"). Bump
            # each extra term to a frequency higher than anything in the base
            # dictionary so domain/OCR-sensitive words win those ties.
            wf = self._checker.word_frequency
            boost = (wf.total_words or 10_000_000) + 1
            for w in extra_vocab:
                wf.add(w.lower(), boost)

    def correct_token(self, token: str) -> str:
        """Return the best correction for a single word, or the original."""
        if len(token) < self._min_length:
            return token
        if _is_probably_technical(token):
            return token
        lower = token.lower()
        if lower in self._checker:
            return token
        suggestion = self._checker.correction(lower)
        if not suggestion or suggestion == lower:
            return token
        # Preserve capitalization of the first letter.
        if token[:1].isupper():
            suggestion = suggestion[:1].upper() + suggestion[1:]
        return suggestion

    def correct(self, text: str) -> str:
        """Correct every word in a block of text while preserving whitespace."""
        out: List[str] = []
        for match in _TOKEN_RE.findall(text):
            # Word (letters only, maybe trailing 's) -> attempt correction.
            if match and match[0].isalpha():
                out.append(self.correct_token(match))
            else:
                out.append(match)  # punctuation / whitespace / digits
        return "".join(out)


def clean_ocr_text(
    text: str,
    corrector: Optional[SpellCorrector] = None,
    extra_vocab: Optional[Sequence[str]] = None,
) -> str:
    """Convenience wrapper: one-shot spell correction.

    For repeated calls, construct a ``SpellCorrector`` once and reuse it —
    building the dictionary is far more expensive than correcting text.
    """
    if corrector is None:
        corrector = SpellCorrector(extra_vocab=extra_vocab)
    return corrector.correct(text)
