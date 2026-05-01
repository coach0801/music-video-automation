"""Whisper-based transcription with word-level timestamps.

Whisper's word timestamps come from cross-attention alignment and are accurate
enough for music-video sync (±100ms typically). For singing with heavy effects
we still benefit from a forced-alignment refinement, but that's an optional
v2 feature — for now we trust Whisper's defaults.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from mvsuite.scenes.models import Lyrics, LyricWord
from mvsuite.util.logging import get_logger

log = get_logger(__name__)


def transcribe(
    wav_path: Path,
    *,
    model_size: str = "small",
    language: str | None = None,
    word_timestamps: bool = True,
) -> Lyrics:
    """Run Whisper. Returns a Lyrics object with per-word timestamps."""
    try:
        import whisper  # type: ignore[import-not-found]
    except ImportError as e:
        raise RuntimeError(
            "openai-whisper is not installed. Install the 'gen' extra or run "
            "`pip install openai-whisper`."
        ) from e

    log.info("Loading Whisper model '%s'", model_size)
    model = whisper.load_model(model_size)
    log.info("Transcribing %s", wav_path)
    result: dict[str, Any] = model.transcribe(
        str(wav_path),
        language=language,
        word_timestamps=word_timestamps,
        verbose=False,
    )

    text = result.get("text", "").strip()
    detected_language = result.get("language", language)

    words: list[LyricWord] = []
    for seg in result.get("segments", []):
        for w in seg.get("words", []) or []:
            token = (w.get("word") or "").strip()
            if not token:
                continue
            words.append(
                LyricWord(
                    word=token,
                    start=float(w.get("start", seg.get("start", 0.0))),
                    end=float(w.get("end", seg.get("end", 0.0))),
                    confidence=float(w.get("probability", 1.0)),
                )
            )

    log.info("Transcribed %d words (lang=%s)", len(words), detected_language)
    return Lyrics(text=text, language=detected_language, words=words)


def lyrics_in_window(lyrics: Lyrics, start: float, end: float) -> str:
    """Return the joined word string covering [start, end] — used to populate
    each Scene's `lyric_excerpt` for prompt context.
    """
    if not lyrics.words:
        return ""
    selected = [w.word for w in lyrics.words if w.start < end and w.end > start]
    return " ".join(selected).strip()
