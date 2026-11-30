from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import soundfile as sf


def make_speech_demo(path: str | Path, sample_rate: int = 22050) -> Path:
    """Create a deterministic vowel-like prosody fixture with one strong emphasis."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    duration = 8.4
    t = np.arange(int(sample_rate * duration), dtype=np.float64) / sample_rate
    audio = np.zeros_like(t, dtype=np.float64)
    phrases = [
        (0.35, 2.35, 128.0, 0.20, 3.0),
        (2.75, 5.05, 151.0, 0.25, 3.8),
        (5.45, 8.05, 205.0, 0.43, 4.5),
    ]
    rng = np.random.default_rng(7)
    for start, end, base_f0, level, syllable_rate in phrases:
        mask = (t >= start) & (t < end)
        local_t = t[mask] - start
        phrase_duration = end - start
        contour = base_f0 * (
            1.0
            + 0.035 * np.sin(2 * math.pi * 0.62 * local_t)
            + 0.018 * (local_t / phrase_duration)
        )
        phase = 2 * math.pi * np.cumsum(contour) / sample_rate
        syllable = 0.42 + 0.58 * np.maximum(0.0, np.sin(2 * math.pi * syllable_rate * local_t)) ** 0.7
        edge = np.minimum(local_t / 0.08, 1.0) * np.minimum((phrase_duration - local_t) / 0.10, 1.0)
        edge = np.clip(edge, 0.0, 1.0)
        voice = np.zeros_like(local_t)
        for harmonic in range(1, 9):
            voice += (1.0 / harmonic) * np.sin(harmonic * phase + 0.15 * harmonic)
        breath = rng.normal(0.0, 0.012, len(local_t))
        audio[mask] = level * syllable * edge * voice / 2.2 + breath * edge

    peak = float(np.max(np.abs(audio)))
    if peak:
        audio = audio / peak * 0.88
    sf.write(destination, audio.astype(np.float32), sample_rate, subtype="PCM_16")
    return destination


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    print(make_speech_demo(root / "test-audio" / "speech-prosody-demo.wav"))
