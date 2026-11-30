from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import soundfile as sf


def midi_to_hz(midi: int) -> float:
    return 440.0 * (2.0 ** ((midi - 69) / 12.0))


def make_demo(path: str | Path, sample_rate: int = 22050) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    phrase_a = [60, 62, 64, 67, 64, 62, 60, 60]
    phrase_b = [67, 69, 67, 64, 65, 64, 62, 60]
    melody = phrase_a + phrase_a + phrase_b + phrase_a
    beat_seconds = 0.5
    note_samples = int(sample_rate * beat_seconds)
    audio = np.zeros(note_samples * len(melody), dtype=np.float32)

    for index, midi in enumerate(melody):
        start = index * note_samples
        t = np.arange(note_samples, dtype=np.float32) / sample_rate
        frequency = midi_to_hz(midi)
        envelope = np.minimum(t / 0.025, 1.0) * np.minimum((beat_seconds - t) / 0.06, 1.0)
        envelope = np.clip(envelope, 0, 1)
        tone = 0.34 * np.sin(2 * math.pi * frequency * t)
        tone += 0.08 * np.sin(2 * math.pi * frequency * 2 * t)
        audio[start : start + note_samples] += tone * envelope

        click_length = int(sample_rate * 0.035)
        click_t = np.arange(click_length, dtype=np.float32) / sample_rate
        accent = 0.35 if index % 4 == 0 else 0.18
        click = accent * np.sin(2 * math.pi * 1200 * click_t) * np.exp(-click_t * 90)
        audio[start : start + click_length] += click

    peak = float(np.max(np.abs(audio)))
    if peak:
        audio = audio / peak * 0.85
    sf.write(destination, audio, sample_rate, subtype="PCM_16")
    return destination


if __name__ == "__main__":
    print(make_demo(Path(__file__).resolve().parents[1] / "test-audio" / "repeating-melody-demo.wav"))

