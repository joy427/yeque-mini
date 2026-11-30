from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf


PITCH_CLASS = {
    "C": 0,
    "C#": 1,
    "D": 2,
    "D#": 3,
    "E": 4,
    "F": 5,
    "F#": 6,
    "G": 7,
    "G#": 8,
    "A": 9,
    "A#": 10,
    "B": 11,
}


def _midi_frequency(midi: int) -> float:
    return 440.0 * (2.0 ** ((midi - 69) / 12.0))


def _parse_chord(label: str | None, fallback_key: str | None) -> tuple[int, str]:
    value = label or (fallback_key or "C major").replace(" major", ":maj").replace(" minor", ":min")
    root_text, _, quality = value.partition(":")
    return PITCH_CLASS.get(root_text, 0), "min" if quality.startswith("min") else "maj"


def _fade_envelope(length: int, sample_rate: int, attack_s: float, release_s: float) -> np.ndarray:
    envelope = np.ones(length, dtype=np.float32)
    attack = min(length, max(1, int(attack_s * sample_rate)))
    release = min(length, max(1, int(release_s * sample_rate)))
    envelope[:attack] *= np.linspace(0.0, 1.0, attack, dtype=np.float32)
    envelope[-release:] *= np.linspace(1.0, 0.0, release, dtype=np.float32)
    return envelope


def _add_tone(
    target: np.ndarray,
    sample_rate: int,
    start_s: float,
    duration_s: float,
    frequency: float,
    amplitude: float,
    harmonics: tuple[tuple[int, float], ...] = ((1, 1.0),),
    attack_s: float = 0.02,
    release_s: float = 0.08,
) -> None:
    left = max(0, int(start_s * sample_rate))
    right = min(len(target), left + max(1, int(duration_s * sample_rate)))
    if right <= left:
        return
    time = np.arange(right - left, dtype=np.float32) / sample_rate
    wave = np.zeros(right - left, dtype=np.float32)
    for multiplier, level in harmonics:
        wave += level * np.sin(2.0 * np.pi * frequency * multiplier * time)
    wave /= max(sum(abs(level) for _, level in harmonics), 1e-6)
    wave *= _fade_envelope(len(wave), sample_rate, attack_s, release_s)
    target[left:right] += wave * amplitude


def _normalise_preview(audio: np.ndarray, peak: float = 0.86) -> np.ndarray:
    audio = np.nan_to_num(np.asarray(audio, dtype=np.float32))
    current = float(np.max(np.abs(audio))) if len(audio) else 0.0
    if current > peak:
        audio = audio * (peak / current)
    return audio.astype(np.float32, copy=False)


def _local_beat_grid(
    start_s: float,
    end_s: float,
    beats: list[float],
    bpm: float | None,
) -> np.ndarray:
    local = [value - start_s for value in beats if start_s - 0.03 <= value < end_s]
    if len(local) >= 4:
        return np.asarray(local, dtype=np.float32)
    interval = 60.0 / float(bpm or 100.0)
    return np.arange(0.0, max(end_s - start_s, interval), interval, dtype=np.float32)


def _chord_for_time(section: dict[str, Any], local_s: float, fallback_key: str | None) -> tuple[int, str]:
    chords = section.get("chord_candidates") or []
    if not chords:
        return _parse_chord(None, fallback_key)
    slot = min(len(chords) - 1, int(local_s / max(float(section["duration_s"]), 1e-6) * len(chords)))
    return _parse_chord(chords[slot], fallback_key)


def _synth_pad(
    section: dict[str, Any], sample_rate: int, fallback_key: str | None
) -> np.ndarray:
    duration = float(section["duration_s"])
    target = np.zeros(max(1, int(duration * sample_rate)), dtype=np.float32)
    chords = section.get("chord_candidates") or [None]
    confidence = float(section.get("chord_confidence", 0.0))
    slot_length = duration / len(chords)
    energy = float(section.get("energy", 0.4))
    amplitude = 0.042 + energy * 0.018
    for index, chord in enumerate(chords):
        root, quality = _parse_chord(chord, fallback_key)
        intervals = (0, 7) if confidence < 0.28 else (0, 3 if quality == "min" else 4, 7)
        for voice, interval in enumerate(intervals):
            midi = 48 + root + interval + (12 if voice == len(intervals) - 1 else 0)
            _add_tone(
                target,
                sample_rate,
                index * slot_length,
                slot_length + 0.08,
                _midi_frequency(midi),
                amplitude / max(len(intervals), 1),
                ((1, 1.0), (2, 0.26), (3, 0.08)),
                attack_s=min(0.7, slot_length * 0.22),
                release_s=min(0.9, slot_length * 0.3),
            )
    return _normalise_preview(target)


def _synth_bass(
    section: dict[str, Any], sample_rate: int, beat_grid: np.ndarray, fallback_key: str | None
) -> np.ndarray:
    duration = float(section["duration_s"])
    target = np.zeros(max(1, int(duration * sample_rate)), dtype=np.float32)
    energy = float(section.get("energy", 0.4))
    low_share = float(section.get("spectral_balance", {}).get("low", 0.0))
    stride = 1 if energy >= 0.68 else 2
    amplitude = (0.11 + energy * 0.05) * (0.48 if low_share >= 0.42 else 1.0)
    beat_interval = float(np.median(np.diff(beat_grid))) if len(beat_grid) >= 2 else 0.6
    for index, beat in enumerate(beat_grid):
        if index % stride:
            continue
        root, _ = _chord_for_time(section, float(beat), fallback_key)
        midi = 36 + root
        if midi > 47:
            midi -= 12
        _add_tone(
            target,
            sample_rate,
            float(beat),
            min(beat_interval * (1.55 if stride == 2 else 0.78), duration - float(beat)),
            _midi_frequency(midi),
            amplitude,
            ((1, 1.0), (2, 0.18)),
            attack_s=0.008,
            release_s=0.16,
        )
    return _normalise_preview(target)


def _add_kick(target: np.ndarray, sample_rate: int, start_s: float, level: float) -> None:
    left = max(0, int(start_s * sample_rate))
    length = min(len(target) - left, int(0.34 * sample_rate))
    if length <= 0:
        return
    time = np.arange(length, dtype=np.float32) / sample_rate
    phase = 2.0 * np.pi * (92.0 * time - 52.0 * time * time)
    target[left : left + length] += np.sin(phase) * np.exp(-time * 13.0) * level


def _add_snare(target: np.ndarray, sample_rate: int, start_s: float, level: float, rng: np.random.Generator) -> None:
    left = max(0, int(start_s * sample_rate))
    length = min(len(target) - left, int(0.24 * sample_rate))
    if length <= 0:
        return
    time = np.arange(length, dtype=np.float32) / sample_rate
    noise = rng.standard_normal(length).astype(np.float32)
    body = np.sin(2.0 * np.pi * 185.0 * time)
    target[left : left + length] += (noise * 0.68 + body * 0.32) * np.exp(-time * 19.0) * level


def _add_hat(target: np.ndarray, sample_rate: int, start_s: float, level: float, rng: np.random.Generator) -> None:
    left = max(0, int(start_s * sample_rate))
    length = min(len(target) - left, int(0.07 * sample_rate))
    if length <= 1:
        return
    time = np.arange(length, dtype=np.float32) / sample_rate
    noise = rng.standard_normal(length).astype(np.float32)
    noise[1:] -= noise[:-1]
    target[left : left + length] += noise * np.exp(-time * 56.0) * level


def _synth_drums(section: dict[str, Any], sample_rate: int, beat_grid: np.ndarray) -> np.ndarray:
    duration = float(section["duration_s"])
    target = np.zeros(max(1, int(duration * sample_rate)), dtype=np.float32)
    energy = float(section.get("energy", 0.4))
    rng = np.random.default_rng(3100 + int(section["index"]))
    if len(beat_grid) < 1:
        return target
    beat_interval = float(np.median(np.diff(beat_grid))) if len(beat_grid) >= 2 else 0.6
    for index, beat in enumerate(beat_grid):
        position = index % 4
        if position in (0, 2) or energy >= 0.76:
            _add_kick(target, sample_rate, float(beat), 0.34 + energy * 0.12)
        if position in (1, 3) and energy >= 0.25:
            _add_snare(target, sample_rate, float(beat), 0.15 + energy * 0.12, rng)
        if energy >= 0.33:
            _add_hat(target, sample_rate, float(beat), 0.035 + energy * 0.025, rng)
            if energy >= 0.58:
                _add_hat(target, sample_rate, float(beat + beat_interval / 2.0), 0.025 + energy * 0.02, rng)
    return _normalise_preview(target)


def _synth_fill(
    section: dict[str, Any],
    sample_rate: int,
    beat_grid: np.ndarray,
    fallback_key: str | None,
) -> tuple[np.ndarray, str]:
    duration = float(section["duration_s"])
    target = np.zeros(max(1, int(duration * sample_rate)), dtype=np.float32)
    gaps = section.get("available_gaps") or []
    if gaps:
        start = max(0.0, float(gaps[0]["start_s"]) - float(section["start_s"]))
        length = min(float(gaps[0]["duration_s"]), 2.8)
        mode = "人声空隙呼应"
    else:
        start = max(0.0, duration - 1.2)
        length = min(1.0, duration - start)
        mode = "段尾过渡"
    beat_interval = float(np.median(np.diff(beat_grid))) if len(beat_grid) >= 2 else 0.6
    step = max(0.12, beat_interval / 2.0)
    root, quality = _chord_for_time(section, start, fallback_key)
    intervals = (0, 7, 12, 7, 3 if quality == "min" else 4, 7)
    count = max(1, int(length / step))
    for index in range(count):
        midi = 72 + root + intervals[index % len(intervals)]
        _add_tone(
            target,
            sample_rate,
            start + index * step,
            min(step * 0.72, length - index * step),
            _midi_frequency(midi),
            0.075,
            ((1, 1.0), (2, 0.22)),
            attack_s=0.008,
            release_s=0.07,
        )
    return _normalise_preview(target), mode


def _write(path: Path, audio: np.ndarray, sample_rate: int) -> None:
    sf.write(path, _normalise_preview(audio), sample_rate, subtype="PCM_16")


def generate_arrangement_audio(
    *,
    destination: Path,
    original_audio: np.ndarray,
    sample_rate: int,
    guide: dict[str, Any],
    beats: list[float],
    bpm: float | None,
    global_key: str | None,
) -> dict[str, Any]:
    """Render deterministic, explainable arrangement sketches without an online model."""
    destination.mkdir(parents=True, exist_ok=True)
    sections = guide.get("sections", [])
    full_names = {
        "arrangement_pad": "arrangement-pad.wav",
        "arrangement_bass": "arrangement-bass.wav",
        "arrangement_drums": "arrangement-drums.wav",
        "arrangement_fill": "arrangement-fill.wav",
        "arrangement_draft": "arrangement-draft.wav",
        "arrangement_with_original": "arrangement-with-original.wav",
    }
    writers = {
        key: sf.SoundFile(destination / filename, mode="w", samplerate=sample_rate, channels=1, subtype="PCM_16")
        for key, filename in full_names.items()
    }
    cursor = 0
    previews: list[dict[str, Any]] = []
    try:
        for section in sections:
            section_start = max(0, int(float(section["start_s"]) * sample_rate))
            section_end = min(len(original_audio), int(float(section["end_s"]) * sample_rate))
            if section_end <= section_start:
                continue
            if section_start > cursor:
                gap = np.zeros(section_start - cursor, dtype=np.float32)
                for key, writer in writers.items():
                    writer.write(original_audio[cursor:section_start] if key == "arrangement_with_original" else gap)
            duration = (section_end - section_start) / sample_rate
            local_section = {**section, "duration_s": duration}
            grid = _local_beat_grid(float(section["start_s"]), float(section["end_s"]), beats, bpm)
            pad = _synth_pad(local_section, sample_rate, global_key)
            bass = _synth_bass(local_section, sample_rate, grid, global_key)
            drums = _synth_drums(local_section, sample_rate, grid)
            fill, fill_mode = _synth_fill(local_section, sample_rate, grid, global_key)
            expected = section_end - section_start
            stems = [value[:expected] if len(value) >= expected else np.pad(value, (0, expected - len(value))) for value in (pad, bass, drums, fill)]
            pad, bass, drums, fill = stems
            draft = _normalise_preview(pad * 0.9 + bass * 0.8 + drums * 0.72 + fill * 0.82, 0.82)
            original_clip = np.asarray(original_audio[section_start:section_end], dtype=np.float32)
            with_original = _normalise_preview(original_clip * 0.82 + draft * 0.38, 0.94)
            section_tag = f"{int(section['index']):02d}"
            files = {
                "pad": f"arrangement-{section_tag}-pad.wav",
                "bass": f"arrangement-{section_tag}-bass.wav",
                "drums": f"arrangement-{section_tag}-drums.wav",
                "fill": f"arrangement-{section_tag}-fill.wav",
                "draft": f"arrangement-{section_tag}-draft.wav",
                "with_original": f"arrangement-{section_tag}-with-original.wav",
            }
            for key, audio in zip(("pad", "bass", "drums", "fill", "draft", "with_original"), (*stems, draft, with_original)):
                _write(destination / files[key], audio, sample_rate)
            writers["arrangement_pad"].write(pad)
            writers["arrangement_bass"].write(bass)
            writers["arrangement_drums"].write(drums)
            writers["arrangement_fill"].write(fill)
            writers["arrangement_draft"].write(draft)
            writers["arrangement_with_original"].write(with_original)
            previews.append(
                {
                    "section_index": int(section["index"]),
                    "start_s": float(section["start_s"]),
                    "end_s": float(section["end_s"]),
                    "fill_mode": fill_mode,
                    "files": files,
                    "synthesis_note": "低和弦置信度时 Pad 仅使用根音与五度；所有音色均为本地规则合成草稿。",
                }
            )
            cursor = section_end
        if cursor < len(original_audio):
            tail = np.asarray(original_audio[cursor:], dtype=np.float32)
            silence = np.zeros(len(tail), dtype=np.float32)
            for key, writer in writers.items():
                writer.write(tail if key == "arrangement_with_original" else silence)
    finally:
        for writer in writers.values():
            writer.close()
    return {
        "version": "0.5",
        "method": "deterministic beat-synchronous local synthesis",
        "section_count": len(previews),
        "sample_rate": sample_rate,
        "artifacts": full_names,
        "previews": previews,
        "disclaimer": "试听用于验证配器方向，不是完成版音色、演奏或混音；和弦置信度低时应先人工确认。",
    }
