from __future__ import annotations

import csv
import gc
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLBACKEND", "Agg")
_ROOT_ENV = Path(os.environ.get("MELODYMAP_ROOT", r"D:\MelodyMap"))
os.environ.setdefault("TORCH_HOME", str(_ROOT_ENV / "cache" / "torch"))
os.environ.setdefault("HF_HOME", str(_ROOT_ENV / "cache" / "huggingface"))
os.environ.setdefault("HF_HUB_CACHE", str(_ROOT_ENV / "cache" / "huggingface" / "hub"))

import imageio_ffmpeg
import librosa
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
from basic_pitch.inference import predict
from beat_this.inference import File2Beats
from PIL import Image, ImageDraw

from arrangement import generate_arrangement_guide, write_arrangement_csv
from arrangement_audio import generate_arrangement_audio
from emotion_vad import analyse_emotion_vad
from lead_score import extract_lead_score
from speech_prosody import analyse_speech_prosody


ROOT = _ROOT_ENV
RESULTS_DIR = ROOT / "results"
TEMP_DIR = ROOT / "temp"
BEAT_MODEL_NAME = os.environ.get("MELODYMAP_BEAT_MODEL", "small0")
SEPARATION_MODEL_NAME = os.environ.get("MELODYMAP_SEPARATION_MODEL", "htdemucs")

_beat_model: File2Beats | None = None
_beat_lock = threading.Lock()


def _json_float(value: Any, digits: int = 4) -> float:
    return round(float(value), digits)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _normalise_audio(source: Path, target: Path) -> None:
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    command = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(source),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "22050",
        "-c:a",
        "pcm_s16le",
        str(target),
    ]
    completed = subprocess.run(command, capture_output=True, text=True, check=False)
    if completed.returncode != 0:
        message = completed.stderr.strip() or "FFmpeg could not decode this audio file."
        raise RuntimeError(message)


def _separate_vocals(source_wav: Path, destination: Path) -> dict[str, Any]:
    """Run Demucs in a disposable subprocess so its model memory is released."""
    separation_root = destination / "separation-work"
    command = [
        sys.executable,
        "-m",
        "demucs",
        "-n",
        SEPARATION_MODEL_NAME,
        "--two-stems",
        "vocals",
        "--other-method",
        "minus",
        "-d",
        "cpu",
        "--shifts",
        "0",
        "--overlap",
        "0.1",
        "--segment",
        "7",
        "-j",
        "0",
        "-o",
        str(separation_root),
        str(source_wav),
    ]
    environment = os.environ.copy()
    environment.setdefault("TORCH_HOME", str(ROOT / "cache" / "torch"))
    environment.setdefault("HF_HOME", str(ROOT / "cache" / "huggingface"))
    environment.setdefault("HF_HUB_CACHE", str(ROOT / "cache" / "huggingface" / "hub"))
    environment.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    started = time.perf_counter()
    completed = subprocess.run(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=environment,
        check=False,
    )
    elapsed = time.perf_counter() - started
    log_path = destination / "separation.log"
    log_path.write_text(completed.stdout or "", encoding="utf-8")
    if completed.returncode != 0:
        raise RuntimeError(f"Demucs exited with code {completed.returncode}. See separation.log")

    model_dir = separation_root / SEPARATION_MODEL_NAME / source_wav.stem
    vocal_source = model_dir / "vocals.wav"
    instrumental_source = model_dir / "minus_vocals.wav"
    if not vocal_source.is_file() or not instrumental_source.is_file():
        raise RuntimeError("Demucs completed but expected vocal stems were not created.")
    vocals_path = destination / "vocals.wav"
    instrumental_path = destination / "instrumental.wav"
    shutil.copy2(vocal_source, vocals_path)
    shutil.copy2(instrumental_source, instrumental_path)

    vocals, _ = librosa.load(vocals_path, sr=22050, mono=True)
    mixture, _ = librosa.load(source_wav, sr=22050, mono=True)
    vocal_rms = float(np.sqrt(np.mean(np.square(vocals, dtype=np.float32))))
    mixture_rms = float(np.sqrt(np.mean(np.square(mixture, dtype=np.float32))))
    energy_ratio = vocal_rms / max(mixture_rms, 1e-8)
    use_vocals = energy_ratio >= 0.03
    shutil.rmtree(separation_root, ignore_errors=True)
    return {
        "enabled": True,
        "model": f"demucs-{SEPARATION_MODEL_NAME}-4.1.0",
        "device": "cpu",
        "elapsed_s": _json_float(elapsed, 2),
        "vocal_energy_ratio": _json_float(energy_ratio, 4),
        "analysis_source": "vocals" if use_vocals else "full_mix",
        "used_vocals_for_analysis": use_vocals,
        "decision": (
            "检测到明显人声，旋律分析基于分离后人声轨。"
            if use_vocals
            else "人声能量很低，判断为器乐或无人声片段；旋律分析保留整曲。"
        ),
    }


def _note_dicts(note_events: list[Any]) -> list[dict[str, Any]]:
    notes: list[dict[str, Any]] = []
    for event in note_events:
        if len(event) < 4:
            continue
        start, end, pitch, amplitude = event[:4]
        if float(end) <= float(start):
            continue
        notes.append(
            {
                "start_s": _json_float(start),
                "end_s": _json_float(end),
                "pitch_midi": int(round(float(pitch))),
                "amplitude": _json_float(amplitude),
            }
        )
    return sorted(notes, key=lambda item: (item["start_s"], -item["amplitude"]))


def _melody_line(notes: list[dict[str, Any]], onset_tolerance: float = 0.07) -> list[dict[str, Any]]:
    """Collapse near-simultaneous notes to a single confidence-leading melody event."""
    if not notes:
        return []
    groups: list[list[dict[str, Any]]] = []
    for note in notes:
        if not groups or note["start_s"] - groups[-1][0]["start_s"] > onset_tolerance:
            groups.append([note])
        else:
            groups[-1].append(note)
    return [max(group, key=lambda item: item["amplitude"]) for group in groups]


def _discover_motifs(notes: list[dict[str, Any]], duration_s: float) -> list[dict[str, Any]]:
    melody = _melody_line(notes)
    if len(melody) < 10:
        return []

    window = 6
    signatures: dict[tuple[Any, ...], list[int]] = {}
    for index in range(0, len(melody) - window + 1):
        phrase = melody[index : index + window]
        pitches = [item["pitch_midi"] for item in phrase]
        onsets = np.array([item["start_s"] for item in phrase], dtype=float)
        intervals = tuple(int(np.clip(value, -12, 12)) for value in np.diff(pitches))
        gaps = np.diff(onsets)
        median_gap = float(np.median(gaps)) if len(gaps) else 1.0
        if median_gap <= 0.04:
            continue
        rhythm = tuple(int(round(value / median_gap * 2)) for value in gaps)
        signatures.setdefault((intervals, rhythm), []).append(index)

    candidates: list[tuple[float, tuple[Any, ...], list[int]]] = []
    for signature, indices in signatures.items():
        chosen: list[int] = []
        for index in indices:
            start = melody[index]["start_s"]
            if not chosen or start - melody[chosen[-1]]["start_s"] >= 1.5:
                chosen.append(index)
        if len(chosen) < 2:
            continue
        span = melody[chosen[0] + window - 1]["end_s"] - melody[chosen[0]]["start_s"]
        score = len(chosen) * max(span, 0.1)
        candidates.append((score, signature, chosen))

    candidates.sort(key=lambda item: item[0], reverse=True)
    motifs: list[dict[str, Any]] = []
    accepted_starts: list[list[float]] = []
    for _, signature, indices in candidates:
        starts = [melody[index]["start_s"] for index in indices]
        if any(
            len(previous) == len(starts)
            and all(abs(a - b) < 0.65 for a, b in zip(previous, starts))
            for previous in accepted_starts
        ):
            continue
        intervals, rhythm = signature
        occurrences = []
        for occurrence_index, index in enumerate(indices):
            end_index = min(index + window - 1, len(melody) - 1)
            occurrences.append(
                {
                    "start_s": _json_float(melody[index]["start_s"]),
                    "end_s": _json_float(min(melody[end_index]["end_s"], duration_s)),
                    "variant": "prototype" if occurrence_index == 0 else "exact",
                    "confidence": 0.82,
                }
            )
        rank = len(motifs) + 1
        motifs.append(
            {
                "id": f"motif-{chr(64 + rank)}",
                "rank": rank,
                "confidence": 0.82,
                "intervals": list(intervals),
                "duration_ratios": [max(value / 2, 0.25) for value in rhythm],
                "occurrences": occurrences,
            }
        )
        accepted_starts.append(starts)
        if len(motifs) >= 4:
            break
    return motifs


def _hook_window(start_s: float, end_s: float, duration_s: float, target_s: float = 8.0) -> tuple[float, float]:
    """Expand a short note motif into a phrase-sized listening window."""
    midpoint = (float(start_s) + float(end_s)) / 2
    window_start = max(0.0, midpoint - target_s * 0.38)
    window_end = min(duration_s, window_start + target_s)
    if window_end - window_start < min(target_s, duration_s):
        window_start = max(0.0, window_end - target_s)
    return window_start, window_end


def _score_hooks(
    motifs: list[dict[str, Any]],
    notes: list[dict[str, Any]],
    audio: np.ndarray,
    sample_rate: int,
    duration_s: float,
    separation: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Rank phrase-sized hook candidates with transparent, bounded heuristics.

    The score is intentionally explainable. It estimates memorability signals and
    must not be presented as a measured listener preference probability.
    """
    melody = _melody_line(notes)
    if not motifs or not melody:
        return []

    frame_length = max(2048, int(sample_rate * 0.5))
    hop_length = max(512, int(sample_rate * 0.25))
    rms = librosa.feature.rms(y=audio, frame_length=frame_length, hop_length=hop_length)[0]
    rms_reference = float(np.percentile(rms, 85)) if len(rms) else 0.0
    scored: list[dict[str, Any]] = []

    for motif in motifs:
        raw_occurrences = motif.get("occurrences", [])
        if len(raw_occurrences) < 2:
            continue
        phrase_occurrences: list[dict[str, Any]] = []
        for occurrence in raw_occurrences:
            phrase_start, phrase_end = _hook_window(
                occurrence["start_s"], occurrence["end_s"], duration_s
            )
            phrase_occurrences.append(
                {
                    "start_s": _json_float(phrase_start),
                    "end_s": _json_float(phrase_end),
                    "motif_start_s": _json_float(occurrence["start_s"]),
                    "motif_end_s": _json_float(occurrence["end_s"]),
                }
            )

        primary = phrase_occurrences[0]
        phrase_notes = [
            item
            for item in melody
            if primary["start_s"] <= item["start_s"] <= primary["end_s"]
        ]
        pitches = np.asarray([item["pitch_midi"] for item in phrase_notes], dtype=np.float32)
        onsets = np.asarray([item["start_s"] for item in phrase_notes], dtype=np.float32)
        amplitudes = np.asarray([item["amplitude"] for item in phrase_notes], dtype=np.float32)
        intervals = np.abs(np.diff(pitches)) if len(pitches) >= 2 else np.asarray([], dtype=np.float32)
        gaps = np.diff(onsets) if len(onsets) >= 2 else np.asarray([], dtype=np.float32)
        gaps = gaps[(gaps > 0.04) & (gaps < 2.5)]

        occurrence_count = len(phrase_occurrences)
        recurrence = min(1.0, occurrence_count / 4.0)
        occurrence_starts = [item["start_s"] for item in phrase_occurrences]
        spread = (
            min(1.0, (max(occurrence_starts) - min(occurrence_starts)) / max(duration_s * 0.45, 1.0))
            if occurrence_count >= 2
            else 0.0
        )
        thirds = len({min(2, int(start / max(duration_s / 3, 1e-6))) for start in occurrence_starts})
        structural_reach = min(1.0, thirds / 3.0 * 0.75 + spread * 0.25)

        mean_interval = float(np.mean(intervals)) if len(intervals) else 12.0
        interval_simplicity = float(np.clip(1.0 - mean_interval / 8.0, 0, 1))
        pitch_range = float(np.ptp(pitches)) if len(pitches) else 0.0
        range_score = float(np.clip(1.0 - abs(pitch_range - 8.0) / 16.0, 0, 1))
        amplitude_score = float(np.clip((float(np.mean(amplitudes)) - 0.15) / 0.55, 0, 1)) if len(amplitudes) else 0.0
        melodic_memorability = 0.50 * interval_simplicity + 0.25 * range_score + 0.25 * amplitude_score

        if len(gaps) >= 3 and float(np.mean(gaps)) > 0:
            gap_cv = float(np.std(gaps) / np.mean(gaps))
            rhythmic_stability = float(np.clip(1.0 - gap_cv / 1.15, 0, 1))
        else:
            rhythmic_stability = 0.25

        start_sample = max(0, int(primary["start_s"] * sample_rate))
        end_sample = min(len(audio), int(primary["end_s"] * sample_rate))
        local_rms = float(np.sqrt(np.mean(np.square(audio[start_sample:end_sample], dtype=np.float32)))) if end_sample > start_sample else 0.0
        focus_prominence = float(np.clip(local_rms / max(rms_reference, 1e-8), 0, 1))
        repeat_strength = 0.62 * recurrence + 0.38 * spread

        component_values = {
            "repeat_strength": int(round(repeat_strength * 100)),
            "melodic_memorability": int(round(melodic_memorability * 100)),
            "rhythmic_stability": int(round(rhythmic_stability * 100)),
            "focus_prominence": int(round(focus_prominence * 100)),
            "structural_reach": int(round(structural_reach * 100)),
        }
        score = int(
            round(
                repeat_strength * 34
                + melodic_memorability * 24
                + rhythmic_stability * 16
                + focus_prominence * 16
                + structural_reach * 10
            )
        )
        confidence = float(np.clip(0.38 + occurrence_count * 0.10 + spread * 0.18 + min(len(phrase_notes), 16) / 160, 0.45, 0.93))
        reasons = [f"相似旋律在整首歌中复现 {occurrence_count} 次"]
        if spread >= 0.65:
            reasons.append("复现位置相距较远，不只是局部连奏")
        if melodic_memorability >= 0.62:
            reasons.append("音程轮廓较简洁，较容易哼唱和记忆")
        if rhythmic_stability >= 0.62:
            reasons.append("音符间隔较稳定，节奏模式容易形成预期")
        if focus_prominence >= 0.72:
            reasons.append("该乐句在人声或主旋律声部中较突出")
        if score < 60:
            reasons.append("综合信号尚弱，建议把它视为待试听候选")

        scored.append(
            {
                "source_motif_id": motif["id"],
                "score": int(np.clip(score, 0, 100)),
                "confidence": _json_float(confidence, 2),
                "occurrence_count": occurrence_count,
                "start_s": primary["start_s"],
                "end_s": primary["end_s"],
                "duration_s": _json_float(primary["end_s"] - primary["start_s"], 2),
                "occurrences": phrase_occurrences,
                "components": component_values,
                "reasons": reasons,
                "analysis_source": separation["analysis_source"] if separation else "full_mix",
                "disclaimer": "Hook 分数是可解释的启发式排序，不是听众实验得出的喜爱概率。",
            }
        )

    scored.sort(key=lambda item: (item["score"], item["confidence"]), reverse=True)
    hooks: list[dict[str, Any]] = []
    for candidate in scored:
        if any(abs(candidate["start_s"] - accepted["start_s"]) < 2.5 for accepted in hooks):
            continue
        rank = len(hooks) + 1
        candidate["rank"] = rank
        candidate["id"] = f"hook-{chr(64 + rank)}"
        candidate["label"] = (
            "强 Hook 候选" if candidate["score"] >= 75 else
            "较强 Hook 候选" if candidate["score"] >= 62 else
            "可能的 Hook" if candidate["score"] >= 48 else
            "弱候选"
        )
        hooks.append(candidate)
        if len(hooks) >= 3:
            break
    return hooks


def _energy_curve(audio: np.ndarray, sample_rate: int) -> list[dict[str, float]]:
    hop_length = max(int(sample_rate * 0.5), 1)
    frame_length = max(int(sample_rate), 2048)
    rms = librosa.feature.rms(y=audio, frame_length=frame_length, hop_length=hop_length)[0]
    times = librosa.frames_to_time(np.arange(len(rms)), sr=sample_rate, hop_length=hop_length)
    peak = float(np.max(rms)) if len(rms) else 0.0
    normalised = rms / peak if peak > 0 else rms
    return [
        {"time_s": _json_float(time), "value": _json_float(np.clip(value, 0, 1))}
        for time, value in zip(times, normalised)
    ]


def _estimate_key(chroma: np.ndarray) -> str | None:
    if chroma.size == 0:
        return None
    profile = np.mean(chroma, axis=1)
    if not np.any(profile):
        return None
    major = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
    minor = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
    names = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
    scored: list[tuple[float, str]] = []
    for tonic, name in enumerate(names):
        scored.append((float(np.corrcoef(profile, np.roll(major, tonic))[0, 1]), f"{name} major"))
        scored.append((float(np.corrcoef(profile, np.roll(minor, tonic))[0, 1]), f"{name} minor"))
    return max(scored, key=lambda item: item[0])[1]


def _compact_chroma(audio: np.ndarray, sample_rate: int, max_frames: int = 6_000) -> np.ndarray:
    """Compute one memory-bounded chroma representation for key and plotting."""
    hop_length = max(512, math.ceil(len(audio) / max_frames))
    chroma = librosa.feature.chroma_stft(
        y=audio,
        sr=sample_rate,
        n_fft=2048,
        hop_length=hop_length,
        center=True,
    )
    return np.asarray(chroma, dtype=np.float32)


def _get_beat_model() -> File2Beats:
    global _beat_model
    with _beat_lock:
        if _beat_model is None:
            _beat_model = File2Beats(
                checkpoint_path=BEAT_MODEL_NAME,
                device="cpu",
                float16=False,
                dbn=False,
            )
    return _beat_model


def _analyse_beats(wav_path: Path) -> tuple[list[float], list[float]]:
    model = _get_beat_model()
    with _beat_lock:
        beats, downbeats = model(str(wav_path))
    return [float(value) for value in beats], [float(value) for value in downbeats]


def _plot_overview(
    audio: np.ndarray,
    sample_rate: int,
    notes: list[dict[str, Any]],
    beats: list[float],
    motifs: list[dict[str, Any]],
    chroma: np.ndarray,
    output_path: Path,
) -> None:
    duration = len(audio) / sample_rate
    # Plotting every audio sample and an N x N similarity matrix has quadratic
    # memory cost for full songs. These caps retain the complete time span while
    # keeping rendering below a few tens of megabytes.
    waveform_stride = max(1, math.ceil(len(audio) / 120_000))
    waveform = audio[::waveform_stride]
    times = np.arange(len(waveform), dtype=np.float32) * waveform_stride / sample_rate
    fig = None
    try:
        fig, axes = plt.subplots(3, 1, figsize=(14, 9), constrained_layout=True)

        axes[0].plot(times, waveform, color="#2563eb", linewidth=0.45)
        for beat in beats:
            axes[0].axvline(beat, color="#ef4444", alpha=0.18, linewidth=0.7)
        axes[0].set(title="Waveform and beats", ylabel="Amplitude", xlim=(0, duration))

        for note in notes:
            axes[1].plot(
                [note["start_s"], note["end_s"]],
                [note["pitch_midi"], note["pitch_midi"]],
                color="#111827",
                linewidth=2.4,
                alpha=max(0.25, min(note["amplitude"], 1.0)),
            )
        motif_colours = ["#eab308", "#ef4444", "#10b981", "#8b5cf6"]
        for motif_index, motif in enumerate(motifs):
            for occurrence in motif["occurrences"]:
                axes[1].axvspan(
                    occurrence["start_s"],
                    occurrence["end_s"],
                    color=motif_colours[motif_index % len(motif_colours)],
                    alpha=0.16,
                )
        axes[1].set(
            title="Transcribed notes and repeated motifs",
            ylabel="MIDI pitch",
            xlim=(0, duration),
        )

        # 2,048 temporal cells closely match the rendered image width. A larger
        # matrix consumes quadratically more memory without adding visible detail.
        similarity_stride = max(1, math.ceil(chroma.shape[1] / 2_048))
        chroma_plot = np.asarray(chroma[:, ::similarity_stride], dtype=np.float32)
        similarity = np.matmul(chroma_plot.T, chroma_plot)
        norms = np.linalg.norm(chroma_plot, axis=0).astype(np.float32, copy=False)
        similarity /= np.maximum(np.outer(norms, norms), np.float32(1e-8))
        axes[2].imshow(
            similarity,
            origin="lower",
            aspect="auto",
            cmap="magma",
            extent=[0, duration, 0, duration],
            vmin=0,
            vmax=1,
            interpolation="nearest",
        )
        axes[2].set(title="Chroma self-similarity", xlabel="Time (s)", ylabel="Time (s)")
        fig.savefig(output_path, dpi=150)
    finally:
        if fig is not None:
            plt.close(fig)


def _write_plot_fallback(output_path: Path, error: Exception) -> None:
    """Keep the analysis downloadable even when optional rendering fails."""
    gc.collect()
    image = Image.new("RGB", (1400, 420), "#f8fafc")
    draw = ImageDraw.Draw(image)
    draw.text((64, 70), "MelodyMap analysis completed", fill="#111827")
    draw.text((64, 125), "The overview image was simplified because rendering ran out of resources.", fill="#475569")
    draw.text((64, 185), f"{type(error).__name__}: {str(error)[:180]}", fill="#b91c1c")
    draw.text((64, 260), "JSON, MIDI, notes and normalized audio remain available.", fill="#475569")
    image.save(output_path, format="PNG")


def _synthesize_detected_melody(
    notes: list[dict[str, Any]], duration_s: float, sample_rate: int
) -> np.ndarray:
    """Render the confidence-leading note line as a lightweight local preview."""
    rendered = np.zeros(max(1, int(math.ceil(duration_s * sample_rate))), dtype=np.float32)
    for note in _melody_line(notes):
        start = max(0, int(note["start_s"] * sample_rate))
        end = min(len(rendered), int(note["end_s"] * sample_rate))
        if end - start < int(0.035 * sample_rate):
            continue
        length = end - start
        time_axis = np.arange(length, dtype=np.float32) / sample_rate
        frequency = np.float32(440.0 * 2.0 ** ((note["pitch_midi"] - 69) / 12.0))
        attack = max(1, min(length // 3, int(0.018 * sample_rate)))
        release = max(1, min(length // 3, int(0.055 * sample_rate)))
        envelope = np.ones(length, dtype=np.float32)
        envelope[:attack] = np.linspace(0, 1, attack, dtype=np.float32)
        envelope[-release:] *= np.linspace(1, 0, release, dtype=np.float32)
        confidence = float(np.clip(note["amplitude"], 0.15, 1.0))
        tone = 0.78 * np.sin(2 * np.pi * frequency * time_axis)
        tone += 0.17 * np.sin(2 * np.pi * frequency * 2 * time_axis)
        tone += 0.05 * np.sin(2 * np.pi * frequency * 3 * time_axis)
        rendered[start:end] += (tone * envelope * (0.18 + confidence * 0.24)).astype(np.float32)
    peak = float(np.max(np.abs(rendered))) if len(rendered) else 0.0
    if peak > 0:
        rendered *= np.float32(0.88 / peak)
    return rendered


def _tempo_label(bpm: float | None) -> str:
    if bpm is None:
        return "速度尚未确定"
    if bpm < 70:
        return "舒缓慢速"
    if bpm < 95:
        return "从容中慢速"
    if bpm < 125:
        return "稳定中速"
    if bpm < 155:
        return "明快快速"
    return "高能高速"


def _build_explanation(
    duration_s: float,
    bpm: float | None,
    key: str | None,
    note_count: int,
    motifs: list[dict[str, Any]],
    hooks: list[dict[str, Any]],
    separation: dict[str, Any] | None = None,
) -> dict[str, Any]:
    minutes = int(duration_s // 60)
    seconds = int(round(duration_s % 60))
    duration_text = f"{minutes}分{seconds:02d}秒" if minutes else f"{seconds}秒"
    tempo = _tempo_label(bpm)
    bpm_text = f"约 {bpm:.1f} BPM" if bpm is not None else "未确定 BPM"
    key_text = key or "未确定"
    if hooks:
        primary = hooks[0]
        hook_sentence = (
            f"最值得试听的是 Hook A：{primary['score']}/100，"
            f"在歌曲中找到 {primary['occurrence_count']} 次相似乐句。"
        )
    else:
        hook_sentence = "暂未发现足够稳定的 Hook 候选，建议尝试主旋律更清晰或更长的音频。"
    facts = [
        f"调性候选：{key_text}（自动估计）",
        f"识别到 {note_count:,} 个音符事件",
        f"从 {len(motifs)} 组短旋律重复中筛出 {len(hooks)} 个完整乐句候选",
        "Hook 分数综合复现、旋律、节奏、声部突出度和结构跨度，不等于听众喜爱概率。",
        "生成的旋律音频用于核对AI听到了什么，不代表完整伴奏分轨。",
    ]
    if separation:
        facts.insert(0, separation["decision"])
    return {
        "headline": f"这是一段 {duration_text}、{tempo}的音乐，速度{bpm_text}。",
        "plain_language": hook_sentence,
        "facts": facts,
        "tempo_label": tempo,
        "duration_text": duration_text,
    }


def create_listening_artifacts(
    destination: Path,
    audio: np.ndarray,
    original_audio: np.ndarray,
    sample_rate: int,
    notes: list[dict[str, Any]],
    motifs: list[dict[str, Any]],
    hooks: list[dict[str, Any]],
    duration_s: float,
    bpm: float | None,
    key: str | None,
    separation: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """Create user-facing audio previews and a plain-language result summary."""
    melody_audio = _synthesize_detected_melody(notes, duration_s, sample_rate)
    melody_name = "detected-melody.wav"
    sf.write(destination / melody_name, melody_audio, sample_rate, subtype="PCM_16")

    motif_previews: list[dict[str, Any]] = []
    for motif in motifs:
        if not motif.get("occurrences"):
            continue
        occurrence = motif["occurrences"][0]
        start_s = max(0.0, float(occurrence["start_s"]) - 0.2)
        end_s = min(duration_s, float(occurrence["end_s"]) + 0.2)
        start = int(start_s * sample_rate)
        end = max(start + 1, int(end_s * sample_rate))
        safe_id = motif["id"].replace("motif-", "").lower()
        source_name = f"motif-{safe_id}-source.wav"
        melody_clip_name = f"motif-{safe_id}-melody.wav"
        sf.write(destination / source_name, audio[start:end], sample_rate, subtype="PCM_16")
        sf.write(destination / melody_clip_name, melody_audio[start:end], sample_rate, subtype="PCM_16")
        motif_previews.append(
            {
                "motif_id": motif["id"],
                "label": motif["id"].replace("motif-", ""),
                "start_s": _json_float(start_s),
                "end_s": _json_float(end_s),
                "source": source_name,
                "melody": melody_clip_name,
            }
        )

    hook_previews: list[dict[str, Any]] = []
    reel_parts: list[np.ndarray] = []
    for hook in hooks:
        start_s = max(0.0, float(hook["start_s"]))
        end_s = min(duration_s, float(hook["end_s"]))
        start = int(start_s * sample_rate)
        end = max(start + 1, int(end_s * sample_rate))
        safe_id = hook["id"].replace("hook-", "").lower()
        original_name = f"hook-{safe_id}-original.wav"
        focus_name = f"hook-{safe_id}-focus.wav"
        melody_clip_name = f"hook-{safe_id}-melody.wav"
        original_clip = np.asarray(original_audio[start:end], dtype=np.float32).copy()
        focus_clip = np.asarray(audio[start:end], dtype=np.float32).copy()
        melody_clip = np.asarray(melody_audio[start:end], dtype=np.float32).copy()
        fade = min(len(original_clip) // 4, int(sample_rate * 0.12))
        if fade > 1:
            envelope = np.ones(len(original_clip), dtype=np.float32)
            envelope[:fade] = np.linspace(0, 1, fade, dtype=np.float32)
            envelope[-fade:] = np.linspace(1, 0, fade, dtype=np.float32)
            original_clip *= envelope
        sf.write(destination / original_name, original_clip, sample_rate, subtype="PCM_16")
        sf.write(destination / focus_name, focus_clip, sample_rate, subtype="PCM_16")
        sf.write(destination / melody_clip_name, melody_clip, sample_rate, subtype="PCM_16")
        hook_previews.append(
            {
                "hook_id": hook["id"],
                "label": hook["id"].replace("hook-", ""),
                "start_s": _json_float(start_s),
                "end_s": _json_float(end_s),
                "original": original_name,
                "focus": focus_name,
                "melody": melody_clip_name,
            }
        )
        reel_parts.append(original_clip)

    if reel_parts:
        silence = np.zeros(int(sample_rate * 0.28), dtype=np.float32)
        reel = np.concatenate(
            [part for index, clip in enumerate(reel_parts) for part in ([clip, silence] if index < len(reel_parts) - 1 else [clip])]
        )
        max_samples = int(sample_rate * 30)
        sf.write(destination / "hook-reel.wav", reel[:max_samples], sample_rate, subtype="PCM_16")
        del reel

    explanation = _build_explanation(duration_s, bpm, key, len(notes), motifs, hooks, separation)
    listening_summary = {
        "explanation": explanation,
        "motif_previews": motif_previews,
        "hook_previews": hook_previews,
        "hooks": hooks,
    }
    (destination / "listening-summary.json").write_text(
        json.dumps(listening_summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    del melody_audio
    gc.collect()
    return explanation, motif_previews, hook_previews


def _write_speech_result(
    *,
    source: Path,
    normalised: Path,
    destination: Path,
    run_id: str,
    display_name: str,
    display_stem: str,
    original_audio: np.ndarray,
    sample_rate: int,
    duration_s: float,
) -> dict[str, Any]:
    speech = analyse_speech_prosody(original_audio, sample_rate, duration_s)
    emotion_vad = analyse_emotion_vad(
        original_audio,
        sample_rate,
        duration_s,
        acoustic_activation_score=speech["activation"]["score"],
    )
    speech["emotion_vad"] = emotion_vad
    vad = emotion_vad["overall"]
    analysis = {
        "schema_version": "0.8",
        "track": {
            "id": display_stem,
            "duration_s": _json_float(duration_s),
            "content_hash": _sha256(source),
            "title": display_stem,
        },
        "analysis": {
            "run_id": run_id,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "kind": "speech",
            "model_versions": {
                "prosody": "MelodyMap continuous-speech-prosody-0.7",
                "pitch": "librosa-pYIN-continuous-F0",
                "emotion_vad": "audeering/wav2small-2.0-local",
            },
            "confidence": speech["metrics"]["extraction_confidence"],
            "bpm": None,
            "key": None,
        },
        "beats": [],
        "sections": [],
        "motifs": [],
        "hooks": [],
        "energy_curve": [],
        "speech_prosody": speech,
    }
    (destination / "analysis.json").write_text(
        json.dumps(analysis, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (destination / "notes.json").write_text("[]\n", encoding="utf-8")
    (destination / "speech-prosody.json").write_text(
        json.dumps(speech, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (destination / "emotion-vad.json").write_text(
        json.dumps(emotion_vad, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    with (destination / "speech-contour.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["time_s", "f0_hz", "relative_semitones", "intensity_db", "active"],
        )
        writer.writeheader()
        writer.writerows(speech["contour"])
    with (destination / "emotion-vad-timeline.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["start_s", "end_s", "center_s", "arousal", "dominance", "valence"],
        )
        writer.writeheader()
        writer.writerows(emotion_vad["timeline"])

    metrics = speech["metrics"]
    explanation = {
        "headline": f"{speech['headline']} 模型听感为：愉悦度{vad['valence_label']}、激活度{vad['arousal_label']}、支配感{vad['dominance_label']}。",
        "plain_language": f"{speech['plain_language']} 当前 VAD 模型不确定度为 {round(emotion_vad['uncertainty']['score']*100)}%。",
        "facts": speech["facts"]
        + [
            f"本地 Wav2Small 输出：Valence {vad['valence']:.2f}、Arousal {vad['arousal']:.2f}、Dominance {vad['dominance']:.2f}。",
            "情绪类别是由 VAD 坐标到原型的距离推导，不是模型直接分类。",
            "当前权重只限非商业研究；商业使用需要另行许可或使用自有合规数据训练。",
        ],
    }
    artifacts = {
        "analysis": "analysis.json",
        "notes_json": "notes.json",
        "audio": normalised.name,
        "speech_prosody": "speech-prosody.json",
        "speech_contour_csv": "speech-contour.csv",
        "emotion_vad": "emotion-vad.json",
        "emotion_vad_timeline": "emotion-vad-timeline.csv",
    }
    manifest = {
        "run_id": run_id,
        "source_name": display_name,
        "summary": {
            "kind": "speech",
            "duration_s": _json_float(duration_s),
            "bpm": None,
            "key": None,
            "note_count": 0,
            "beat_count": 0,
            "motif_count": 0,
            "hook_count": 0,
            "median_f0_hz": metrics["median_f0_hz"],
            "pitch_range_st": metrics["pitch_range_st"],
            "intensity_range_db": metrics["intensity_range_db"],
            "speech_pulse_rate_hz": metrics["speech_pulse_rate_hz"],
            "activation_score": speech["activation"]["score"],
            "vad_arousal": vad["arousal"],
            "vad_dominance": vad["dominance"],
            "vad_valence": vad["valence"],
            "vad_uncertainty": emotion_vad["uncertainty"]["score"],
            "emphasis_count": len(speech["emphasis_events"]),
            "phrase_shift_count": len(speech["phrase_shifts"]),
        },
        "explanation": explanation,
        "motif_previews": [],
        "hook_previews": [],
        "arrangement_previews": [],
        "separation": None,
        "warnings": [],
        "artifacts": artifacts,
    }
    (destination / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return {"analysis": analysis, "notes": [], **manifest}


def analyse_audio(
    source_path: str | Path,
    output_dir: str | Path | None = None,
    run_id: str | None = None,
    include_beats: bool = True,
    source_name: str | None = None,
    separate_vocals: bool = False,
    analysis_mode: str = "music",
) -> dict[str, Any]:
    source = Path(source_path).resolve()
    if not source.is_file():
        raise FileNotFoundError(source)

    run_id = run_id or datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]
    display_name = Path(source_name).name if source_name else source.name
    display_stem = Path(display_name).stem or source.stem
    destination = Path(output_dir) if output_dir else RESULTS_DIR / run_id
    destination.mkdir(parents=True, exist_ok=True)
    normalised = destination / "normalized.wav"
    _normalise_audio(source, normalised)

    original_audio, sample_rate = librosa.load(normalised, sr=22050, mono=True)
    duration_s = float(librosa.get_duration(y=original_audio, sr=sample_rate))
    if duration_s < 0.5:
        raise ValueError("Audio must be at least 0.5 seconds long.")

    if analysis_mode == "speech":
        return _write_speech_result(
            source=source,
            normalised=normalised,
            destination=destination,
            run_id=run_id,
            display_name=display_name,
            display_stem=display_stem,
            original_audio=original_audio,
            sample_rate=sample_rate,
            duration_s=duration_s,
        )
    if analysis_mode != "music":
        raise ValueError(f"Unsupported analysis mode: {analysis_mode}")

    separation: dict[str, Any] | None = None
    analysis_wav = normalised
    audio = original_audio
    if separate_vocals:
        separation = _separate_vocals(normalised, destination)
        if separation["used_vocals_for_analysis"]:
            analysis_wav = destination / "vocals.wav"
            audio, sample_rate = librosa.load(analysis_wav, sr=22050, mono=True)

    model_output, midi_data, raw_note_events = predict(str(analysis_wav))
    # The raw frame tensors are not part of the product output and can be large
    # for full songs. Release them before beat and visualization analysis.
    del model_output
    gc.collect()
    midi_path = destination / "transcription.mid"
    midi_data.write(str(midi_path))
    notes = _note_dicts(raw_note_events)
    lead_score = extract_lead_score(notes, duration_s)

    beats: list[float] = []
    downbeats: list[float] = []
    warnings: list[str] = []
    if include_beats:
        try:
            beats, downbeats = _analyse_beats(normalised)
        except Exception as exc:  # The rest of the analysis remains useful.
            warnings.append(f"Beat analysis unavailable: {exc}")

    bpm: float | None = None
    if len(beats) >= 2:
        intervals = np.diff(beats)
        intervals = intervals[(intervals > 0.2) & (intervals < 2.5)]
        if len(intervals):
            bpm = _json_float(60.0 / float(np.median(intervals)), 2)

    chroma = _compact_chroma(original_audio, sample_rate)
    motifs = _discover_motifs(notes, duration_s)
    hooks = _score_hooks(
        motifs=motifs,
        notes=notes,
        audio=audio,
        sample_rate=sample_rate,
        duration_s=duration_s,
        separation=separation,
    )
    energy_curve = _energy_curve(audio, sample_rate)
    key_estimate = _estimate_key(chroma)
    arrangement_guide = generate_arrangement_guide(
        audio=original_audio,
        sample_rate=sample_rate,
        duration_s=duration_s,
        notes=notes,
        beats=beats,
        downbeats=downbeats,
        hooks=hooks,
        chroma=chroma,
        energy_curve=energy_curve,
        separation=separation,
        global_key=key_estimate,
    )
    arrangement_audio = generate_arrangement_audio(
        destination=destination,
        original_audio=original_audio,
        sample_rate=sample_rate,
        guide=arrangement_guide,
        beats=beats,
        bpm=bpm,
        global_key=key_estimate,
    )
    beat_objects = [
        {
            "time_s": _json_float(time),
            "strength": 1.0,
            "is_downbeat": any(abs(time - downbeat) <= 0.045 for downbeat in downbeats),
        }
        for time in beats
    ]
    confidence = min(0.45 + min(len(notes), 40) / 160 + (0.12 if len(beats) >= 4 else 0), 0.88)
    analysis = {
        "schema_version": "0.6",
        "track": {
            "id": display_stem,
            "duration_s": _json_float(duration_s),
            "content_hash": _sha256(source),
            "title": display_stem,
        },
        "analysis": {
            "run_id": run_id,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "model_versions": {
                "pitch": "spotify/basic-pitch-0.4.0-onnx",
                "beat": f"CPJKU/beat-this-1.1.0-{BEAT_MODEL_NAME}" if include_beats else "disabled",
                "motif": "MelodyMap interval-rhythm-ngram-0.1",
                "hook": "MelodyMap explainable-hook-ranker-0.3",
                "arrangement": "MelodyMap explainable-arrangement-guide-0.5",
                "arrangement_audio": "MelodyMap local-arrangement-synth-0.5",
                "lead_score": "MelodyMap polyphonic-lead-tracker-0.6",
                "separation": separation["model"] if separation else "disabled",
            },
            "confidence": _json_float(confidence),
            "bpm": bpm,
            "key": key_estimate,
        },
        "beats": beat_objects,
        "sections": [
            {
                "id": "section-1",
                "start_s": 0.0,
                "end_s": _json_float(duration_s),
                "label": "unknown",
                "confidence": 0.3,
            }
        ],
        "motifs": motifs,
        "hooks": hooks,
        "arrangement_guide": arrangement_guide,
        "arrangement_audio": arrangement_audio,
        "lead_score": lead_score,
        "energy_curve": energy_curve,
    }

    notes_path = destination / "notes.json"
    notes_path.write_text(json.dumps(notes, ensure_ascii=False, indent=2), encoding="utf-8")
    (destination / "lead-score.json").write_text(
        json.dumps(lead_score, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    with (destination / "notes.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=["start_s", "end_s", "pitch_midi", "amplitude"])
        writer.writeheader()
        writer.writerows(notes)

    overview_path = destination / "overview.png"
    try:
        _plot_overview(audio, sample_rate, notes, beats, motifs, chroma, overview_path)
    except Exception as exc:
        warnings.append(f"Overview visualization degraded: {type(exc).__name__}: {exc}")
        _write_plot_fallback(overview_path, exc)
    analysis_path = destination / "analysis.json"
    analysis_path.write_text(json.dumps(analysis, ensure_ascii=False, indent=2), encoding="utf-8")
    (destination / "arrangement-guide.json").write_text(
        json.dumps(arrangement_guide, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_arrangement_csv(destination / "arrangement-guide.csv", arrangement_guide)

    explanation, motif_previews, hook_previews = create_listening_artifacts(
        destination=destination,
        audio=audio,
        original_audio=original_audio,
        sample_rate=sample_rate,
        notes=notes,
        motifs=motifs,
        hooks=hooks,
        duration_s=duration_s,
        bpm=bpm,
        key=analysis["analysis"]["key"],
        separation=separation,
    )

    artifacts = {
        "analysis": "analysis.json",
        "notes_json": "notes.json",
        "notes_csv": "notes.csv",
        "midi": "transcription.mid",
        "overview": "overview.png",
        "audio": "normalized.wav",
        "melody_audio": "detected-melody.wav",
        "summary": "listening-summary.json",
        "arrangement_guide": "arrangement-guide.json",
        "arrangement_csv": "arrangement-guide.csv",
        "lead_score": "lead-score.json",
        **arrangement_audio["artifacts"],
    }
    if hook_previews:
        artifacts["hook_reel"] = "hook-reel.wav"
    if separation:
        artifacts.update(
            {
                "vocals": "vocals.wav",
                "instrumental": "instrumental.wav",
                "separation_log": "separation.log",
            }
        )

    manifest = {
        "run_id": run_id,
        "source_name": display_name,
        "summary": {
            "duration_s": _json_float(duration_s),
            "bpm": bpm,
            "key": analysis["analysis"]["key"],
            "note_count": len(notes),
            "beat_count": len(beats),
            "motif_count": len(motifs),
            "hook_count": len(hooks),
            "top_hook_score": hooks[0]["score"] if hooks else None,
            "arrangement_section_count": len(arrangement_guide["sections"]),
            "arrangement_audio_section_count": arrangement_audio["section_count"],
            "lead_voice_count": lead_score["voice_count"],
        },
        "explanation": explanation,
        "motif_previews": motif_previews,
        "hook_previews": hook_previews,
        "arrangement_previews": arrangement_audio["previews"],
        "separation": separation,
        "warnings": warnings,
        "artifacts": artifacts,
    }
    (destination / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return {"analysis": analysis, "notes": notes, **manifest}

