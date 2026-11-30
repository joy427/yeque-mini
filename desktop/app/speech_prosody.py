from __future__ import annotations

import math
from typing import Any

import librosa
import numpy as np
from scipy.signal import find_peaks, medfilt


def _round(value: float, digits: int = 3) -> float:
    return round(float(value), digits)


def _clip01(value: float) -> float:
    return float(np.clip(value, 0.0, 1.0))


def _smooth(values: np.ndarray, frames: int) -> np.ndarray:
    if len(values) == 0:
        return values
    frames = max(1, int(frames))
    kernel = np.ones(frames, dtype=np.float32) / frames
    return np.convolve(values, kernel, mode="same")


def _fill_pitch(values: np.ndarray, fallback: float) -> np.ndarray:
    valid = np.isfinite(values)
    if not np.any(valid):
        return np.full_like(values, fallback, dtype=np.float64)
    positions = np.arange(len(values), dtype=np.float64)
    return np.interp(positions, positions[valid], values[valid]).astype(np.float64)


def _segments_from_mask(
    mask: np.ndarray,
    times: np.ndarray,
    frame_seconds: float,
    maximum_gap_s: float,
    minimum_duration_s: float,
) -> list[tuple[int, int]]:
    indexes = np.flatnonzero(mask)
    if not len(indexes):
        return []
    maximum_gap_frames = max(1, int(round(maximum_gap_s / frame_seconds)))
    groups: list[tuple[int, int]] = []
    start = previous = int(indexes[0])
    for index in indexes[1:]:
        index = int(index)
        if index - previous > maximum_gap_frames:
            if float(times[previous] - times[start] + frame_seconds) >= minimum_duration_s:
                groups.append((start, previous))
            start = index
        previous = index
    if float(times[previous] - times[start] + frame_seconds) >= minimum_duration_s:
        groups.append((start, previous))
    return groups


def analyse_speech_prosody(
    audio: np.ndarray,
    sample_rate: int,
    duration_s: float,
) -> dict[str, Any]:
    """Extract an explainable speech-prosody profile without claiming inner emotion.

    The output deliberately models expressive activation and emphasis. Valence is
    not inferred from acoustics alone because the same contour can represent
    excitement, anger, quotation, irony, or lexical tone.
    """

    frame_length = 2048
    hop_length = 256
    frame_seconds = hop_length / sample_rate
    f0, voiced_flag, voiced_probability = librosa.pyin(
        audio,
        fmin=librosa.note_to_hz("C2"),
        fmax=librosa.note_to_hz("C6"),
        sr=sample_rate,
        frame_length=frame_length,
        hop_length=hop_length,
        center=True,
    )
    rms = librosa.feature.rms(
        y=audio,
        frame_length=frame_length,
        hop_length=hop_length,
        center=True,
    )[0]
    length = min(len(f0), len(rms))
    f0 = np.asarray(f0[:length], dtype=np.float64)
    rms = np.asarray(rms[:length], dtype=np.float64)
    voiced_flag = np.asarray(voiced_flag[:length], dtype=bool)
    voiced_probability = np.asarray(voiced_probability[:length], dtype=np.float64)
    times = librosa.frames_to_time(np.arange(length), sr=sample_rate, hop_length=hop_length)

    reference_rms = max(float(np.max(rms)), 1e-8)
    intensity_db = librosa.amplitude_to_db(np.maximum(rms, 1e-8), ref=reference_rms)
    active = intensity_db >= -42.0
    voiced = active & voiced_flag & np.isfinite(f0)
    if int(np.sum(voiced)) < max(8, int(0.18 / frame_seconds)):
        raise ValueError("没有检测到足够稳定的有声语音；请使用更清晰、距离麦克风更近的说话录音。")

    median_f0 = float(np.median(f0[voiced]))
    filled_f0 = _fill_pitch(np.where(voiced, f0, np.nan), median_f0)
    smoothing_frames = max(3, int(round(0.19 / frame_seconds)) | 1)
    smooth_f0 = medfilt(filled_f0, kernel_size=smoothing_frames)
    relative_st = 12.0 * np.log2(np.maximum(smooth_f0, 1e-6) / median_f0)
    relative_st[~voiced] = np.nan
    smooth_intensity = _smooth(intensity_db, max(3, int(round(0.12 / frame_seconds))))

    voiced_f0 = f0[voiced]
    f0_p10, f0_p90 = np.percentile(voiced_f0, [10, 90])
    pitch_range_st = 12.0 * math.log2(max(float(f0_p90), 1e-6) / max(float(f0_p10), 1e-6))
    active_intensity = intensity_db[active]
    intensity_p10, intensity_p90 = np.percentile(active_intensity, [10, 90])
    intensity_range_db = float(intensity_p90 - intensity_p10)
    baseline_intensity = float(np.median(intensity_db[voiced]))

    phrase_ranges = _segments_from_mask(
        active,
        times,
        frame_seconds,
        maximum_gap_s=0.30,
        minimum_duration_s=0.35,
    )
    phrases: list[dict[str, Any]] = []
    for number, (start_index, end_index) in enumerate(phrase_ranges, 1):
        local_voiced = voiced[start_index : end_index + 1]
        local_f0 = f0[start_index : end_index + 1][local_voiced]
        local_db = intensity_db[start_index : end_index + 1]
        if not len(local_f0):
            continue
        phrase_f0 = float(np.median(local_f0))
        shift_st = 12.0 * math.log2(phrase_f0 / median_f0)
        phrases.append(
            {
                "index": number,
                "start_s": _round(times[start_index]),
                "end_s": _round(min(duration_s, times[end_index] + frame_seconds)),
                "duration_s": _round(times[end_index] - times[start_index] + frame_seconds),
                "median_f0_hz": _round(phrase_f0, 1),
                "baseline_shift_st": _round(shift_st, 2),
                "median_intensity_db": _round(float(np.median(local_db)), 1),
            }
        )

    phrase_shifts: list[dict[str, Any]] = []
    for previous, current in zip(phrases, phrases[1:]):
        delta = float(current["baseline_shift_st"] - previous["baseline_shift_st"])
        if abs(delta) < 2.0:
            continue
        magnitude = abs(delta)
        phrase_shifts.append(
            {
                "time_s": current["start_s"],
                "from_phrase": previous["index"],
                "to_phrase": current["index"],
                "direction": "升高" if delta > 0 else "降低",
                "interval_st": _round(delta, 2),
                "level": "纯五度量级" if magnitude >= 6.5 else "明显变调" if magnitude >= 4.0 else "轻度转折",
                "interpretation": "可能是新的表达姿态或强调；普通话中也可能来自词汇声调，必须结合文字和上下文。",
            }
        )

    intensity_delta = smooth_intensity - baseline_intensity
    emphasis_mask = voiced & (
        ((np.abs(relative_st) >= 3.2) & (intensity_delta >= 1.2))
        | ((np.abs(relative_st) >= 5.0) & (intensity_delta >= -0.5))
        | (intensity_delta >= 5.5)
    )
    emphasis_ranges = _segments_from_mask(
        emphasis_mask,
        times,
        frame_seconds,
        maximum_gap_s=0.13,
        minimum_duration_s=0.11,
    )
    emphasis_events: list[dict[str, Any]] = []
    for start_index, end_index in emphasis_ranges:
        local_pitch = relative_st[start_index : end_index + 1]
        local_delta = intensity_delta[start_index : end_index + 1]
        valid_pitch = local_pitch[np.isfinite(local_pitch)]
        if not len(valid_pitch):
            continue
        signed_peak = float(valid_pitch[np.argmax(np.abs(valid_pitch))])
        loudness_peak = float(np.max(local_delta))
        magnitude = abs(signed_peak)
        if magnitude >= 7.0 and loudness_peak >= 2.0:
            strength = "强烈强调"
        elif magnitude >= 5.0 or loudness_peak >= 5.5:
            strength = "明显强调"
        else:
            strength = "可能强调"
        emphasis_events.append(
            {
                "start_s": _round(times[start_index]),
                "end_s": _round(min(duration_s, times[end_index] + frame_seconds)),
                "pitch_shift_st": _round(signed_peak, 2),
                "intensity_delta_db": _round(loudness_peak, 1),
                "direction": "升高" if signed_peak >= 0 else "降低",
                "strength": strength,
                "perfect_fifth_scale": magnitude >= 6.5,
            }
        )
    emphasis_events.sort(
        key=lambda item: abs(float(item["pitch_shift_st"])) + max(0.0, float(item["intensity_delta_db"])) / 2,
        reverse=True,
    )
    emphasis_events = sorted(emphasis_events[:24], key=lambda item: float(item["start_s"]))

    onset_envelope = librosa.onset.onset_strength(
        y=audio,
        sr=sample_rate,
        hop_length=hop_length,
        aggregate=np.median,
    )
    if len(onset_envelope):
        prominence = max(float(np.percentile(onset_envelope, 65)) * 0.35, 0.02)
        peaks, _ = find_peaks(
            onset_envelope,
            distance=max(1, int(round(0.11 / frame_seconds))),
            prominence=prominence,
        )
    else:
        peaks = np.asarray([], dtype=int)
    active_duration = max(frame_seconds * float(np.sum(active)), frame_seconds)
    pulse_rate = float(len(peaks) / active_duration)

    pitch_component = _clip01((pitch_range_st - 2.5) / 10.5)
    intensity_component = _clip01((intensity_range_db - 5.0) / 20.0)
    pulse_component = _clip01((pulse_rate - 1.0) / 4.0)
    emphasis_component = _clip01(len(emphasis_events) / max(duration_s / 3.0, 1.0))
    activation = round(
        100
        * (
            0.38 * pitch_component
            + 0.27 * intensity_component
            + 0.20 * pulse_component
            + 0.15 * emphasis_component
        )
    )
    activation_label = "高激活表达" if activation >= 68 else "中等激活表达" if activation >= 38 else "低激活表达"

    voiced_seconds = float(np.sum(voiced) * frame_seconds)
    extraction_confidence = _clip01(0.35 + min(voiced_seconds, 8.0) / 16.0 + float(np.nanmean(voiced_probability[voiced])) * 0.25)

    step = max(1, int(math.ceil(length / 1400)))
    contour: list[dict[str, Any]] = []
    for index in range(0, length, step):
        contour.append(
            {
                "time_s": _round(times[index]),
                "f0_hz": _round(f0[index], 1) if voiced[index] and np.isfinite(f0[index]) else None,
                "relative_semitones": _round(relative_st[index], 2) if voiced[index] and np.isfinite(relative_st[index]) else None,
                "intensity_db": _round(intensity_db[index], 1),
                "active": bool(active[index]),
            }
        )

    facts = [
        f"有声段中位音高约 {median_f0:.1f} Hz；10%–90% 音高跨度约 {pitch_range_st:.1f} 半音。",
        f"响度动态范围约 {intensity_range_db:.1f} dB；语音脉冲代理约 {pulse_rate:.1f} 次/秒。",
        f"发现 {len(emphasis_events)} 个强调候选，以及 {len(phrase_shifts)} 个句间明显音高转折。",
        "激活度只描述声音表现得平静还是活跃；正面/负面情绪不能仅凭音高确定。",
    ]
    headline = f"这段声音呈现{activation_label}，表达激活度约 {activation}/100。"
    if emphasis_events:
        strongest = max(emphasis_events, key=lambda item: abs(float(item["pitch_shift_st"])))
        plain_language = (
            f"最明显的语气变化出现在约 {strongest['start_s']:.1f} 秒，"
            f"音高相对片段基线{strongest['direction']} {abs(float(strongest['pitch_shift_st'])):.1f} 半音，"
            f"同时响度变化 {float(strongest['intensity_delta_db']):+.1f} dB。"
        )
    else:
        plain_language = "没有发现同时具备明显音高或响度变化的持续强调片段。"

    return {
        "version": "0.7",
        "method": "continuous F0, intensity, temporal-pulse and phrase-shift analysis",
        "headline": headline,
        "plain_language": plain_language,
        "facts": facts,
        "activation": {
            "score": activation,
            "label": activation_label,
            "components": {
                "pitch_dynamics": round(pitch_component * 100),
                "intensity_dynamics": round(intensity_component * 100),
                "temporal_activity": round(pulse_component * 100),
                "emphasis_density": round(emphasis_component * 100),
            },
            "meaning": "声音表达的活跃程度，不等同于愤怒、快乐或真实心理状态。",
        },
        "valence": {
            "status": "not_inferred",
            "reason": "仅凭声学线索无法可靠区分兴奋、愤怒、讽刺、表演或普通话词汇声调。",
        },
        "metrics": {
            "median_f0_hz": _round(median_f0, 1),
            "f0_p10_hz": _round(f0_p10, 1),
            "f0_p90_hz": _round(f0_p90, 1),
            "pitch_range_st": _round(pitch_range_st, 2),
            "intensity_range_db": _round(intensity_range_db, 1),
            "speech_pulse_rate_hz": _round(pulse_rate, 2),
            "voice_activity_ratio": _round(float(np.mean(active)), 3),
            "voiced_ratio": _round(float(np.mean(voiced)), 3),
            "voiced_seconds": _round(voiced_seconds, 2),
            "extraction_confidence": _round(extraction_confidence, 2),
        },
        "baseline": {
            "scope": "本次录音内部基线",
            "median_f0_hz": _round(median_f0, 1),
            "median_intensity_db": _round(baseline_intensity, 1),
            "personal_calibration_available": False,
            "note": "跨录音比较前应采集同一用户的平静语音作为长期个人基线。",
        },
        "phrases": phrases,
        "phrase_shifts": phrase_shifts,
        "emphasis_events": emphasis_events,
        "contour": contour,
        "evidence_base": [
            {
                "name": "RAVDESS speech and song",
                "url": "https://doi.org/10.1371/journal.pone.0196391",
                "scope": "同一体系中的情绪说话与歌唱，并包含强度标注。",
            },
            {
                "name": "ESD Chinese and English emotional speech",
                "url": "https://arxiv.org/abs/2105.14762",
                "scope": "中文与英文情绪语音训练候选数据。",
            },
            {
                "name": "DEAM music emotion",
                "url": "https://cvml.unige.ch/databases/DEAM/",
                "scope": "音乐逐秒愉悦度与激活度标注。",
            },
            {
                "name": "Speech acoustic correlates systematic review",
                "url": "https://pmc.ncbi.nlm.nih.gov/articles/PMC12289014/",
                "scope": "F0、响度、语速和音质与压力或负性表达的证据边界。",
            },
        ],
        "disclaimer": (
            "v0.7 是数据依据明确的声学解释器，不是心理诊断，也没有把五度变化硬编码为某种情绪。"
            "普通话词汇声调、说话内容、个体音域和录音距离都可能改变结果。"
        ),
    }
