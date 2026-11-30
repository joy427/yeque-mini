from __future__ import annotations

import math
from typing import Any

import numpy as np


PITCH_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def _round(value: float, digits: int = 4) -> float:
    return round(float(value), digits)


def _pitch_name(midi: int) -> str:
    return f"{PITCH_NAMES[midi % 12]}{midi // 12 - 1}"


def _cluster_onsets(notes: list[dict[str, Any]], tolerance_s: float = 0.12) -> list[list[dict[str, Any]]]:
    ordered = sorted(
        (
            item
            for item in notes
            if 30 <= int(item["pitch_midi"]) <= 103
            and float(item["end_s"]) - float(item["start_s"]) >= 0.045
        ),
        key=lambda item: (float(item["start_s"]), -float(item.get("amplitude", 0.0))),
    )
    clusters: list[list[dict[str, Any]]] = []
    anchors: list[float] = []
    for note in ordered:
        onset = float(note["start_s"])
        if not clusters or onset - anchors[-1] > tolerance_s:
            clusters.append([note])
            anchors.append(onset)
        else:
            clusters[-1].append(note)
    return clusters


def _event_salience(note: dict[str, Any], low_amp: float, high_amp: float) -> float:
    amplitude = float(note.get("amplitude", 0.0))
    amplitude_score = float(np.clip((amplitude - low_amp) / max(high_amp - low_amp, 1e-6), 0, 1))
    duration = max(0.0, float(note["end_s"]) - float(note["start_s"]))
    duration_score = float(np.clip(math.sqrt(duration / 0.65), 0, 1))
    pitch = int(note["pitch_midi"])
    register_score = float(np.clip(1.0 - abs(pitch - 72) / 48.0, 0, 1))
    return amplitude_score * 0.58 + duration_score * 0.24 + register_score * 0.18


def _merge_events(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not events:
        return []
    events = sorted(events, key=lambda item: item["start_s"])
    merged: list[dict[str, Any]] = []
    for event in events:
        if (
            merged
            and event["pitch_midi"] == merged[-1]["pitch_midi"]
            and event["start_s"] - merged[-1]["end_s"] <= 0.09
        ):
            merged[-1]["end_s"] = max(merged[-1]["end_s"], event["end_s"])
            merged[-1]["salience"] = max(merged[-1]["salience"], event["salience"])
        else:
            merged.append(dict(event))
    for index in range(len(merged) - 1):
        if merged[index]["end_s"] > merged[index + 1]["start_s"]:
            merged[index]["end_s"] = max(merged[index]["start_s"] + 0.045, merged[index + 1]["start_s"])
        merged[index]["duration_s"] = _round(merged[index]["end_s"] - merged[index]["start_s"], 3)
    merged[-1]["duration_s"] = _round(merged[-1]["end_s"] - merged[-1]["start_s"], 3)
    return merged


def extract_lead_score(
    notes: list[dict[str, Any]],
    duration_s: float,
    maximum_voices: int = 3,
) -> dict[str, Any]:
    """Extract up to three explainable lead-line candidates from polyphonic note events."""
    amplitudes = np.asarray([float(item.get("amplitude", 0.0)) for item in notes], dtype=np.float32)
    low_amp = float(np.percentile(amplitudes, 35)) if len(amplitudes) else 0.0
    high_amp = float(np.percentile(amplitudes, 94)) if len(amplitudes) else 1.0
    clusters = _cluster_onsets(notes)
    voices = [
        {"events": [], "last_pitch": None, "last_end": -10.0, "saliences": []}
        for _ in range(maximum_voices)
    ]

    for cluster in clusters:
        candidates = []
        for note in cluster:
            salience = _event_salience(note, low_amp, high_amp)
            candidates.append((note, salience))
        candidates.sort(key=lambda pair: (pair[1], int(pair[0]["pitch_midi"])), reverse=True)
        candidates = candidates[:10]
        used: set[int] = set()
        first_salience = candidates[0][1] if candidates else 0.0
        selected_pitches: list[int] = []

        for voice_index, voice in enumerate(voices):
            best: tuple[int, dict[str, Any], float, float] | None = None
            for candidate_index, (note, salience) in enumerate(candidates):
                if candidate_index in used:
                    continue
                pitch = int(note["pitch_midi"])
                if voice_index and any(abs(pitch - other) < 3 for other in selected_pitches):
                    continue
                if voice_index == 1 and salience < first_salience * 0.52:
                    continue
                if voice_index == 2 and salience < first_salience * 0.70:
                    continue
                start = float(note["start_s"])
                gap = start - float(voice["last_end"])
                last_pitch = voice["last_pitch"]
                continuity = 0.0
                if last_pitch is not None and gap <= 2.8:
                    continuity = 0.34 * math.exp(-abs(pitch - int(last_pitch)) / 6.5)
                register_bias = (pitch - 60) / 160.0 if voice_index == 0 else 0.0
                overlap_penalty = 0.18 if gap < -0.04 else 0.0
                score = salience + continuity + register_bias - overlap_penalty
                if best is None or score > best[3]:
                    best = (candidate_index, note, salience, score)
            if best is None:
                continue
            candidate_index, note, salience, _ = best
            threshold = (0.22, 0.34, 0.42)[voice_index]
            if salience < threshold:
                continue
            used.add(candidate_index)
            pitch = int(note["pitch_midi"])
            start = float(note["start_s"])
            end = float(note["end_s"])
            event = {
                "start_s": _round(start),
                "end_s": _round(end),
                "duration_s": _round(end - start, 3),
                "pitch_midi": pitch,
                "pitch_name": _pitch_name(pitch),
                "salience": _round(salience, 3),
            }
            voice["events"].append(event)
            voice["saliences"].append(salience)
            voice["last_pitch"] = pitch
            voice["last_end"] = end
            selected_pitches.append(pitch)

    main_count = max(1, len(voices[0]["events"]))
    tracks: list[dict[str, Any]] = []
    colors = ["primary", "orange", "purple"]
    for index, voice in enumerate(voices):
        events = _merge_events(voice["events"])
        if not events:
            continue
        count_ratio = len(events) / main_count
        mean_salience = float(np.mean(voice["saliences"])) if voice["saliences"] else 0.0
        if index == 1 and (count_ratio < 0.22 or mean_salience < 0.42):
            continue
        if index == 2 and (count_ratio < 0.16 or mean_salience < 0.50):
            continue
        sounding = sum(max(0.0, item["end_s"] - item["start_s"]) for item in events)
        tracks.append(
            {
                "id": f"lead-{chr(65 + index)}",
                "label": f"主导线 {chr(65 + index)}",
                "rank": index + 1,
                "color": colors[index],
                "note_count": len(events),
                "coverage": _round(min(sounding / max(duration_s, 1e-6), 1.0), 3),
                "confidence": _round(float(np.clip(0.35 + mean_salience * 0.55, 0.35, 0.9)), 2),
                "events": events,
            }
        )

    return {
        "version": "0.6",
        "method": "polyphonic onset salience and pitch-continuity tracking",
        "headline": f"识别出 {len(tracks)} 条主导音符候选线；播放原曲时乐谱会同步翻页并高亮当前音符。",
        "voice_count": len(tracks),
        "window_s": 16.0,
        "tracks": tracks,
        "confidence_note": "候选线根据响度、时值、音区和前后音高连续性排序；多声部混音中可能包含贝斯、和声或高音伴奏。",
        "disclaimer": "这是从整曲复音识别结果中提取的可解释候选乐谱，不等同于人工扒谱。需要出版级乐谱时应分离声部并人工校订节奏、连音与调号。",
    }
