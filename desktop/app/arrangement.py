from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any

import librosa
import numpy as np


PITCH_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

EVIDENCE_BASE = [
    {
        "name": "Harmonix Set",
        "scope": "912 首流行歌曲的人工节拍、强拍和功能段落",
        "url": "https://github.com/urinieto/harmonixset",
    },
    {
        "name": "SALAMI",
        "scope": "大规模多层级歌曲结构人工标注",
        "url": "https://github.com/DDMAL/salami-data-public",
    },
    {
        "name": "Isophonics Reference Annotations",
        "scope": "和弦、起音与段落参考标注",
        "url": "https://isophonics.net/datasets",
    },
    {
        "name": "MedleyDB 2.0",
        "scope": "196 首多轨作品、乐器活动与旋律标注",
        "url": "https://medleydb.weebly.com/",
    },
    {
        "name": "MUSDB18",
        "scope": "人声、鼓、贝斯、其他声部的分轨研究基准",
        "url": "https://github.com/sigsep/sigsep-mus-db",
    },
    {
        "name": "Slakh2100",
        "scope": "2,100 首带乐器 MIDI 与独立声部的多轨音乐",
        "url": "https://github.com/ethman/slakh-generation",
    },
    {
        "name": "DEAM",
        "scope": "1,802 首逐秒与整曲效价/唤醒度情绪标注",
        "url": "https://cvml.unige.ch/databases/DEAM/",
    },
]


def _round(value: float, digits: int = 3) -> float:
    return round(float(value), digits)


def _bar_group_boundaries(
    duration_s: float,
    beats: list[float],
    downbeats: list[float],
    maximum_sections: int = 12,
) -> tuple[list[tuple[float, float]], str, int]:
    bar_starts = sorted(float(value) for value in downbeats if 0 <= value < duration_s)
    basis = "Beat This! 强拍"
    if len(bar_starts) < 3 and len(beats) >= 12:
        bar_starts = [float(value) for value in beats[::4] if 0 <= value < duration_s]
        basis = "节拍推定四拍小节"
    if len(bar_starts) < 3:
        target = 16.0
        count = max(1, min(maximum_sections, int(math.ceil(duration_s / target))))
        boundaries = np.linspace(0, duration_s, count + 1)
        return [(_round(a), _round(b)) for a, b in zip(boundaries[:-1], boundaries[1:])], "固定时窗", 0

    if bar_starts[0] > 1.5:
        bar_starts.insert(0, 0.0)
    bars_per_section = max(8, int(math.ceil((len(bar_starts) - 1) / maximum_sections)))
    bars_per_section = int(math.ceil(bars_per_section / 4) * 4)
    starts = bar_starts[::bars_per_section]
    if starts[-1] < duration_s - 1.0:
        starts.append(duration_s)
    else:
        starts[-1] = duration_s
    windows = [(starts[index], starts[index + 1]) for index in range(len(starts) - 1)]
    if len(windows) >= 2 and windows[-1][1] - windows[-1][0] < 4.0:
        windows[-2] = (windows[-2][0], windows[-1][1])
        windows.pop()
    return [(_round(a), _round(b)) for a, b in windows], basis, bars_per_section


def _chord_templates() -> tuple[np.ndarray, list[str]]:
    templates: list[np.ndarray] = []
    labels: list[str] = []
    for root, name in enumerate(PITCH_NAMES):
        for quality, intervals in (("maj", (0, 4, 7)), ("min", (0, 3, 7))):
            template = np.full(12, 0.08, dtype=np.float32)
            template[root] = 1.0
            template[(root + intervals[1]) % 12] = 0.82
            template[(root + intervals[2]) % 12] = 0.72
            template /= max(float(np.linalg.norm(template)), 1e-8)
            templates.append(template)
            labels.append(f"{name}:{quality}")
    return np.stack(templates), labels


CHORD_TEMPLATES, CHORD_LABELS = _chord_templates()


def _estimate_chord_sequence(
    chroma: np.ndarray,
    start_s: float,
    end_s: float,
    duration_s: float,
    slots: int = 4,
) -> tuple[list[str], float]:
    if chroma.size == 0 or duration_s <= 0:
        return [], 0.0
    frame_count = chroma.shape[1]
    sequence: list[str] = []
    confidences: list[float] = []
    for slot in range(slots):
        slot_start = start_s + (end_s - start_s) * slot / slots
        slot_end = start_s + (end_s - start_s) * (slot + 1) / slots
        left = int(np.clip(slot_start / duration_s * frame_count, 0, frame_count - 1))
        right = int(np.clip(slot_end / duration_s * frame_count, left + 1, frame_count))
        profile = np.mean(chroma[:, left:right], axis=1).astype(np.float32)
        norm = float(np.linalg.norm(profile))
        if norm <= 1e-8:
            continue
        scores = CHORD_TEMPLATES @ (profile / norm)
        order = np.argsort(scores)[::-1]
        best = int(order[0])
        margin = float((scores[best] - scores[int(order[1])]) / max(abs(float(scores[best])), 1e-6))
        label = CHORD_LABELS[best]
        if not sequence or sequence[-1] != label:
            sequence.append(label)
        confidences.append(float(np.clip(margin * 4.0, 0, 1)))
    return sequence, _round(float(np.mean(confidences)) if confidences else 0.0, 2)


def _notes_in_window(notes: list[dict[str, Any]], start_s: float, end_s: float) -> list[dict[str, Any]]:
    return [item for item in notes if float(item["start_s"]) < end_s and float(item["end_s"]) > start_s]


def _coverage_and_gaps(
    notes: list[dict[str, Any]], start_s: float, end_s: float, minimum_gap_s: float = 0.8
) -> tuple[float, list[dict[str, float]]]:
    intervals = sorted(
        (max(start_s, float(item["start_s"])), min(end_s, float(item["end_s"])))
        for item in notes
        if float(item["start_s"]) < end_s and float(item["end_s"]) > start_s
    )
    merged: list[list[float]] = []
    for left, right in intervals:
        if right <= left:
            continue
        if not merged or left > merged[-1][1] + 0.05:
            merged.append([left, right])
        else:
            merged[-1][1] = max(merged[-1][1], right)
    covered = sum(right - left for left, right in merged)
    gaps: list[dict[str, float]] = []
    cursor = start_s
    for left, right in merged:
        if left - cursor >= minimum_gap_s:
            gaps.append({"start_s": _round(cursor), "end_s": _round(left), "duration_s": _round(left - cursor, 2)})
        cursor = max(cursor, right)
    if end_s - cursor >= minimum_gap_s:
        gaps.append({"start_s": _round(cursor), "end_s": _round(end_s), "duration_s": _round(end_s - cursor, 2)})
    gaps.sort(key=lambda item: item["duration_s"], reverse=True)
    return float(np.clip(covered / max(end_s - start_s, 1e-8), 0, 1)), gaps[:3]


def _spectral_balance(audio: np.ndarray, sample_rate: int, start_s: float, end_s: float) -> dict[str, float]:
    left = max(0, int(start_s * sample_rate))
    right = min(len(audio), int(end_s * sample_rate))
    segment = np.asarray(audio[left:right], dtype=np.float32)
    if len(segment) < 2048:
        return {"low": 0.0, "mid": 0.0, "high": 0.0}
    spectrum = np.abs(librosa.stft(segment, n_fft=2048, hop_length=1024, center=False)) ** 2
    profile = np.mean(spectrum, axis=1)
    frequencies = librosa.fft_frequencies(sr=sample_rate, n_fft=2048)
    bands = {
        "low": float(np.sum(profile[frequencies < 180])),
        "mid": float(np.sum(profile[(frequencies >= 180) & (frequencies < 2500)])),
        "high": float(np.sum(profile[frequencies >= 2500])),
    }
    total = max(sum(bands.values()), 1e-12)
    return {key: _round(value / total, 3) for key, value in bands.items()}


def _mean_curve_value(curve: list[dict[str, float]], start_s: float, end_s: float) -> float:
    values = [float(item["value"]) for item in curve if start_s <= float(item["time_s"]) < end_s]
    return float(np.mean(values)) if values else 0.0


def _hook_ids_in_window(hooks: list[dict[str, Any]], start_s: float, end_s: float) -> list[str]:
    matched: list[str] = []
    for hook in hooks:
        for occurrence in hook.get("occurrences", []):
            if float(occurrence["start_s"]) < end_s and float(occurrence["end_s"]) > start_s:
                matched.append(hook["id"])
                break
    return matched


def _energy_label(value: float) -> str:
    if value < 0.28:
        return "低能量"
    if value < 0.52:
        return "中低能量"
    if value < 0.75:
        return "中高能量"
    return "高能量"


def _section_label(index: int, total: int, energy: float, previous: float, hook_ids: list[str]) -> str:
    if index == 0:
        return "开场建立"
    if index == total - 1:
        return "尾段收束"
    if hook_ids:
        return "Hook 支撑区"
    if energy - previous >= 0.14:
        return "能量推进区"
    if energy < 0.32:
        return "留白区"
    if energy >= 0.72:
        return "高能区"
    return "稳定叙事区"


def _recommendations(
    *,
    is_vocal: bool,
    energy: float,
    note_density: float,
    occupancy: float,
    gaps: list[dict[str, float]],
    spectrum: dict[str, float],
    hook_ids: list[str],
    chords: list[str],
    chord_confidence: float,
    rising: bool,
) -> tuple[list[dict[str, Any]], list[str], list[str]]:
    roles: list[dict[str, Any]] = []
    avoid: list[str] = []
    mix_moves: list[str] = []
    chord_text = " → ".join(chords) if chords else "当前和声"

    if hook_ids:
        roles.append(
            {
                "role": "Hook 支撑和声",
                "instruments": ["柔和 Pad", "长音弦乐", "低密度钢琴"],
                "action": f"围绕 {chord_text} 使用持续和弦音，第二次出现时再增加八度或宽度。",
                "priority": "high",
                "reason": "该段与已识别 Hook 重叠，应强化记忆点而不是增加新的主旋律。",
            }
        )
        avoid.append("避免在 Hook 上方持续叠加另一条抢注意力的主旋律")

    if is_vocal and (note_density >= 2.2 or occupancy >= 0.58):
        roles.append(
            {
                "role": "稀疏氛围层",
                "instruments": ["高通 Pad", "环境纹理", "弱起音弦乐"],
                "action": "使用长音和慢起音；只在歌词换气或句尾提高存在感。",
                "priority": "high",
                "reason": "人声较密，新增快速音符容易与歌词和旋律竞争。",
            }
        )
        avoid.append("避免与主唱同音区、同节奏的钢琴或吉他连续型伴奏")
        mix_moves.append("以人声为侧链，让新增氛围层在人声出现时轻微后退约 1–3 dB")
    elif gaps:
        longest = gaps[0]
        roles.append(
            {
                "role": "呼应句 / Fill",
                "instruments": ["短吉他句", "木管", "合成器 Pluck", "钢琴单音"],
                "action": f"优先放在 {longest['start_s']:.1f}–{longest['end_s']:.1f} 秒的空隙，句末回到当前和弦音。",
                "priority": "medium",
                "reason": "该位置存在可利用的人声或主旋律空隙。",
            }
        )

    if energy < 0.38:
        roles.append(
            {
                "role": "空间与铺垫",
                "instruments": ["低亮度 Pad", "房间质感", "反向尾音"],
                "action": "保持低密度，通过滤波、混响发送或音量自动化缓慢建立空间。",
                "priority": "medium",
                "reason": "当前为低能量段，配器职责是建立期待而非立即填满。",
            }
        )
    elif energy >= 0.7:
        roles.append(
            {
                "role": "高能支撑",
                "instruments": ["附加打击乐", "高八度和声层", "节奏型吉他或合成器"],
                "action": "增加宽度、八度或节奏层级，但保留主唱与 Hook 的中心位置。",
                "priority": "medium",
                "reason": "当前能量高，适合增加层级而不是单纯推高总音量。",
            }
        )

    if rising:
        roles.append(
            {
                "role": "段落过渡",
                "instruments": ["Riser", "鼓 Fill", "反向镲", "自动化噪声"],
                "action": "在下一段强拍前 1–2 小节逐步打开滤波或增加节奏密度。",
                "priority": "medium",
                "reason": "能量曲线正在上升，适合明确下一段入口。",
            }
        )

    if spectrum["low"] >= 0.42:
        avoid.append("低频已经拥挤，不建议新增持续低音或第二条贝斯线")
        mix_moves.append("新增 Pad、钢琴或效果层建议高通，避免覆盖底鼓与贝斯")
    if spectrum["mid"] >= 0.62:
        avoid.append("中频占用较高，避免再叠加厚重钢琴块和弦或失真吉他墙")
        mix_moves.append("优先通过换八度、减少音符或动态 EQ 腾出空间，而非固定大幅削频")
    if chord_confidence < 0.28:
        avoid.append("和声识别把握较低，不应直接照抄自动和弦；先用乐器或人工复核")

    return roles[:4], list(dict.fromkeys(avoid))[:4], list(dict.fromkeys(mix_moves))[:4]


def generate_arrangement_guide(
    *,
    audio: np.ndarray,
    sample_rate: int,
    duration_s: float,
    notes: list[dict[str, Any]],
    beats: list[float],
    downbeats: list[float],
    hooks: list[dict[str, Any]],
    chroma: np.ndarray,
    energy_curve: list[dict[str, float]],
    separation: dict[str, Any] | None,
    global_key: str | None,
) -> dict[str, Any]:
    windows, boundary_basis, bars_per_section = _bar_group_boundaries(duration_s, beats, downbeats)
    is_vocal = bool(separation and separation.get("used_vocals_for_analysis"))
    sections: list[dict[str, Any]] = []
    previous_energy = 0.0
    chord_confidences: list[float] = []

    for index, (start_s, end_s) in enumerate(windows):
        section_notes = _notes_in_window(notes, start_s, end_s)
        occupancy, gaps = _coverage_and_gaps(section_notes, start_s, end_s)
        energy = _mean_curve_value(energy_curve, start_s, end_s)
        spectrum = _spectral_balance(audio, sample_rate, start_s, end_s)
        chords, chord_confidence = _estimate_chord_sequence(chroma, start_s, end_s, duration_s)
        chord_confidences.append(chord_confidence)
        hook_ids = _hook_ids_in_window(hooks, start_s, end_s)
        note_density = len(section_notes) / max(end_s - start_s, 1e-8)
        rising = index > 0 and energy - previous_energy >= 0.12
        roles, avoid, mix_moves = _recommendations(
            is_vocal=is_vocal,
            energy=energy,
            note_density=note_density,
            occupancy=occupancy,
            gaps=gaps,
            spectrum=spectrum,
            hook_ids=hook_ids,
            chords=chords,
            chord_confidence=chord_confidence,
            rising=rising,
        )
        confidence = float(
            np.clip(
                0.35
                + (0.15 if boundary_basis != "固定时窗" else 0)
                + chord_confidence * 0.25
                + (0.12 if is_vocal else 0.05)
                + (0.08 if section_notes else 0),
                0.35,
                0.9,
            )
        )
        sections.append(
            {
                "id": f"arrangement-{index + 1}",
                "index": index + 1,
                "start_s": _round(start_s),
                "end_s": _round(end_s),
                "duration_s": _round(end_s - start_s, 2),
                "label": _section_label(index, len(windows), energy, previous_energy, hook_ids),
                "energy": _round(energy, 2),
                "energy_label": _energy_label(energy),
                "note_density": _round(note_density, 2),
                "vocal_or_melody_occupancy": _round(occupancy, 2),
                "chord_candidates": chords,
                "chord_confidence": chord_confidence,
                "spectral_balance": spectrum,
                "hook_ids": hook_ids,
                "available_gaps": gaps,
                "recommended_roles": roles,
                "avoid": avoid,
                "mix_moves": mix_moves,
                "confidence": _round(confidence, 2),
            }
        )
        previous_energy = energy

    average_chord_confidence = float(np.mean(chord_confidences)) if chord_confidences else 0.0
    return {
        "version": "0.5",
        "method": "beat-synchronous explainable arrangement guidance",
        "headline": f"已生成 {len(sections)} 段配乐计划与试听草稿；先保护人声与 Hook，再按能量和频段选择乐器职责。",
        "summary": {
            "section_count": len(sections),
            "boundary_basis": boundary_basis,
            "bars_per_section": bars_per_section,
            "global_key": global_key,
            "analysis_source": separation.get("analysis_source") if separation else "full_mix",
            "average_chord_confidence": _round(average_chord_confidence, 2),
            "manual_harmony_check_recommended": average_chord_confidence < 0.35,
        },
        "principles": [
            "主唱与 Hook 是注意力中心；新增声部优先承担支撑、呼应或过渡职责。",
            "建议位置按强拍或小节组织，不能只看平均 BPM。",
            "和弦、段落和配器建议均为本地估计；低置信度项目必须人工复核。",
            "频率问题优先通过编配、音区和时间留白解决，再考虑 EQ 或侧链。",
        ],
        "sections": sections,
        "mix_checklist": [
            "等响度 A/B：避免把单纯更响误认为更好。",
            "单声道检查：确认新增宽声场层没有相位抵消。",
            "主唱可懂度检查：歌词密集处关闭新增声部再比较。",
            "低频轮流检查：底鼓、贝斯和新增低音乐器不要同时长期占满。",
            "输出检查：保留余量并检测真峰值，避免导出削波。",
        ],
        "evidence_base": EVIDENCE_BASE,
        "disclaimer": "这是基于公开标注任务和本地音频特征生成的可解释制作建议，不替代编曲者听觉判断，也未使用受版权限制的歌曲训练生成模型。",
    }


def write_arrangement_csv(path: Path, guide: dict[str, Any]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "section",
                "start_s",
                "end_s",
                "label",
                "energy",
                "chords",
                "chord_confidence",
                "hook_ids",
                "recommended_roles",
                "avoid",
                "mix_moves",
            ],
        )
        writer.writeheader()
        for section in guide.get("sections", []):
            writer.writerow(
                {
                    "section": section["index"],
                    "start_s": section["start_s"],
                    "end_s": section["end_s"],
                    "label": section["label"],
                    "energy": section["energy"],
                    "chords": " | ".join(section["chord_candidates"]),
                    "chord_confidence": section["chord_confidence"],
                    "hook_ids": " | ".join(section["hook_ids"]),
                    "recommended_roles": " | ".join(item["role"] for item in section["recommended_roles"]),
                    "avoid": " | ".join(section["avoid"]),
                    "mix_moves": " | ".join(section["mix_moves"]),
                }
            )
