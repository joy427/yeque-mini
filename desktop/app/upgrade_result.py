from __future__ import annotations

import argparse
import json
from pathlib import Path

import librosa

from analyzer import _compact_chroma, _energy_curve, _score_hooks, create_listening_artifacts
from arrangement import generate_arrangement_guide, write_arrangement_csv
from arrangement_audio import generate_arrangement_audio
from lead_score import extract_lead_score


def main() -> None:
    parser = argparse.ArgumentParser(description="Add listening feedback to an existing MelodyMap result")
    parser.add_argument("result_dir", type=Path)
    parser.add_argument("--source-name", help="Restore the user-facing original audio name")
    args = parser.parse_args()
    result_dir = args.result_dir.resolve()

    analysis = json.loads((result_dir / "analysis.json").read_text(encoding="utf-8"))
    notes = json.loads((result_dir / "notes.json").read_text(encoding="utf-8"))
    manifest_path = result_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if args.source_name:
        manifest["source_name"] = Path(args.source_name).name
    original_audio, sample_rate = librosa.load(result_dir / "normalized.wav", sr=22050, mono=True)
    separation = manifest.get("separation")
    focus_path = result_dir / "vocals.wav"
    if separation and separation.get("used_vocals_for_analysis") and focus_path.is_file():
        audio, sample_rate = librosa.load(focus_path, sr=22050, mono=True)
    else:
        audio = original_audio

    duration_s = float(analysis["track"]["duration_s"])
    lead_score = extract_lead_score(notes, duration_s)
    bpm = analysis["analysis"].get("bpm")
    key = analysis["analysis"].get("key")
    motifs = analysis.get("motifs", [])
    hooks = _score_hooks(
        motifs=motifs,
        notes=notes,
        audio=audio,
        sample_rate=sample_rate,
        duration_s=duration_s,
        separation=separation,
    )
    explanation, motif_previews, hook_previews = create_listening_artifacts(
        destination=result_dir,
        audio=audio,
        original_audio=original_audio,
        sample_rate=sample_rate,
        notes=notes,
        motifs=motifs,
        hooks=hooks,
        duration_s=duration_s,
        bpm=bpm,
        key=key,
        separation=separation,
    )
    beat_objects = analysis.get("beats", [])
    beats = [float(item["time_s"]) for item in beat_objects]
    downbeats = [float(item["time_s"]) for item in beat_objects if item.get("is_downbeat")]
    chroma = _compact_chroma(original_audio, sample_rate)
    energy_curve = analysis.get("energy_curve") or _energy_curve(audio, sample_rate)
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
        global_key=key,
    )
    arrangement_audio = generate_arrangement_audio(
        destination=result_dir,
        original_audio=original_audio,
        sample_rate=sample_rate,
        guide=arrangement_guide,
        beats=beats,
        bpm=bpm,
        global_key=key,
    )
    analysis["schema_version"] = "0.6"
    analysis["hooks"] = hooks
    analysis["arrangement_guide"] = arrangement_guide
    analysis["arrangement_audio"] = arrangement_audio
    analysis["lead_score"] = lead_score
    analysis.setdefault("analysis", {}).setdefault("model_versions", {})["hook"] = "MelodyMap explainable-hook-ranker-0.3"
    analysis["analysis"]["model_versions"]["arrangement"] = "MelodyMap explainable-arrangement-guide-0.5"
    analysis["analysis"]["model_versions"]["arrangement_audio"] = "MelodyMap local-arrangement-synth-0.5"
    analysis["analysis"]["model_versions"]["lead_score"] = "MelodyMap polyphonic-lead-tracker-0.6"
    (result_dir / "analysis.json").write_text(
        json.dumps(analysis, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    manifest["explanation"] = explanation
    manifest["motif_previews"] = motif_previews
    manifest["hook_previews"] = hook_previews
    manifest["arrangement_previews"] = arrangement_audio["previews"]
    manifest.setdefault("summary", {})["hook_count"] = len(hooks)
    manifest["summary"]["top_hook_score"] = hooks[0]["score"] if hooks else None
    manifest["summary"]["arrangement_section_count"] = len(arrangement_guide["sections"])
    manifest["summary"]["arrangement_audio_section_count"] = arrangement_audio["section_count"]
    manifest["summary"]["lead_voice_count"] = lead_score["voice_count"]
    manifest.setdefault("artifacts", {}).update(
        {
            "melody_audio": "detected-melody.wav",
            "summary": "listening-summary.json",
            "arrangement_guide": "arrangement-guide.json",
            "arrangement_csv": "arrangement-guide.csv",
            "lead_score": "lead-score.json",
            **arrangement_audio["artifacts"],
        }
    )
    if hook_previews:
        manifest["artifacts"]["hook_reel"] = "hook-reel.wav"
    (result_dir / "arrangement-guide.json").write_text(
        json.dumps(arrangement_guide, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_arrangement_csv(result_dir / "arrangement-guide.csv", arrangement_guide)
    (result_dir / "lead-score.json").write_text(
        json.dumps(lead_score, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"status": "upgraded", "result": str(result_dir), **manifest["summary"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

