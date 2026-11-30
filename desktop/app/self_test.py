from __future__ import annotations

import json
from pathlib import Path

from analyzer import ROOT, analyse_audio
from demo_audio import make_demo
from demo_speech import make_speech_demo


def main() -> None:
    audio = make_demo(ROOT / "test-audio" / "repeating-melody-demo.wav")
    output = ROOT / "results" / "self-test"
    payload = analyse_audio(audio, output_dir=output, run_id="self-test")
    assert payload["summary"]["note_count"] > 0, "No notes were transcribed"
    for name in (
        "analysis.json",
        "notes.json",
        "notes.csv",
        "transcription.mid",
        "overview.png",
        "detected-melody.wav",
        "hook-reel.wav",
        "arrangement-guide.json",
        "arrangement-guide.csv",
        "arrangement-pad.wav",
        "arrangement-bass.wav",
        "arrangement-drums.wav",
        "arrangement-fill.wav",
        "arrangement-draft.wav",
        "arrangement-with-original.wav",
        "lead-score.json",
        "listening-summary.json",
    ):
        assert (output / name).is_file(), f"Missing {name}"
    assert payload["explanation"]["headline"], "Missing plain-language explanation"
    assert payload["motif_previews"], "Missing motif listening previews"
    assert payload["hook_previews"], "Missing Hook listening previews"
    assert payload["summary"]["top_hook_score"] is not None, "Missing Hook score"
    assert payload["analysis"]["arrangement_guide"]["sections"], "Missing arrangement sections"
    assert payload["summary"]["arrangement_section_count"] > 0, "Missing arrangement section count"
    assert payload["arrangement_previews"], "Missing arrangement audio previews"
    assert payload["analysis"]["lead_score"]["tracks"], "Missing lead score tracks"
    assert payload["summary"]["lead_voice_count"] > 0, "Missing lead voice count"
    first_preview = payload["arrangement_previews"][0]
    for filename in first_preview["files"].values():
        assert (output / filename).is_file(), f"Missing arrangement preview {filename}"

    speech_audio = make_speech_demo(ROOT / "test-audio" / "speech-prosody-demo.wav")
    speech_output = ROOT / "results" / "self-test-speech"
    speech_payload = analyse_audio(
        speech_audio,
        output_dir=speech_output,
        run_id="self-test-speech",
        analysis_mode="speech",
    )
    speech = speech_payload["analysis"]["speech_prosody"]
    assert speech_payload["summary"]["kind"] == "speech", "Wrong speech result kind"
    assert speech["contour"], "Missing speech contour"
    assert speech["phrases"], "Missing speech phrases"
    assert speech["emphasis_events"], "Missing speech emphasis events"
    assert speech_payload["summary"]["activation_score"] >= 0, "Missing activation score"
    assert 0 <= speech["emotion_vad"]["overall"]["valence"] <= 1, "Missing VAD valence"
    assert speech["emotion_vad"]["timeline"], "Missing VAD timeline"
    assert speech["emotion_vad"]["category_hypotheses"], "Missing category hypotheses"
    for name in (
        "analysis.json",
        "notes.json",
        "normalized.wav",
        "speech-prosody.json",
        "speech-contour.csv",
        "emotion-vad.json",
        "emotion-vad-timeline.csv",
    ):
        assert (speech_output / name).is_file(), f"Missing speech artifact {name}"
    report = {
        "status": "passed",
        "audio": str(audio),
        "output": str(output),
        "summary": payload["summary"],
        "speech_audio": str(speech_audio),
        "speech_output": str(speech_output),
        "speech_summary": speech_payload["summary"],
        "warnings": payload["warnings"],
    }
    (output / "self-test-report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

