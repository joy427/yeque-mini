"""Replay Mandarin audio through endpointing, both recognizers and a disposable preference DB."""
from pathlib import Path
import os
import sys
import tempfile
import threading
import time
from unittest.mock import patch
import wave

import clr
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
from lamp_commands import Utterances, listen, local_model, review_condition, transcribe, verification_model
from preference_memory import Tool, apply, facts, plan


def synthesize(text, directory):
    clr.AddReference("System.Speech, Version=4.0.0.0, Culture=neutral, PublicKeyToken=31bf3856ad364e35")
    from System.Speech.AudioFormat import AudioBitsPerSample, AudioChannel, SpeechAudioFormatInfo
    from System.Speech.Synthesis import SpeechSynthesizer
    path = str(directory / "speech.wav")
    synth = SpeechSynthesizer()
    try:
        synth.SelectVoice(next(v.VoiceInfo.Name for v in synth.GetInstalledVoices() if v.VoiceInfo.Culture.Name == "zh-CN"))
        synth.SetOutputToWaveFile(path, SpeechAudioFormatInfo(16000, AudioBitsPerSample.Sixteen, AudioChannel.Mono))
        synth.Speak(text)
    finally:
        synth.Dispose()
    with wave.open(path, "rb") as source:
        samples = np.frombuffer(source.readframes(source.getnframes()), dtype="<i2").astype(np.float32)/32768
    voiced = np.flatnonzero(np.abs(samples) > .001)
    return samples[max(0, voiced[0]-320):voiced[-1]+320]


def captured(audio):
    vad = Utterances(16000)
    stream = np.concatenate([np.zeros(16000, np.float32), audio, np.zeros(17600, np.float32)])
    for offset in range(0, len(stream), 800):
        block = stream[offset:offset+800]
        vad.feed(block, np.sqrt(np.mean(block**2)))
    clips = []
    while not vad.jobs.empty():
        clips.append(vad.jobs.get_nowait()[1])
    return clips


def check_listener(audio, db):
    received, stop = threading.Event(), threading.Event()
    state = {}

    def publish(**changes):
        state.update(changes)
        if "condition_review" in changes:
            received.set()

    buffer = Utterances(16000)
    with patch.dict(os.environ, YEQUE_PREFERENCE_DB=str(db)):
        worker = threading.Thread(target=listen, args=(buffer, lambda: not stop.is_set(), publish))
        worker.start()
        try:
            buffer.jobs.put((time.monotonic(), audio))
            assert received.wait(30), state
            assert "已记住" in state["condition_review"]["result"], state
            assert state["condition_review"]["second"] and "lamp_command" not in state
            assert state["saved_preferences"]["low_mood"]["behavior"] == "deliver"
        finally:
            stop.set()
            worker.join(5)
            assert not worker.is_alive()


def main():
    target = Tool("remember", "low_mood", "deliver")
    primary, second = local_model(), verification_model()
    assert second is not None
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        db = directory / "test.sqlite3"
        phrase = "在我感到沮丧的时候把小车推给我"
        left = synthesize("在我感到沮丧的时候", directory)
        right = synthesize("把小车推给我", directory)
        paused = np.concatenate([left, np.zeros(10400, np.float32), right * .22])
        cases = {"连读": synthesize(phrase, directory), "停顿650毫秒，后半句降低13分贝": paused}
        for label, audio in cases.items():
            clips = captured(audio)
            assert len(clips) == 1, (label, len(clips))
            first, _ = transcribe(primary, clips[0], 16000)
            other, _ = transcribe(second, clips[0], 16000)
            result = review_condition(first, other, {})
            print(label, first, "/", other, "=>", result, flush=True)
            assert result == target
            assert apply(result, first, {}, db)[1:] == (None, None)
        assert facts(db)["low_mood"]["behavior"] == "deliver"
        assert apply(plan("我有点沮丧", facts(db)), "", {}, db)[1] == {"motion": "deliver"}
        assert plan(phrase.replace("的时候", "地时候"), {}) == target
        before = facts(db)
        for first, other in [("在我感到上", phrase), ("在我改的时候，小车。", phrase),
                             (phrase, "在我高兴的时候把小车推给我"), (phrase, "在我感到沮丧的时候不要把小车推给我"),
                             (phrase, ""), (phrase, "把小车推给我")]:
            result = review_condition(first, other, {})
            assert result.op == "clarify", (first, other, result)
            assert apply(result, first, {}, db)[1:] == (None, None)
        assert facts(db) == before
        lengthy = captured(np.tile(left, 1 + 7*16000//len(left)))
        assert len(lengthy) == 1 and len(lengthy[0]) > 7*16000
        assert captured(np.ones(14*16000, np.float32) * .04) == [None]
        check_listener(captured(paused)[0], directory / "listener.sqlite3")
        print("截断、歧义、否定、延迟执行和时长边界通过。")


if __name__ == "__main__":
    main()
