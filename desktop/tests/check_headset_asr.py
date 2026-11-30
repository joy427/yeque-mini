"""Mandarin headset regressions using prerecorded speech and quiet offline command fixtures."""
from pathlib import Path
import tempfile
import sys

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"app"))
from lamp_commands import Utterances, local_model, recognizer, transcribe


def listen_to(audio, rate, model):
    splitter = Utterances(rate)
    block = rate//20
    padded = np.pad(audio, (rate//2, rate))
    for start in range(0, len(padded)-block+1, block):
        frame = padded[start:start+block]
        splitter.feed(frame, np.sqrt(np.mean(frame**2)))
    results = []
    while not splitter.jobs.empty():
        _, clip = splitter.jobs.get_nowait()
        results.append(transcribe(model, clip, rate))
    return "".join(text for text,_ in results), [motion for _,motion in results if motion]


def main():
    model = local_model()
    root = Path(r"D:\MelodyMap\research\datasets\ESD\extracted\Emotion Speech Dataset")
    for speaker in ("0001", "0002", "0003"):
        path = root/speaker/"Neutral"/f"{speaker}_000007.wav"
        audio, rate = sf.read(path, dtype="float32")
        text, actions = listen_to(audio, rate, model)
        print(speaker, text, actions, flush=True)
        assert text.strip("。，！？、.?! ") == "我每个月打一次电话" and not actions
    recognizer().Dispose()
    from System.Speech.Synthesis import SpeechSynthesizer
    from System.Speech.AudioFormat import SpeechAudioFormatInfo, AudioBitsPerSample, AudioChannel
    synth = SpeechSynthesizer()
    try:
        synth.SelectVoice(next(v.VoiceInfo.Name for v in synth.GetInstalledVoices() if v.VoiceInfo.Culture.Name=="zh-CN"))
        fmt = SpeechAudioFormatInfo(16000,AudioBitsPerSample.Sixteen,AudioChannel.Mono)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"short.wav"
            for phrase, expected in (("陪我看书","read"),("摇摇头","shake"),("把小车推给我","deliver"),
                                     ("点点头","nod"),("抬起头","lift"),("回到待机","rest"),
                                     ("我有点沮丧","deliver"),("不要摇头",None),("我今天准备去公园散步",None)):
                synth.SetOutputToWaveFile(str(path),fmt)
                synth.Speak(phrase)
                synth.SetOutputToNull()
                audio, rate = sf.read(path, dtype="float32")
                text, actions = listen_to(audio*.08, rate, model)
                print(phrase, text, actions, flush=True)
                assert text and actions == ([expected] if expected else [])
    finally:
        synth.Dispose()


if __name__=="__main__":
    main()
