"""Windows integration check using local Mandarin synthesis and SenseVoice."""
from pathlib import Path
import sys
import tempfile
import time
import wave

import clr
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
from lamp_commands import local_model, transcribe


def main():
    clr.AddReference("System.Speech, Version=4.0.0.0, Culture=neutral, PublicKeyToken=31bf3856ad364e35")
    from System.Speech.AudioFormat import AudioBitsPerSample, AudioChannel, SpeechAudioFormatInfo
    from System.Speech.Synthesis import SpeechSynthesizer

    synth = SpeechSynthesizer()
    try:
        voice = next(v.VoiceInfo.Name for v in synth.GetInstalledVoices()
                     if v.VoiceInfo.Culture.Name == "zh-CN")
        synth.SelectVoice(voice)
        fmt = SpeechAudioFormatInfo(16000, AudioBitsPerSample.Sixteen, AudioChannel.Mono)
        model = local_model()
        with tempfile.TemporaryDirectory() as tmp:
            for phrase, expected in (("陪我看书", "read"), ("小页雀，陪我看书", "read"),
                                     ("小页雀，不要陪我看书", None), ("摇摇头", "shake"),
                                     ("回到待机", "rest")):
                path = str(Path(tmp) / "phrase.wav")
                synth.SetOutputToWaveFile(path, fmt)
                synth.Speak(phrase)
                synth.SetOutputToNull()
                with wave.open(path, "rb") as wav:
                    audio = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2")
                start = time.perf_counter()
                text, motion = transcribe(model, audio.astype(np.float32) / 32768, 16000)
                print(f"{phrase} -> {text!r} -> {motion} ({time.perf_counter()-start:.2f}s)")
                assert motion == expected, (phrase, text, motion, expected)
    finally:
        synth.Dispose()


if __name__ == "__main__":
    main()
