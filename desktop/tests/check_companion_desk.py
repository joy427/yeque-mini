"""Test local speech, physical toy delivery, camera feedback and held poses in Webots."""
import numpy as np
import soundfile as sf
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

from check_voice_gestures import wait

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"app"))
from lamp_commands import recognizer
from lamp_link import lamp_link
from live_emotion import live_engine


def main():
    recognizer().Dispose()
    from System.Speech.Synthesis import SpeechSynthesizer
    from System.Speech.AudioFormat import SpeechAudioFormatInfo, AudioBitsPerSample, AudioChannel
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        synth = SpeechSynthesizer()
        synth.SelectVoice(next(v.VoiceInfo.Name for v in synth.GetInstalledVoices() if v.VoiceInfo.Culture.Name=="zh-CN"))
        fmt = SpeechAudioFormatInfo(16000, AudioBitsPerSample.Sixteen, AudioChannel.Mono)
        for key, text in {"reported":"我有点沮丧","book":"陪我看书","home":"回到待机"}.items():
            synth.SetOutputToWaveFile(str(root/(key+".wav")), fmt)
            synth.Speak(text)
            synth.SetOutputToNull()
        synth.Dispose()
        sad = Path(r"D:\MelodyMap\research\datasets\ESD\extracted\Emotion Speech Dataset\0005\Sad\0005_001063.wav")
        # Set playback gain for the quiet source before feeding the microphone pipe.
        audio, rate = sf.read(sad)
        sf.write(root/"sample.wav", .8*audio/np.max(np.abs(audio)), rate)
        def spawn(_):
            return subprocess.Popen([sys.executable,str(Path(__file__).with_name("check_voice_gestures.py")),
                                     "feed",str(root)],stdout=subprocess.PIPE)
        def await_pose(name, timeout=18):
            try:
                wait(lambda: lamp_link.snapshot().get("motion")==name and lamp_link.snapshot().get("settled"),timeout)
            except AssertionError:
                state = live_engine.snapshot()
                raise AssertionError((name,lamp_link.snapshot(),{key:state.get(key) for key in ("vad","error","reading_blocked","history")}))
            return lamp_link.snapshot()
        with patch.object(live_engine,"_open_capture",spawn):
            try:
                lamp_link.enable()
                wait(lambda: lamp_link.snapshot().get("connected"),45)
                for utterance in ("reported","sample"):
                    lamp_link.reset_desk()
                    start=await_pose("reset_toy")
                    assert start["toy"]["moved_cm"]<.5 and not start["toy"]["at_owner"],start
                    assert start["fk_error_mm"]<2 and any(o["model"]=="toy_car" for o in start["visible"]),start
                    if (root/"say").exists():
                        (root/"say").unlink()
                    live_engine.start(0)
                    wait(lambda: live_engine.snapshot().get("command_status")=="可用",15)
                    (root/"say").write_text(utterance)
                    received=await_pose("deliver",28)
                    print(utterance, received,flush=True)
                    assert received["toy"]["at_owner"] and received["toy"]["moved_cm"]>8,received
                    if utterance=="sample":
                        assert not live_engine.snapshot().get("lamp_command")
                        assert "低落" in received["message"]
                    live_engine.stop()
                    time.sleep(4.2)
                    assert await_pose("deliver")["toy"]["at_owner"]
                (root/"say").unlink()
                live_engine.start(0)
                wait(lambda:live_engine.snapshot().get("command_status")=="可用",15)
                (root/"say").write_text("book")
                read=await_pose("read")
                print("reading", read,flush=True)
                assert read["reading_light"] and read["fk_error_mm"]<2
                assert any(o["model"]=="notebook" for o in read["visible"])
                time.sleep(4.1)
                assert await_pose("read")["reading_light"]
                live_engine.stop()
                lamp_link.disable()
                time.sleep(2)
                lamp_link.enable()
                assert await_pose("read")["reading_light"]
                lamp_link.reset_desk()
                await_pose("reset_toy")
            finally:
                live_engine.stop()
                lamp_link.disable()


if __name__=="__main__":
    main()
