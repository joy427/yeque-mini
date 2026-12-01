"""Synthesized Mandarin -> capture pipe -> offline recognition -> Webots joint sensors."""
from pathlib import Path
import json
import os
import subprocess
import sys
import tempfile
import time
from unittest.mock import patch

import numpy as np
import soundfile as sf


def feed(root):
    rate, size = 16000, 800
    print(json.dumps(dict(sample_rate=rate, block=size, device=dict(index=0,name="口令测试"))), flush=True)
    last = ""
    audio = np.zeros(0, dtype=np.float32)
    while True:
        trigger = root/"say"
        phrase = trigger.read_text() if trigger.exists() else ""
        if phrase and phrase != last:
            audio, sr = sf.read(root/(phrase.split("-")[0]+".wav"), dtype="float32")
            assert sr == rate
            last = phrase
        frame = np.zeros(size,dtype=np.float32)
        frame[:min(size,len(audio))] = audio[:size]
        audio = audio[size:]
        sys.stdout.buffer.write(frame.tobytes())
        sys.stdout.buffer.flush()
        if last and len(audio)==0 and not (root/(last+".end")).exists():
            (root/(last+".end")).touch()
        time.sleep(.05)


def wait(check, timeout):
    until = time.monotonic()+timeout
    while time.monotonic()<until:
        result = check()
        if result:
            return result
        time.sleep(.025)
    raise AssertionError("Timed out waiting for " + str(check))


def contextual_check(root, needs=False):
    from live_emotion import live_engine
    from lamp_link import lamp_link
    steps = [("again", None), ("page", "read"), ("twice", "shake"), ("again", "shake"),
             ("nod", "nod"), ("again", "nod"), ("rest", "rest")]
    if needs:
        steps = [("prefix", None), ("tail", "deliver"), ("wish", "read")]
    for index, (sample, motion) in enumerate(steps):
        start = time.time()
        (root/"say").write_text(f"{sample}-{index}")
        if motion is None:
            expected = "请继续说" if needs else "你想让我再做哪个动作"
            wait(lambda: expected in live_engine.snapshot().get("command_feedback", ""), 14)
            assert not live_engine.snapshot().get("lamp_command")
            print("No motion:", live_engine.snapshot()["command_feedback"], flush=True)
            continue
        def accepted():
            cmd = live_engine.snapshot().get("lamp_command")
            return cmd if cmd and cmd["time"] >= start else None
        try:
            cmd = wait(accepted, 14)
        except AssertionError:
            raise AssertionError(live_engine.snapshot().get("command_feedback"))
        assert cmd["motion"] == motion, cmd
        yaw = []
        def completed():
            state = lamp_link.snapshot()
            if state.get("command_token") != cmd["time"]:
                return False
            if motion == "shake":
                assert state["reading_light"] and cmd.get("count") == 2 and cmd.get("gentle")
                yaw.append(state["angles"][0])
            return state.get("last_completed") and state["settled"]
        wait(completed, 18)
        if motion == "deliver":
            assert lamp_link.snapshot()["toy"]["at_owner"]
        if motion == "read":
            assert lamp_link.snapshot()["reading_light"]
        if yaw:
            right = np.array(yaw) > 11
            assert np.sum(right & ~np.r_[False, right[:-1]]) == 2, yaw
        print(cmd["text"], motion, "settled", flush=True)


def check_memory(root, first_process):
    from lamp_link import lamp_link
    from live_emotion import live_engine
    from preference_memory import facts

    def say(key, condition):
        (root / "say").write_text(key)
        try:
            wait(condition, 35)
        except AssertionError:
            raise AssertionError((key, live_engine.snapshot().get("command_feedback"),
                                  facts(), lamp_link.snapshot().get("message")))
        print(key, live_engine.snapshot().get("command_feedback"), flush=True)

    def low_mood():
        return facts().get("low_mood", {}).get("behavior")

    if first_process:
        say("save", lambda: low_mood() == "quiet")
        return
    assert low_mood() == "quiet"
    lamp_link.reset_desk()
    wait(lambda: lamp_link.snapshot().get("motion") == "reset_toy" and lamp_link.snapshot()["settled"], 18)
    say("read", lambda: lamp_link.snapshot().get("reading_light") and lamp_link.snapshot()["settled"])
    say("mood", lambda: live_engine.snapshot().get("quiet_session"))
    state = lamp_link.snapshot()
    assert state["reading_light"] and not state["toy"]["at_owner"] and state["toy"]["moved_cm"] < .5
    say("exception", lambda: lamp_link.snapshot().get("motion") == "deliver"
        and lamp_link.snapshot()["toy"]["at_owner"])
    assert low_mood() == "quiet"
    say("change", lambda: low_mood() == "deliver")
    lamp_link.reset_desk()
    wait(lambda: lamp_link.snapshot().get("motion") == "reset_toy" and lamp_link.snapshot()["settled"], 18)
    say("mood-again", lambda: lamp_link.snapshot().get("motion") == "deliver"
        and lamp_link.snapshot()["toy"]["at_owner"])
    say("forget", lambda: low_mood() is None)


def main():
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"app"))
    from live_emotion import live_engine
    from lamp_link import lamp_link
    from lamp_commands import recognizer
    if "--memory" in sys.argv:
        with tempfile.TemporaryDirectory() as folder:
            env = dict(os.environ, YEQUE_PREFERENCE_DB=str(Path(folder)/"test.sqlite3"))
            for phase in ("--write-memory", "--use-memory"):
                subprocess.run([sys.executable, __file__, phase], env=env, check=True)
        return
    if os.environ.get("YEQUE_TEST_PORT"):
        import lamp_link as link_module
        link_module.ADDRESS = ("127.0.0.1", int(os.environ["YEQUE_TEST_PORT"]))
        link_module.WORLD = Path(os.environ["YEQUE_TEST_WORLD"])
    recognizer().Dispose()
    from System.Speech.Synthesis import SpeechSynthesizer
    from System.Speech.AudioFormat import SpeechAudioFormatInfo, AudioBitsPerSample, AudioChannel
    phrases = {"nod":"点点头", "shake":"摇摇头", "read":"陪我看书", "lift":"抬起头",
               "rest":"回到待机", "other":"我今天准备去公园散步", "negative":"不要摇头"}
    context_test = "--context" in sys.argv
    needs_test = "--needs" in sys.argv
    memory_test = "--write-memory" in sys.argv or "--use-memory" in sys.argv
    if memory_test:
        assert os.environ.get("YEQUE_PREFERENCE_DB"), "Use --memory to isolate test data"
        phrases = {"save":"以后我心情不好时，安静陪我就行", "mood":"今天过得真不顺",
                   "exception":"不过今天，把小车给我吧", "change":"我改主意了，以后难过时还是把小车给我",
                   "forget":"忘掉我低落时的那条偏好", "read":"陪我看书"}
    if context_test:
        phrases = {"again":"再来一下", "page":"帮我照一下这页", "twice":"轻轻摇两下，继续照着书",
                   "nod":"点点头", "rest":"回到待机"}
    if needs_test:
        phrases = {"prefix":"我有点", "tail":"沮丧", "wish":"我想看书"}
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        synthesizer = SpeechSynthesizer()
        synthesizer.SelectVoice(next(v.VoiceInfo.Name for v in synthesizer.GetInstalledVoices() if v.VoiceInfo.Culture.Name=="zh-CN"))
        fmt = SpeechAudioFormatInfo(16000,AudioBitsPerSample.Sixteen,AudioChannel.Mono)
        for action,word in phrases.items():
            synthesizer.Rate = 2 if action in ("shake", "read", "negative") else 0
            synthesizer.SetOutputToWaveFile(str(root/(action+".wav")),fmt)
            synthesizer.Speak(word)
            synthesizer.SetOutputToNull()
            if action in ("shake", "read", "negative"):
                audio, rate = sf.read(root/(action+".wav"))
                sf.write(root/(action+".wav"), audio*.075, rate)
        synthesizer.Dispose()
        def spawn(_):
            return subprocess.Popen([sys.executable,__file__,"feed",folder],stdout=subprocess.PIPE)
        try:
            lamp_link.enable()
            wait(lambda: lamp_link.snapshot().get("connected"),50)
            with patch.object(live_engine,"_open_capture", spawn):
                live_engine.start(0)
                wait(lambda: live_engine.snapshot().get("command_status")=="可用",15)
                if memory_test:
                    check_memory(root, "--write-memory" in sys.argv)
                    return
                if context_test or needs_test:
                    contextual_check(root, needs_test)
                    return
                for index,action in enumerate(["other","negative","nod","shake","read","lift","rest","nod","nod"]):
                    start=time.time()
                    (root/"say").write_text(f"{action}-{index}")
                    if action in ("other","negative"):
                        wait(lambda: (root/(f"{action}-{index}.end")).exists(), 12)
                        time.sleep(.8)
                        assert not live_engine.snapshot().get("lamp_command")
                        continue
                    def accepted():
                        cmd=live_engine.snapshot().get("lamp_command")
                        return cmd and cmd["time"]>=start and cmd["motion"]==action
                    try:
                        wait(accepted,8)
                    except AssertionError:
                        snapshot=live_engine.snapshot()
                        raise AssertionError((action,snapshot.get("lamp_command"),snapshot.get("command_status")))
                    trail=[]
                    end=time.monotonic()+2.75
                    while time.monotonic()<end:
                        snapshot=lamp_link.snapshot()
                        if snapshot.get("motion")==action:
                            trail.append(snapshot["angles"])
                        time.sleep(.025)
                    assert trail, action
                    values=np.array(trail)
                    span=np.ptp(values,axis=0)
                    print(action, "range deg", span.round(1).tolist(), "final", values[-1].tolist(),flush=True)
                    if action=="nod":
                        assert span[4]>27
                        low=values[:,4]<-54
                        assert np.sum(low & ~np.r_[False,low[:-1]])>=2
                    elif action=="shake":
                        assert span[0]>43
                    elif action=="read":
                        assert snapshot["reading_light"] and snapshot["settled"], snapshot
                        assert any(o["model"]=="notebook" for o in snapshot["visible"])
                    elif action=="lift":
                        assert values[-1,2]>-32
                    elif action=="rest":
                        assert abs(values[-1,1]-78)<2
                (root/"say").write_text("read-interrupt")
                wait(lambda: lamp_link.snapshot().get("motion") == "read"
                     and lamp_link.snapshot().get("settled"), 12)
                (root/"say").write_text("shake-interrupt")
                wait(lambda: lamp_link.snapshot().get("motion") == "shake", 10)
                assert lamp_link.snapshot()["reading_light"]
                (root/"say").write_text("rest-interrupt")
                def interrupted():
                    status = lamp_link.snapshot()
                    if status.get("motion") == "rest":
                        assert not status["reading_light"]
                        return True
                    assert status.get("motion") == "shake" and status["reading_light"], status
                wait(interrupted, 10)
                wait(lambda: lamp_link.snapshot().get("settled"), 8)
                print("Spoken rest interrupted the lit reading gesture.", flush=True)
        finally:
            live_engine.stop()
            lamp_link.disable()


if __name__=="__main__":
    if len(sys.argv)>1 and sys.argv[1]=="feed":
        feed(Path(sys.argv[2]))
    else:
        main()
