"""Exercise default-device handoff and cancellation while the model is still busy."""
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
import live_emotion


def wait(check):
    deadline = time.monotonic() + 15
    while not check():
        assert time.monotonic() < deadline, "capture state did not settle"
        time.sleep(0.04)


def main():
    engine = live_emotion.LiveEmotionEngine()
    children = []
    busy, release = threading.Event(), threading.Event()
    endpoint = ["internal"]

    def slow_analysis(*args):
        busy.set()
        release.wait(20)
        raise ValueError("old session")

    with tempfile.TemporaryDirectory() as tmp:
        gate = Path(tmp) / "speaking"
        def spawn(device_index):
            child = subprocess.Popen([sys.executable, str(Path(__file__).with_name("capture_fixture.py")),
                r"D:\MelodyMap\test-audio\speech-prosody-demo.wav", str(gate)], stdout=subprocess.PIPE)
            children.append(child)
            return child

        with patch.object(engine, "_open_capture", spawn), patch.object(live_emotion, "windows_default_endpoint",
                side_effect=lambda: endpoint[0]), patch.object(live_emotion, "analyse_speech_prosody", slow_analysis):
            try:
                engine.start()
                wait(lambda: engine.snapshot()["receiving_audio"])
                endpoint[0] = "headset"
                wait(lambda: len(children) == 2 and engine.snapshot()["receiving_audio"])
                assert children[0].poll() is not None
                gate.touch()
                assert busy.wait(15)
                before = time.monotonic()
                assert engine.stop()["status"] == "stopped"
                print("Stop during blocked inference (ms):", round((time.monotonic()-before)*1000))
                assert children[-1].poll() is not None
                gate.unlink()
                engine.start(0)
                endpoint[0] = "other"
                release.set()
                time.sleep(1.5)
                assert len(children) == 3 and not engine.snapshot().get("reading_blocked")
            finally:
                release.set()
                engine.stop()
    print("Default endpoint switch, explicit input and stale model result checks passed.")


if __name__ == "__main__":
    main()
