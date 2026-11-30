"""Local integration check: fixture microphone -> live model -> real Webots sensors."""
from pathlib import Path
import json
import socket
import subprocess
import tempfile
import sys
import threading
import time
from unittest.mock import patch
from urllib.request import Request, urlopen

import uvicorn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
import live_emotion
from server import app, lamp_link

fixture = sys.argv[1] if len(sys.argv) > 1 else r"D:\MelodyMap\test-audio\speech-prosody-demo.wav"
def wait_for(read, ok, seconds):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        state = read()
        if ok(state):
            return state
        time.sleep(.035)
    raise AssertionError(state)


def main():
    with socket.socket() as bound:
        bound.bind(("127.0.0.1", 0))
        port = bound.getsockname()[1]
        server = uvicorn.Server(uvicorn.Config(app, log_level="error"))
        thread = threading.Thread(target=server.run, kwargs={"sockets": [bound]}, daemon=True)
        thread.start()
        wait_for(lambda: server.started, bool, 10)

        def api(path, method="GET"):
            req = Request(f"http://127.0.0.1:{port}/api/live/{path}", method=method)
            with urlopen(req, timeout=10) as reply:
                return json.load(reply)

        state = lambda: api("state")
        try:
            api("lamp?enabled=true", "POST")
            wait_for(state, lambda s: s["lamp"].get("connected"), 50)
            api("lamp/reset-desk", "POST")
            wait_for(state, lambda s: s["lamp"].get("motion") == "reset_toy" and s["lamp"].get("settled"), 15)
            with tempfile.TemporaryDirectory() as temp, patch.object(live_emotion.live_engine, "_open_capture") as opener:
                gate = Path(temp) / "speaking"
                opener.side_effect = lambda index: subprocess.Popen([sys.executable,
                    str(Path(__file__).with_name("capture_fixture.py")), fixture, str(gate)], stdout=subprocess.PIPE)
                assert api("start?device_index=0", "POST")["active"]
                quiet = wait_for(state, lambda s: s["captured_seconds"] >= 0.35 and s["lamp"].get("error_deg", 99) <= 2, 12)
                assert not quiet["history"] and quiet["lamp"]["motion"] == "reset_toy"
                rest = quiet["lamp"]["angles"]
                assert rest[1] > 70, rest
                gate.touch()
                heard = wait_for(state, lambda s: s["lamp"].get("motion") == "notice" and
                    max(abs(a-b) for a,b in zip(s["lamp"]["angles"], rest)) > 1, 12)
                onset = float(gate.with_suffix(".onset").read_text(encoding="ascii"))
                print("First measured movement (s):", round(time.monotonic()-onset, 3), heard["lamp"], flush=True)
                moved = wait_for(state, lambda s: s["history"] and s["lamp"].get("connected")
                    and s["lamp"]["motion"] not in ("rest", "notice") and s["lamp"]["error_deg"] <= 2
                    and max(map(abs, s["lamp"]["angles"])) > 5, 100)
                print(json.dumps({"emotion_settled_s": round(time.monotonic()-onset, 3), "heard": moved["vad"]["hypotheses"][0], "lamp": moved["lamp"]}, ensure_ascii=False))
                gate.unlink()
                quiet = wait_for(state, lambda s: not s["speaking"] and s["lamp"].get("settled"), 20)
                assert quiet["active"] and quiet["lamp"]["motion"] not in ("rest", "reset_toy", "notice")
                assert not api("stop", "POST")["active"]
                time.sleep(4.2)
                held = state()["lamp"]
                assert held["motion"] == quiet["lamp"]["motion"] and held["settled"], held
                print("Held after stop:", held)
            assert not api("lamp?enabled=false", "POST")["enabled"]
        finally:
            lamp_link.disable()
            live_emotion.live_engine.stop()
            server.should_exit = True
            thread.join(4)


if __name__ == "__main__":
    main()
