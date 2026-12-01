"""Real-time Mandarin audio through the desktop listener, with isolated storage."""
from pathlib import Path
import os
import sys
import tempfile
import threading
import time
from unittest.mock import patch

import numpy as np
from check_conditional_speech import synthesize
from lamp_commands import Utterances, listen, local_model, verification_model
from preference_memory import facts


def main():
    local_model()
    assert verification_model() is not None
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        samples = {k: synthesize(v, folder) for k, v in {
            "condition": "在我感到沮丧的时候", "action": "把小车推给我",
            "damaged": "在我感到上的时候，把小车推给我", "answer": "我沮丧的时候",
            "now": "我有点沮丧", "cancel": "取消"}.items()}
        for scenario in ("接着说", "只补条件", "取消"):
            db = folder / (scenario + ".sqlite3")
            buf = Utterances(16000)
            stop = threading.Event()
            events, questions = [], []
            def publish(**changes):
                events.append(changes)
                if "command_feedback" in changes:
                    print(scenario, changes["command_feedback"], flush=True)

            def wait_for(test, seconds=28):
                deadline = time.monotonic()+seconds
                while time.monotonic() < deadline:
                    if test():
                        return
                    time.sleep(.05)
                raise AssertionError((scenario, events[-5:], questions))

            def feed(*parts):
                audio = np.concatenate([np.zeros(4000, np.float32), *parts, np.zeros(16800, np.float32)])
                start = time.monotonic()
                for offset in range(0, len(audio), 800):
                    frame = audio[offset:offset+800]
                    buf.feed(frame, np.sqrt(np.mean(frame**2)))
                    time.sleep(max(0, start+(offset+len(frame))/16000-time.monotonic()))

            with patch.dict(os.environ, YEQUE_PREFERENCE_DB=str(db)), patch("lamp_commands.speak_question",
                    side_effect=lambda text, current: questions.append(text) if current() else None):
                thread = threading.Thread(target=listen, args=(buf, lambda: not stop.is_set(), publish))
                thread.start()
                try:
                    wait_for(lambda: any("command_status" in e for e in events))
                    if scenario == "接着说":
                        feed(samples["condition"], np.zeros(23200, np.float32), samples["action"])
                    else:
                        feed(samples["damaged"])
                        wait_for(lambda: questions)
                        assert "什么时候" in questions[-1] and not facts(db)
                        feed(samples["answer" if scenario == "只补条件" else "cancel"])
                    if scenario == "取消":
                        wait_for(lambda: any("已取消" in e.get("command_feedback","") for e in events))
                        assert not facts(db) and not any("lamp_command" in e for e in events)
                        continue
                    wait_for(lambda: facts(db).get("low_mood", {}).get("behavior") == "deliver")
                    assert not any("lamp_command" in e for e in events)
                    review = next(e["condition_review"] for e in events if "已记住" in e.get("command_feedback",""))
                    if scenario == "接着说":
                        assert not questions and "前半句" in str(events) and "小车" in review["second"]
                    else:
                        assert "小车" in review["earlier"] and "沮丧" in review["primary"]
                        feed(samples["now"])
                        wait_for(lambda: any(e.get("lamp_command",{}).get("motion") == "deliver" for e in events))
                finally:
                    stop.set()
                    thread.join(5)
                    assert not thread.is_alive()
        print("三种实时语音场景通过。")


if __name__ == "__main__":
    main()
