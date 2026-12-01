"""Run against the installed Chinese encoder, without a microphone or Webots."""
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
from lamp_semantics import interpret

cases = [
    ("帮我照一下这页，我看不清", "read"), ("给这张纸补点光吧", "read"),
    ("看不清纸上的字，能给点光吗", "read"), ("同意的话点个头", "nod"),
    ("帮我把红车推近点", "deliver"), ("刚才那个动作再做一次", "lift"),
    ("给我拿个杯子", None), ("这本书真好看", None), ("你知道摇头是什么意思吗", None),
    ("我想买一盏阅读灯", None), ("别帮我摇头", None), ("摇完头再关灯", None),
    ("我刚才跟朋友说，这页的字太小了", None),
    ("我有点。", None), ("我想看书", "read"), ("我想读一会儿书", "read"),
    ("我有点沮丧", "deliver"), ("我今天心情不太好", "deliver"),
    ("我有点累", None), ("我有点饿", None), ("我有点头疼", None), ("我不想看书", None),
    ("她说她想看书", None), ("我不沮丧", None), ("我想听音乐", None),
]
if __name__ == "__main__":
    desk = {"connected": True, "last_completed": {"motion": "lift"}}
    for phrase, expected in cases:
        start = time.perf_counter()
        cmd, message, _ = interpret(phrase, desk)
        result = cmd["motion"] if cmd else None
        print(phrase, result, round((time.perf_counter()-start)*1000), "ms")
        assert result == expected, (phrase, expected, result, message)
