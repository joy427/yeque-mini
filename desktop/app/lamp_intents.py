"""Map a final Mandarin transcript to a desk-lamp command."""
import re

COMMANDS = {"点点头": "nod", "摇摇头": "shake", "抬起头": "lift", "回到待机": "rest",
            "我有点沮丧": "deliver", "我有点难过": "deliver", "把小车推给我": "deliver",
            "陪我看书": "read", "陪我看书吧": "read", "陪我读书": "read", "打开阅读灯": "read",
            "摇头": "shake", "摇一下头": "shake", "摇一摇头": "shake", "摇摇头吧": "shake"}
NEGATIONS = ("不要摇头", "别摇头", "不要摇摇头", "不用摇头", "不要陪我看书", "不用陪我看书",
             "别陪我看书", "别推小车", "不要把小车推给我")


def command_words(text):
    words = re.sub(r"[\s，。！？、,.!?]+", "", text)
    # SenseVoice can spell the spoken name 小叶雀. Only accept it as a prefix.
    for name in ("小页雀", "小叶雀"):
        if words.startswith(name):
            return words[len(name):]
    return words
