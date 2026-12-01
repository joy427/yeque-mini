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


# These first-person fragments have no object or emotional meaning on their own.
PREFIX = re.compile(r"我(?:现在|今天|这会儿)?(?:觉得|感觉|有点|有一点|有些|有点儿|想|想要|打算|准备)")
READING_WISH = re.compile(r"我(?:现在|今天|这会儿)?(?:想要?|准备|打算)(?:要)?(?:看|读|翻)(?:一?会儿?|一下|一阵子|一小会儿)?(?:这本|那本|本|点)?书(?:了|呢|啦|吧)?")
LOW_MOOD = re.compile(r"我(?:现在|今天|这会儿)?(?:觉得|感觉)?(?:自己)?(?:心情)?(?:真的)?(?:有一点点?|有点儿?|有些|好|挺|很|特别)?(?:沮丧|难过|失落|低落|伤心)(?:了|啊|呢)?|我(?:现在|今天)?心情(?:不太好|不好|很差)")


def personal_need(words):
    if READING_WISH.fullmatch(words):
        return "read"
    if LOW_MOOD.fullmatch(words):
        return "deliver"
    return None


# A time clause scopes the request that follows it, even without the word “以后”.
TIME_CLAUSE = re.compile(r"(?:的时候|地时候|得时候|时候|时(?=请|就|把|帮|给|别|不要|安静|陪|照|推|递|送|点|摇|打开|$))")


def conditional_parts(text):
    words = command_words(text)
    split = TIME_CLAUSE.search(words)
    if split and ("我" in words[:split.start()] or words.startswith(("当", "每", "以后", "今后"))):
        return words[:split.start()], words[split.end():]
    if re.match(r"^(?:在我(?:感到|感觉|觉得|心情|有点)|当我|每当我)", words):
        return words, ""
    return None
