"""Local preference interpretation and transactional storage for Yeque."""
from contextlib import closing
from dataclasses import dataclass
from functools import lru_cache
import json
import os
from pathlib import Path
import re
import sqlite3
import threading
import uuid

from lamp_intents import personal_need, command_words, conditional_parts
from lamp_semantics import embedder, REPORT


def database():
    return Path(os.environ.get("YEQUE_PREFERENCE_DB") or
                Path(os.environ.get("MELODYMAP_ROOT", r"D:\MelodyMap")) / "preferences.sqlite3")


def connect(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path, timeout=4)
    con.execute("CREATE TABLE IF NOT EXISTS preferences "
                "(topic TEXT PRIMARY KEY, statement TEXT NOT NULL, behavior TEXT NOT NULL)")
    return con


def facts(path=None):
    path = path or database()
    if not path.exists():
        return {}
    with closing(connect(path)) as con:
        return {k: {"statement": s, "behavior": b} for k, s, b in con.execute(
            "SELECT topic, statement, behavior FROM preferences ORDER BY topic")}


def model_path():
    return Path(os.environ.get("YEQUE_MEMORY_MODEL") or
                Path(os.environ.get("MELODYMAP_ROOT", r"D:\MelodyMap")) / "models/yeque/qwen2.5-1.5b-instruct-q4_k_m.gguf")


MODEL_LOCK = threading.Lock()


@lru_cache(maxsize=1)
def local_llm():
    from llama_cpp import Llama
    return Llama(model_path=str(model_path()), n_ctx=2048, n_threads=4, n_threads_batch=6,
                 n_batch=256, n_gpu_layers=0, verbose=False)


def choose(question, data, options):
    from llama_cpp import LlamaGrammar
    schema = "root ::= " + " | ".join(json.dumps(k, ensure_ascii=False) for k in options)
    payload = json.dumps(data, ensure_ascii=False).replace("<", "＜").replace(">", "＞")
    prompt = ("<|im_start|>system\n" + question + "。选项：" + "、".join(options) +
              "。只给出选项。<|im_end|>\n<|im_start|>user\n" + payload + "<|im_end|>\n<|im_start|>assistant\n")
    with MODEL_LOCK:
        result = local_llm()(prompt, max_tokens=20, temperature=0,
                             grammar=LlamaGrammar.from_string(schema, verbose=False))
    return result["choices"][0]["text"].strip()


TOPICS = {
    "low_mood": ("情绪低落", ("我今天心情不好", "遇到挫折，心里很难受", "难过伤心沮丧的时候", "今天真不顺利", "低落时的偏好", "我难过时")),
    "reading": ("阅读", ("在我看书的时候", "阅读书籍", "我坐下来读几页书")),
    "other": ("其他", ("我的颜色喜好", "我爱好音乐", "工作累了", "我喜欢的东西")),
}
ACTIONS = {
    "quiet": ("安静", ("安静陪着我", "别动玩具让我静一静", "别打扰我，不要有声音")),
    "deliver": ("递小车", ("把小车送给我", "把玩具车推到我手边", "我喜欢拿到那辆小车")),
    "nod": ("点头", ("点点头", "对我点头鼓励一下")),
    "shake": ("摇头", ("摇一摇脑袋", "摇头回应我")),
    "read": ("照书", ("照亮我的书页", "打开阅读灯照着书本")),
    "note": ("没有动作", ("我喜欢蓝色", "我喜欢古典音乐", "我偏爱的颜色是绿色")),
}


@lru_cache(maxsize=4)
def bank(groups):
    strings = [s for k, samples in groups for s in samples]
    return embedder()(strings), [k for k, samples in groups for _ in samples]


def rank(text, groups):
    vectors, labels = bank(tuple(groups.items()))
    scores = vectors @ embedder()([text])[0]
    return sorted(((float(max(s for s, key in zip(scores, labels) if key == k)), k)
                   for k in groups), reverse=True)


def facet(question, text, table, fallback):
    """Require semantic evidence before accepting an actionable model classification."""
    groups = {k: samples for k, (_, samples) in table.items()}
    ranked = rank(text, groups)
    score, first = ranked[0]
    choice = choose(question, text, [name for name, _ in table.values()])
    if score >= .65 and (table[first][0] == choice or score-ranked[1][0] >= .06):
        return first
    return fallback


LONG_TERM = re.compile(r"以后|今后|从今|下次|往后|每当|每次|总是|平时|平常|一向|习惯|通常|一直|记[住下得]|偏[爱好]|喜欢|改主意|更改")
ONCE = re.compile(r"这次|这回|这一次|今天|眼下|此刻|现在|今晚")
FUTURE = re.compile(r"以后|今后|从今|往后|下次|每当|每次|一向|平时|一直|从现在起")
FORGET = re.compile(r"忘[掉记了]|删[掉除]|清除|取消.{0,6}偏好|不用再?记|不[用要]记住")
QUERY = re.compile(r"(?:记得|记住|记下|保存|记了|偏好|习惯).{0,12}(?:什么|哪些|哪条|哪几|还在吗)|(?:哪些|什么).{0,6}(?:偏好|习惯)|还记得.{0,12}吗")
MOMENT = {
    "low": ("今天过得真不顺", "我感觉很失落", "我受挫了心里堵得慌", "我情绪不好"),
    "quiet": ACTIONS["quiet"][1],
    "deliver": ACTIONS["deliver"][1],
    "none": ("我去散步", "我有点累", "我有点饿", "我想要拿个杯子", "看看这本书", "天气怎么样", "我很高兴"),
}


@dataclass(frozen=True)
class Tool:
    op: str
    topic: str = ""
    behavior: str = ""


def conditional_plan(parts, text, saved):
    condition, request = parts
    if not request or re.search(r"^(?:那|这|玩具|小车|我|的|辆|个)+$", request):
        return Tool("clarify")
    # Negative conditions must not be stored under their affirmative topic.
    polarity = re.sub(r"不太?(?:好|顺利?)|不顺", "", condition)
    if re.search(r"不|没|并非", polarity):
        return Tool("clarify")
    topic = facet("用户说的偏好出现在什么场景", condition, TOPICS, "other")
    if topic == "other" and not LONG_TERM.search(condition):
        return Tool("clarify")
    behavior = facet("用户要求什么动作", request, ACTIONS, "note")
    if re.search(r"不要|不用|不想|不必|别", request):
        if re.search(r"安静|静一静|不打扰|别打扰|不要打扰", request):
            behavior = "quiet"
        elif re.fullmatch(r"(?:请|就)?(?:别|不要|不用)(?:再)?(?:把)?(?:小车|玩具车)?(?:递|推|送)(?:小车|玩具车)?(?:过来|给我|到我手边)?(?:了)?", request):
            behavior = "quiet"
        else:
            return Tool("clarify")
    if behavior == "deliver" and not (re.search(r"车|玩具", request) and
                                      re.search(r"(?:推|送|递|拿|放|给).{0,8}(?:给我|过来|到我|我手|我身边)|(?:车|玩具)给我", request)):
        return Tool("clarify")
    if behavior == "note":
        return Tool("clarify")
    if topic == "other":
        topic = match_saved(text, {k:v for k,v in saved.items() if k not in TOPICS}) or uuid.uuid4().hex
    return Tool("remember", topic, behavior)


def match_saved(text, saved):
    if not saved:
        return ""
    ids = {str(i+1): key for i, key in enumerate(saved)}
    result = choose("选择用户明确指的同一主题的偏好，即使新旧态度相反。若无匹配选0",
                    {"请求": text[:160], "记忆": {i: saved[k]["statement"][:80] for i,k in ids.items()}}, ["0", *ids])
    scores = rank(text, {k:(v["statement"],) for k,v in saved.items()})
    score, key = scores[0]
    if score >= .65 and (len(scores) == 1 or score-scores[1][0] >= .06):
        return key
    return key if score >= .59 and ids.get(result) == key else ""


def plan(text, saved):
    """No writes here. Even a slow inference can be discarded when a new turn starts."""
    words = command_words(text)
    if not words or REPORT.search(text) or re.search(r"如果我说|假如|别人说|举个例子|(?:朋友|他|她).{0,4}(?:喜欢|偏好|习惯)", text):
        return None
    if re.search(r"密码|验证码|身份证|银行卡|家庭住址", words):
        return Tool("private")
    if QUERY.search(words) and not FORGET.search(words):
        return Tool("recall")
    if FORGET.search(words):
        if re.search(r"别忘|不要忘|别删|不要删|我忘(?:了|记)(?:带|拿|做|去)", words):
            return None
        topic = facet("要移除什么场景的记忆", text, TOPICS, "other")
        if topic == "other":
            topic = match_saved(text, saved)
        return Tool("forget", topic)
    parts = conditional_parts(text)
    if parts:
        if ONCE.search(words) and not FUTURE.search(words) or re.search(
                r"吗$|么$|会不会|要不要|你觉得|过去|以前|昨天|曾经|当时|上次|我记得|我说过", words):
            return Tool("clarify")
        return conditional_plan(parts, text, saved)
    temporary = bool(ONCE.search(words) and not FUTURE.search(words))
    no_delivery = re.search(r"(?:别|不要|不用|不想)(?:再)?[^，。；]{0,8}(?:车|玩具)", text)
    if temporary and no_delivery:
        return Tool("once", behavior="quiet")
    if LONG_TERM.search(words) and not temporary:
        if re.search(r"你喜欢|你记得吗|会不会|你觉得|是不是|要不要|吗[？?]?$|我记得|过去|以前|昨天|曾经", words) and not FUTURE.search(words):
            return None
        clauses = re.split(r"的时候|时(?:候)?[，,、 ]*", text, maxsplit=1)
        topic = facet("用户说的偏好出现在什么场景", clauses[0], TOPICS, "other")
        behavior = facet("用户希望台灯具体做什么。个人喜好若没有要求设备行动则选没有动作",
                         clauses[-1] or text, ACTIONS, "note")
        if behavior == "deliver" and re.search(r"(别|不要|不想|不用|不喜欢)[^，。；]{0,10}(车|玩具)", text):
            behavior = "quiet"
        if topic == "other":
            topic = match_saved(text, {k:v for k,v in saved.items() if k not in ("reading","low_mood")})
            topic = topic or uuid.uuid4().hex
        return Tool("remember", topic, behavior)
    # Direct wishes and commands continue down their own path, including negations.
    need = personal_need(words)
    if need == "read":
        return Tool("respond", "reading", "read") if "reading" in saved else None
    if need == "deliver":
        return Tool("respond", "low_mood", "deliver")
    scores = rank(words, MOMENT)
    score, intent = scores[0]
    if score >= .68 and score-scores[1][0] >= .035:
        if intent == "quiet":
            return Tool("once", behavior="quiet")
        if intent == "deliver" and re.search(r"车|玩具", words) and not re.search(r"别|不要|不用|不想", words):
            return Tool("once", behavior="deliver")
        if intent == "low" and not re.search(r"不难过|不沮丧|昨天|上次|以前|没有.{0,3}难过", words):
            return Tool("respond", "low_mood", "deliver")
    if saved and not re.search(r"别|不要|不想|昨天|上次", words):
        custom = {k:v for k,v in saved.items() if k not in TOPICS and v["behavior"] != "note"}
        if custom:
            topic = match_saved(text, custom)
            if topic and choose("用户现在是否明确处在这项偏好所说的情境？仅谈论它不算",
                                [text, custom[topic]["statement"]], ["是","否"]) == "是":
                return Tool("respond", topic)
    return None


def apply(tool, text, desk, path=None):
    """Returns (feedback, motion, session_quiet). Call only after the turn is still current."""
    path = path or database()
    if tool.op == "clarify":
        return "还不能确定你说的条件和动作。请把两部分一起再说一遍。本句未保存，也未发送动作。", None, None
    if tool.op == "private":
        return "这类资料不写入偏好。", None, None
    if tool.op in ("remember", "forget"):
        with closing(connect(path)) as con, con:
            con.execute("BEGIN IMMEDIATE")
            if tool.op == "remember":
                if (not con.execute("SELECT 1 FROM preferences WHERE topic=?", (tool.topic,)).fetchone()
                        and con.execute("SELECT count(*) FROM preferences").fetchone()[0] >= 12):
                    return "偏好已满，请先忘记一条旧偏好。", None, None
                con.execute("INSERT INTO preferences VALUES (?, ?, ?) ON CONFLICT(topic) DO UPDATE SET "
                            "statement=excluded.statement, behavior=excluded.behavior",
                            (tool.topic, text[:160], tool.behavior))
                return "已记住：" + text, None, None
            changed = con.execute("DELETE FROM preferences WHERE topic=?", (tool.topic,)).rowcount
            return ("已删除这项偏好。" if changed else "没有找到相符的已保存偏好。"), None, None
    saved = facts(path)
    if tool.op == "recall":
        summary = "；".join(f["statement"] for f in saved.values())
        return ("已记住：" + summary if saved else "目前没有保存偏好。"), None, None
    behavior = tool.behavior
    if tool.op == "respond":
        behavior = saved.get(tool.topic, {}).get("behavior", behavior)
        if tool.topic == "reading" and behavior in ("quiet", "note"):
            return "为你照亮书页。", {"motion": "read"}, behavior == "quiet"
    if behavior == "quiet":
        return "我会安静陪你，保持当前照明。", None, True
    if behavior == "deliver" and desk.get("toy", {}).get("at_owner"):
        return "小车已经在你手边了。", None, False
    if behavior in ("deliver", "nod", "shake", "read"):
        return "按你的意愿回应。", {"motion": behavior}, False
    return "保持当前任务。", None, None
