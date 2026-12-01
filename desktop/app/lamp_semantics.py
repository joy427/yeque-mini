"""Local semantic retrieval over the capabilities implemented by the desk lamp."""
from functools import lru_cache
import os
from pathlib import Path
import re

from lamp_intents import PREFIX, command_words, personal_need


EXAMPLES = {
    "read": ("打开灯照亮我的书本", "把灯光对准书上的字", "读书时太暗了给我照亮一点", "请照一下纸面",
             "我现在打算坐下来看两页书"),
    "shake": ("左右摆一摆脑袋", "做个摇头的动作", "轻轻摇动头部", "摇几下脑袋"),
    "nod": ("上下点一下脑袋", "给我点个头", "用点头表示同意"),
    "lift": ("请仰起脑袋", "把你的头抬高一些"),
    "deliver": ("请把红色玩具车送到我手边", "帮我把桌上的小车推过来"),
    "rest": ("请关灯休息", "结束任务回到休息姿势"),
    "repeat": ("重复刚才的动作", "再做一遍", "可以再来一次吗"),
    "none": ("我在和朋友聊天", "我昨天读完了一本书", "我喜欢这辆车", "今天天气真好",
             "你会做什么", "我今天准备去公园散步", "这是个好主意", "我准备买台新灯",
             "帮忙递个水杯", "帮我把苹果拿过来", "打开家里的电器", "刚读了一本不错的小说"),
}
ASK = "你想让我再做哪个动作？"
REPORT = re.compile(r"(?:他|她|别人|同事|朋友|妈妈|爸爸|老师)(?:刚才|刚刚|曾经|刚)?(?:说|问|叫|让)|(?:我|刚才).{0,8}(?:跟|和|对).{1,8}(?:说|提|聊)|[“「].+[”」]")
NEGATIVE = re.compile(r"不要|不用|不必|(?<!特)别(?!人|的|致)|不想|不需要|不能|不可以|不许|不准")


@lru_cache(maxsize=1)
def embedder():
    import numpy as np
    import onnxruntime as ort
    from tokenizers import Tokenizer

    root = Path(os.environ.get("MELODYMAP_ROOT", r"D:\MelodyMap")) / "models/bge-small-zh-v1.5"
    if not all((root / f).is_file() for f in ("tokenizer.json", "model_int8.onnx")):
        raise FileNotFoundError("缺少本地中文语义模型")
    tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
    tokenizer.enable_truncation(max_length=96)
    tokenizer.enable_padding()
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(str(root / "model_int8.onnx"), options, providers=["CPUExecutionProvider"])

    def embed(texts):
        encoded = tokenizer.encode_batch(texts)
        inputs = {key: np.asarray([getattr(item, attr) for item in encoded], dtype=np.int64)
                  for key, attr in (("input_ids", "ids"), ("attention_mask", "attention_mask"),
                                    ("token_type_ids", "type_ids"))}
        vectors = session.run(None, inputs)[0][:, 0, :]
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

    return embed


@lru_cache(maxsize=1)
def encoder():
    embed = embedder()
    labels = [label for label, examples in EXAMPLES.items() for _ in examples]
    bank = embed([s for examples in EXAMPLES.values() for s in examples])
    def classify(text):
        scores = bank @ embed([text])[0]
        ranks = sorted(((max(v for v, key in zip(scores, labels) if key == label), label)
                        for label in EXAMPLES), reverse=True)
        score, label = ranks[0]
        return label if score >= .66 and score - ranks[1][0] >= .045 else "none"
    return classify


def interpret(text, desk):
    """Return bounded command arguments, user feedback and an optional spoken question."""
    words = command_words(text)
    if not words or REPORT.search(text) or NEGATIVE.search(words) or words == command_words(ASK):
        return None, "保持当前任务。", False
    if re.search(r"想买|打算买|准备买|昨天|上周|听说|如果我说|假如|你会不会|你知道|什么意思|^你会.+吗$", words):
        return None, "保持当前任务。", False
    if PREFIX.fullmatch(words):
        return None, "只听到半句话，请继续说。", False
    need = personal_need(words)
    if need == "read":
        return {"motion": "read"}, "听到你想读书，准备照亮书页。", False
    if need == "deliver":
        if desk.get("toy", {}).get("at_owner"):
            return None, "小车已经在你手边了。", False
        return {"motion": "deliver"}, "听到你心情低落，准备把小车推到你手边。", False
    preserve = re.search(r"(?:灯(?:光)?(?:要)?继续|继续(?:给我)?(?:照|亮)|保持(?:灯亮|照明))", words)
    request = words[:preserve.start()] if preserve else words
    if re.search(r"然后|完.{0,3}再|先.+再", request) or (
            re.search(r"点.{0,3}头", request) and re.search(r"摇.{0,3}头", request)):
        return None, "请先告诉我想做的第一个动作。", False
    request = re.sub(r"(?:我|因为)(?:有点)?看不清.*$", "", request) or request
    label = encoder()(request)
    if label == "nod" and not re.search(r"点.{0,3}(?:头|脑袋)(?!疼|晕|痛)|上下.{0,4}(?:头|脑袋)|颔首", request):
        return None, "没有听出点头请求。", False
    if preserve and (not desk.get("reading_light") or label != "shake"):
        return None, "请先进入阅读，再让我摇头。", False
    if label == "repeat":
        previous = desk.get("last_completed") if desk.get("connected") else None
        if not previous:
            return None, ASK, True
        return dict(previous), "重复上一次已完成的动作。", False
    if label == "none":
        return None, "没有听出明确的动作请求。", False
    if label == "deliver" and not re.search(r"车|玩具", words):
        return None, "你希望我推桌上的小车吗？", False
    if label == "deliver" and desk.get("toy", {}).get("at_owner"):
        return None, "小车已经在你手边了。", False
    args = {"motion": label}
    if label == "shake":
        if re.search(r"(?:[三四五六七八九十多]|[3-9]|\d{2,})(?:次|下|遍)", words):
            return None, "一次可以摇一下或两下。", False
        if re.search(r"[两二2](?:次|下|遍)", words):
            args["count"] = 2
        if re.search(r"轻|小幅", words):
            args["gentle"] = True
    return args, "已理解动作请求。", False
