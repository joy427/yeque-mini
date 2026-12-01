"""Keep only the parts of a spoken preference supported by both transcripts."""
from dataclasses import dataclass
import re

from lamp_intents import COMMANDS, TIME_CLAUSE, command_words, conditional_parts, personal_need
from lamp_semantics import REPORT


ACTIONS = {"deliver": "把小车推给我", "read": "照亮书页", "quiet": "安静陪我",
           "nod": "点点头", "shake": "摇摇头"}
CONDITIONS = {"low_mood": "我心情低落", "reading": "我看书"}
CANCEL = re.compile(r"(?:算了|取消|不用了|不记了|别记了|不要记了|取消这条偏好)[吧了]?")
EXCLUDED = re.compile(r"举例|假如|如果我说|如果你|昨天|刚才|以前|这次|现在就|(?:你|他|她)说|要不要|会不会|什么时候|[吗么]$")
NEGATIVE = re.compile(r"并非|没有|不要|不用|不想|不必|别|不再|不[是会要]|不(?:太)?(?:沮丧|失落|难过|开心|看书|伤心|低落)")
ACTION_RE = re.compile(r"(?:把|将|请|帮我)?(?:那辆|这辆|一辆)?(?:小车|玩具车|红车)(?:推|递|送|拿)?(?:给我|到我手边|过来)|(?:推|递|送)(?:那辆|这辆)?(?:小车|玩具车|红车)(?:给我|过来)")


def action_id(words):
    if NEGATIVE.search(words):
        return None
    words = re.sub(r"^(?:请|就|帮我|你可以|你就)|(?:吧|就好|就行)$", "", words)
    action = COMMANDS.get(words)
    if action in ACTIONS and not personal_need(words):
        return action
    if ACTION_RE.fullmatch(words):
        return "deliver"
    return next((key for key, phrase in ACTIONS.items() if words == phrase), None)


def condition_id(words):
    # Require an entire condition. A stray emotional word in an unrelated reply
    # must not fill a slot or create a permanent preference.
    core = re.sub(r"^(?:(?:在|每当|当)?我)?(?:感到|觉得|感觉)?(?:自己)?(?:有点儿?|有些|很|特别)?", "", words)
    if re.fullmatch(r"(?:心情|情绪)?(?:沮丧|低落|失落|难过|伤心|不太好|不好|很差)", core):
        return "low_mood"
    if re.fullmatch(r"(?:在|正在)?(?:看|读)(?:这本|那本|一会儿)?书|阅读", core):
        return "reading"
    return None


def slots(text):
    words = command_words(text)
    if REPORT.search(text) or EXCLUDED.search(words):
        return None, None
    parts = conditional_parts(text)
    if not parts:
        boundary = TIME_CLAUSE.search(words)
        parts = (words[:boundary.start()], words[boundary.end():]) if boundary else (words, "")
    condition, request = parts
    # ASR may lose the boundary word while retaining the imperative.
    if not request and not NEGATIVE.search(condition):
        match = ACTION_RE.search(condition)
        if match and match.end() == len(condition):
            condition, request = condition[:match.start()], condition[match.start():]
    return condition_id(condition), action_id(request or words)


@dataclass(frozen=True)
class SlotQuestion:
    missing: str
    known: str

    @property
    def prompt(self):
        if self.missing == "both":
            return "前半句没听清。可以接着说动作，也可以重新说整句。"
        if self.missing == "condition":
            return f"我听清了你想让我{ACTIONS[self.known].replace('给我', '给你').replace('陪我', '陪你')}。你希望我在什么时候这样做？"
        return f"我听清了条件是“{CONDITIONS[self.known]}”。那时你想让我做什么？"

    def complete(self, first, second):
        if not second or self.missing == "both":
            return None
        def answer(text):
            words = re.sub(r"^(?:我说的是|我的意思是|就是|是)", "", command_words(text))
            if REPORT.search(text) or EXCLUDED.search(words):
                return None
            if self.missing == "action":
                return action_id(words)
            boundary = TIME_CLAUSE.search(words)
            if boundary and boundary.end() != len(words):
                return None
            return condition_id(words[:boundary.start()] if boundary else words)
        a, b = answer(first), answer(second)
        if not a or a != b:
            return None
        topic, behavior = (a, self.known) if self.missing == "condition" else (self.known, a)
        return f"在{CONDITIONS[topic]}的时候，{ACTIONS[behavior]}。"


def missing_slot(first, second):
    if not second or any(REPORT.search(t) or EXCLUDED.search(command_words(t)) for t in (first, second)):
        return None
    a, b = slots(first), slots(second)
    if a[1] and a[1] == b[1] and (not a[0] or a[0] != b[0]):
        # Explicit long-term requests may establish custom topics in the existing planner.
        parts = [conditional_parts(t) for t in (first, second)]
        if (all(parts) and parts[0][0] == parts[1][0] and
                re.search(r"以后|今后|每次|下次|记住", parts[0][0])):
            return None
        return SlotQuestion("condition", a[1])
    if a[0] and a[0] == b[0] and (not a[1] or a[1] != b[1]):
        parts = [conditional_parts(t) for t in (first, second)]
        if (not a[1] and not b[1] and all(parts) and parts[0][1] == parts[1][1]
                and len(parts[0][1]) >= 4 and not re.fullmatch(r"(?:那辆|这辆|我的)?(?:玩具|小车|玩具车)", parts[0][1])):
            return None  # Let the open-ended semantic planner handle an agreed request.
        return SlotQuestion("action", a[0])
    return None
