from pathlib import Path
import sys
import time
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
from lamp_commands import PreferenceTurns, Utterances
from preference_dialogue import SlotQuestion, missing_slot


class DialogueTests(unittest.TestCase):
    def setUp(self):
        self.events = []
        self.buf = Utterances(16000)
        self.turns = PreferenceTurns(self.buf, lambda: True, lambda **kw: self.events.append(kw),
                                     lambda _: self.fail("Unexpected audio join"), lambda: False)
        self.clip = np.zeros(3200, dtype=np.float32)

    def hear(self, first, second):
        with patch("lamp_commands.second_transcript", return_value=second):
            return self.turns.prepare(first, self.clip, time.monotonic())

    def test_disputed_condition_requires_only_the_condition(self):
        q = missing_slot("在我沮丧的时候把小车推给我", "在我高兴的时候把小车推给我")
        self.assertEqual(q, SlotQuestion("condition", "deliver"))
        self.assertIsNone(q.complete("我难过的时候", "我看书的时候"))
        for answer in ("她说我难过的时候", "我沮丧的时候别推小车", "我不沮丧的时候", "小车", "什么时候"):
            self.assertIsNone(q.complete(answer, answer))
        self.assertIn("心情低落", q.complete("我沮丧的时候", "我难过时"))

    def test_conflicting_or_negative_action_must_not_turn_into_a_direct_command(self):
        self.assertIsNone(self.hear("在我看书的时候点点头", "在我看书的时候摇摇头"))
        self.assertEqual(self.turns.question, SlotQuestion("action", "reading"))
        for first, second in (("点点头", "摇摇头"), ("不要把小车推给我", "把小车推给我"),
                              ("我有点沮丧", "我有点沮丧")):
            self.assertIsNone(self.hear(first, second))
            self.assertIsNotNone(self.turns.question)
        text, _, check, evidence = self.hear("点点头", "点点头")
        self.assertTrue(check)
        self.assertIn("看书", text)
        self.assertEqual(evidence["primary"], "点点头")

    def test_timeout_cancel_and_unrelated_new_command(self):
        damaged = "在我感到上的时候把小车推给我"
        for follow in ("取消", "回到待机", None):
            self.assertIsNone(self.hear(damaged, damaged))
            if follow == "取消":
                self.assertIsNone(self.hear(follow, follow))
            elif follow:
                self.assertEqual(self.hear(follow, follow)[:3], (follow, None, False))
            else:
                self.turns.deadline = time.monotonic() - 1
                self.turns.tick()
                self.assertIn("结束等待", self.events[-1]["command_feedback"])
            self.assertIsNone(self.turns.question)
            self.assertIsNone(self.turns.fragment)

    def test_unverified_followup_cannot_complete_a_preference(self):
        self.assertIsNone(SlotQuestion("condition", "deliver").complete("我沮丧的时候", None))
        self.assertIsNone(missing_slot("在我难过的时候小车", "在我改的时候小车"))
        self.assertIsNone(missing_slot("在我难过的时候别推小车", "在我难过的时候别推小车"))
        self.assertIsNone(missing_slot("他说在我难过时把小车推给我", "在我看书时把小车推给我"))

    def test_action_after_a_garbled_prefix_is_never_an_immediate_command(self):
        self.assertIsNone(self.hear("在我感到上", "在我感到上"))
        self.turns.deadline = time.monotonic() - 1
        self.turns.tick()
        self.assertEqual(self.turns.question.missing, "both")
        self.assertIsNone(self.hear("把小车推给我", "把小车推给我"))
        self.assertEqual(self.turns.question, SlotQuestion("condition", "deliver"))
        text, _, check, _ = self.hear("我沮丧的时候", "我难过的时候")
        self.assertTrue(check)
        self.assertIn("小车", text)
