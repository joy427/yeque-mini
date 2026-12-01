from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
from lamp_link import DeskInteraction
from lamp_semantics import ASK, interpret


class ContextTests(unittest.TestCase):
    def test_tone_waits_for_the_current_utterance_before_moving_the_toy(self):
        desk = DeskInteraction()
        stamp = desk.command_at + 1
        state = {"active": True, "phrase_started": stamp, "sound_at": stamp,
                 "tone_reviewed_until": stamp - .1}
        with patch("lamp_link.reaction", return_value="deliver"):
            desk.update(state, 0)
            self.assertIsNone(desk.action)
            state["tone_reviewed_until"] = stamp + .1
            desk.update(state, 0)
            self.assertEqual(desk.action, "deliver")

    def test_repeat_requires_a_completed_command_from_the_connected_lamp(self):
        desk = DeskInteraction()
        with patch("lamp_semantics.encoder", return_value=lambda _: "repeat"):
            for action in ("shake", "nod"):
                event = dict(time=desk.command_at + 1, text="测试", motion=action)
                desk.update({"active": True, "lamp_command": event}, 0)
                reply = {"command_token": event["time"]}
                for token, settled in [(event["time"]-1, True), (event["time"], False)]:
                    desk.observe({"command_token": token}, settled)
                    self.assertIsNone(desk.last_completed)
                desk.observe(reply, True)
                context = dict(connected=True, last_completed=desk.last_completed)
                self.assertEqual(interpret("再来一下", context)[0], {"motion": action})
                context["connected"] = False
                self.assertEqual(interpret("再来一下", context), (None, ASK, True))

    def test_delivery_needs_a_successful_scene_report(self):
        desk = DeskInteraction()
        event = dict(time=desk.command_at + 1, text="推车", motion="deliver")
        desk.update({"active": True, "lamp_command": event}, 0)
        reply = {"command_token": event["time"], "toy": {"at_owner": False}}
        desk.observe(reply, True)
        self.assertIsNone(desk.last_completed)
        reply["toy"]["at_owner"] = True
        desk.observe(reply, True)
        self.assertEqual(desk.last_completed, {"motion": "deliver"})

    def test_report_and_negation_do_not_request_a_motion(self):
        with patch("lamp_semantics.encoder", side_effect=AssertionError):
            for text in ("朋友说让我摇头", "我刚才跟朋友说这页太暗", "不用帮我照亮书本", ASK):
                self.assertIsNone(interpret(text, {})[0])
