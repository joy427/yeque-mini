from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
from lamp_link import DeskInteraction
from preference_memory import Tool, apply, facts


class PreferenceTests(unittest.TestCase):
    def test_restart_override_replace_and_forget(self):
        with tempfile.TemporaryDirectory() as folder:
            db = Path(folder) / "preferences.sqlite3"
            apply(Tool("remember", "low_mood", "quiet"), "难过时安静", {}, db)
            apply(Tool("remember", "reading", "quiet"), "看书不打扰", {}, db)
            mood = Tool("respond", "low_mood", "deliver")
            self.assertEqual(apply(mood, "", {}, db)[1:], (None, True))
            self.assertEqual(apply(Tool("once", behavior="deliver"), "", {}, db)[1], {"motion":"deliver"})
            self.assertEqual(facts(db)["low_mood"]["behavior"], "quiet")
            apply(Tool("remember", "low_mood", "deliver"), "以后递车", {}, db)
            self.assertEqual(set(facts(db)), {"low_mood", "reading"})
            self.assertIsNone(apply(mood, "", {"toy":{"at_owner":True}}, db)[1])
            apply(Tool("forget", "low_mood"), "", {}, db)
            self.assertEqual(list(facts(db)), ["reading"])

    def test_quiet_blocks_spontaneous_action_and_explicit_rest_interrupts(self):
        desk = DeskInteraction()
        state = {"active": True, "quiet_session": True, "phrase_started": desk.command_at + 1}
        desk.update(state, 0)
        self.assertIsNone(desk.action)
        state["lamp_command"] = {"motion":"rest", "time":desk.command_at + 1, "text":"回到待机"}
        desk.update(state, 0)
        self.assertEqual(desk.action, "rest")
