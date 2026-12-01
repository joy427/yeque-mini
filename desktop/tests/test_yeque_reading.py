"""Hardware-free checks for the transcript-to-lamp path."""
from pathlib import Path
import sys
import time
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
from lamp_intents import COMMANDS, command_words
from lamp_link import DeskInteraction


class ReadingCommandTests(unittest.TestCase):
    def test_reading_survives_gestures_and_unrelated_voice_until_cancelled(self):
        desk = DeskInteraction()
        for motion, reading in [("read", True), ("shake", True), ("rest", False), ("shake", False)]:
            cmd = {"time": desk.command_at + 1, "motion": motion, "text": ""}
            desk.update({"active": True, "lamp_command": cmd}, 0, executing=True)
            self.assertEqual((desk.action, desk.reading), (motion, reading))
            if reading:
                phrase = desk.command_at + .1
                state = {"active": True, "history": [{"time": time.time(), "phrase_started": phrase}],
                         "phrase_started": phrase, "acoustic": {"metrics": {"voiced_seconds": 1}},
                         "vad": {"uncertainty": {"label": "低"},
                                 "hypotheses": [{"label": "愉快", "probability": .9}]}}
                desk.update(state, 0)
                self.assertEqual((desk.action, desk.token), (motion, cmd["time"]))

    def test_reader_can_address_the_lamp_or_use_an_existing_command(self):
        for text in ("小页雀，陪我看书。", "小叶雀陪我看书。", "陪我看书"):
            with self.subTest(text=text):
                desk = DeskInteraction()
                event = {"text": text, "motion": COMMANDS[command_words(text)],
                         "time": desk.command_at + 1}
                desk.update({"active": True, "lamp_command": event}, reset_at=0)
                self.assertEqual(desk.action, "read")
                desk.update({"active": True, "lamp_command": event}, reset_at=0)
                self.assertEqual(desk.token, event["time"])
                desk.update({"active": True}, reset_at=0)
                self.assertEqual((desk.action, desk.token), ("read", event["time"]))

    def test_negation_or_background_conversation_does_not_trigger_reading(self):
        for text in ("小页雀，不要陪我看书", "小叶雀不要陪我看书。", "她说小页雀陪我看书", "小页雀"):
            with self.subTest(text=text):
                self.assertNotIn(command_words(text), COMMANDS)
