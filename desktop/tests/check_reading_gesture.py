"""Drive a running companion_desk Webots controller over its desktop protocol."""
import json
import math
from pathlib import Path
import socket
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
from lamp_intents import COMMANDS, command_words
from lamp_link import ADDRESS, DeskInteraction


def book_angle(reply):
    """Angle from the spotlight axis to the book cover centre in companion_desk."""
    yaw, *bends = map(math.radians, reply["angles"])
    pitch = sum(bends)
    axis = (math.cos(yaw)*math.cos(pitch), math.sin(yaw)*math.cos(pitch), math.sin(pitch))
    rim = [cm / 100 for cm in reply["rim_cm"]]
    ray = [book - tip - .0048*direction for book, tip, direction
           in zip((.58, .08, .0195), rim, axis)]
    cosine = sum(d*r for d, r in zip(axis, ray)) / math.hypot(*ray)
    return math.acos(max(-1, min(1, cosine)))


def main():
    desk = DeskInteraction()
    seq = 0
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as channel:
        channel.connect(ADDRESS)
        channel.settimeout(2)

        def say(text):
            command = {"time": time.time(), "text": text, "motion": COMMANDS[command_words(text)]}
            desk.update({"active": True, "lamp_command": command}, 0, executing=True)

        def sample():
            nonlocal seq
            seq += 1
            packet = dict(protocol="melody-lamp/3", seq=seq, action=desk.action,
                          token=desk.token, reading=desk.reading)
            channel.send(json.dumps(packet).encode())
            reply = json.loads(channel.recv(8192))
            assert reply["seq"] == seq and not reply["busy"], reply
            time.sleep(.025)
            return reply

        def wait_for(action):
            deadline = time.monotonic() + 12
            while time.monotonic() < deadline:
                r = sample()
                if r["action"] == action and r["error_deg"] <= 2 and not r["in_sequence"]:
                    return r
            raise AssertionError(f"Timed out waiting for {action}")

        def hold(seconds, action, light):
            deadline = time.monotonic() + seconds
            while time.monotonic() < deadline:
                r = sample()
                assert r["action"] == action and r["reading_light"] == light, r
                assert not r["in_sequence"] and r["error_deg"] <= 2, r

        sample()  # Check controller ownership before sending a command.
        say("小页雀，陪我看书")
        read = wait_for("read")
        hold(10, "read", True)
        say("摇摇头")
        samples = []
        deadline = time.monotonic() + 12
        while time.monotonic() < deadline:
            r = sample()
            assert r["reading_light"] and book_angle(r) < .46, r
            samples.append(r)
            if r["action"] == "read":
                break
        assert samples[0]["action"] == "shake" and samples[-1]["action"] == "read"
        yaw = [r["angles"][0] for r in samples]
        centre = read["angles"][0]
        assert min(yaw) < centre-3 and max(yaw) > centre+3
        assert samples[-1]["error_deg"] <= 2
        hold(3, "read", True)  # Repeated packets still request the same shake.
        say("摇摇头")
        assert sample()["action"] == "shake"
        previous_shake = dict(protocol="melody-lamp/3", seq=seq, action="shake",
                              token=desk.token, reading=True)
        say("回到待机")
        cancelled = sample()
        assert not cancelled["reading_light"] and cancelled["action"] == "rest", cancelled
        channel.send(json.dumps(previous_shake).encode())
        late = json.loads(channel.recv(8192))
        assert late["action"] == "rest" and not late["reading_light"], late
        wait_for("rest")
        hold(4, "rest", False)
        print(f"Read 10 s; shake yaw {min(yaw):.1f} to {max(yaw):.1f} deg; "
              f"max book angle {math.degrees(max(map(book_angle, samples))):.1f} deg; "
              f"return error {samples[-1]['error_deg']:.2f} deg; "
              f"{len(samples)} lit samples; cancelled and stayed dark for 4 s.")


if __name__ == "__main__":
    main()
