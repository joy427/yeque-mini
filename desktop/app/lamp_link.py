"""Drive the local Webots simulation from fresh microphone inferences."""
import json
import os
from pathlib import Path
import socket
import subprocess
import threading
import time


WEBOTS = Path(os.environ.get("MELODYMAP_WEBOTS_EXE", r"D:\game\Webots\msys64\mingw64\bin\webotsw.exe"))
WORLD = Path(__file__).resolve().parents[2] / "simulation" / "worlds" / "companion_desk.wbt"
ADDRESS = ("127.0.0.1", 49739)
MOTIONS = {
    "deliver": "把红色小车推到你手边", "reset_toy": "重新摆好小车", "read": "为笔记本照明",
    "nod": "上下点头两次", "shake": "左右摇头",
    "notice": "听到声音，转头倾听",
    "rest": "回到待机姿态", "attend": "微微侧头倾听", "soft": "缓缓垂下灯头",
    "lift": "抬起灯头回应", "comfort": "轻轻低头靠近",
    "space": "向侧后方收拢", "curious": "抬臂歪头回应",
}
BY_TONE = {"平静": "soft", "中性": "attend", "愉快": "lift", "悲伤": "deliver",
           "愤怒": "space", "恐惧/紧张": "comfort", "惊讶/高唤醒": "curious"}


def reaction(state):
    history = state["history"]
    age = time.time() - state.get("sound_at", 0)
    if not state["active"] or state.get("error"):
        return None
    if (not history or history[-1].get("phrase_started") != state.get("phrase_started")
            or state.get("reading_blocked") or time.time() - history[-1]["time"] > 4):
        return "notice" if age < 0.8 else None
    vad = state.get("vad") or {}
    candidates = vad.get("hypotheses") or []
    metrics = (state.get("acoustic") or {}).get("metrics") or {}
    if not candidates or metrics.get("voiced_seconds", 0) < 0.55:
        return None
    first = candidates[0]
    # Match the desktop's describeTone ambiguity thresholds.
    if (vad["uncertainty"]["label"] == "高" or first["probability"] < 0.32 or
            len(candidates) > 1 and first["probability"] - candidates[1]["probability"] < 0.075):
        if vad["arousal"] >= 0.62:
            return "curious"
        if vad["arousal"] < 0.38:
            return "soft"
        return "attend"
    return BY_TONE.get(first["label"], "attend")


class DeskInteraction:
    """Only new input changes a held pose. Repeated packets carry the same event ID."""
    def __init__(self):
        self.action = None
        self.token = 0
        self.source = ""
        self.phrase = 0
        self.command_at = time.time()
        self.changed = 0
        self.reading = False
        self.args = {}
        self.last_completed = None

    def update(self, state, reset_at, executing=False):
        cmd = state.get("lamp_command") if state["active"] else None
        if reset_at > self.command_at and (not cmd or reset_at >= cmd["time"]):
            cmd = {"time": reset_at, "motion": "reset_toy", "text": ""}
        if cmd and cmd["time"] > self.command_at:
            self.command_at = self.token = cmd["time"]
            self.action = cmd["motion"]
            self.args = {k: cmd[k] for k in ("count", "gentle") if k in cmd}
            self.last_completed = None
            if self.action != "shake":
                self.reading = self.action == "read"
            self.source = f"听到「{cmd['text']}」 · " if cmd["text"] else ""
            return
        phrase = state.get("phrase_started", 0)
        if (self.reading or executing or state.get("quiet_session") or time.time() < state.get("incomplete_until", 0)
                or phrase <= self.command_at or (self.action == "deliver" and phrase == self.phrase)):
            return
        action = reaction(state)
        # Let transcription distinguish a conditional preference from a present
        # need before a tone estimate can move the physical toy.
        if (action == "deliver" and "tone_reviewed_until" in state and
                state.get("sound_at", 0) > state["tone_reviewed_until"]):
            return
        preference = state.get("saved_preferences", {}).get("low_mood", {}).get("behavior")
        if preference == "quiet" and action in ("notice", "deliver", "comfort", "soft"):
            return
        if action == "deliver" and preference:
            action = preference if preference in ("deliver", "nod", "shake", "read") else None
        if not action or action == self.action or (action == "notice" and self.action not in (None, "rest", "attend", "reset_toy")):
            return
        now = time.monotonic()
        if now-self.changed < .4 and action != "deliver":
            return
        self.action, self.token, self.phrase = action, phrase, phrase
        self.source = "语气听起来低落 · " if action == "deliver" else ""
        self.changed = now
        self.args = {}

    def observe(self, reply, settled):
        if self.token != self.command_at or self.token != reply.get("command_token") or not settled:
            return
        if self.action == "deliver" and not reply["toy"]["at_owner"]:
            return
        if self.action in ("read", "shake", "nod", "lift", "deliver", "rest"):
            self.last_completed = {"motion": self.action, **self.args}


class LampLink:
    def __init__(self):
        self.lock = threading.Lock()
        self.stop_event = None
        self.worker = None
        self.process = None
        self.status = {"enabled": False, "message": "台灯联动已关闭"}
        self.last_launch = -100.0
        self.reset_at = 0

    def reset_desk(self):
        with self.lock:
            if not self.status.get("connected"):
                raise ValueError("请先连接桌面台灯。")
            self.reset_at = time.time()

    def snapshot(self):
        with self.lock:
            return dict(self.status)

    def enable(self):
        with self.lock:
            if self.worker and self.worker.is_alive():
                return
            self.stop_event = threading.Event()
            self.status = {"enabled": True, "message": "正在连接 Webots 台灯…"}
            self.worker = threading.Thread(target=self._run, args=(self.stop_event,), daemon=True)
            self.worker.start()

    def disable(self):
        with self.lock:
            if self.stop_event:
                self.stop_event.set()
            self.worker = None
            self.status = {"enabled": False, "message": "台灯联动已关闭"}

    def _update(self, event, message, **fields):
        with self.lock:
            if self.stop_event is event and not event.is_set():
                self.status = {"enabled": True, "message": message, **fields}

    def _run(self, event):
        from live_emotion import live_engine

        seq = 0
        last_reply = time.monotonic()
        interaction = DeskInteraction()
        executing = False
        seen_controller = False
        synchronized = False
        launch_attempted = False
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as channel:
                channel.connect(ADDRESS)
                channel.settimeout(0.22)
                while not event.is_set():
                    now = time.monotonic()
                    state = live_engine.snapshot()
                    if synchronized:
                        interaction.update(state, self.reset_at, executing)
                    seq += 1
                    payload = {"protocol": "melody-lamp/3", "seq": seq, "action": interaction.action,
                               "token": interaction.token, "reading": interaction.reading, **interaction.args}
                    channel.send(json.dumps(payload).encode())
                    until = now + .22
                    reply = {}
                    while time.monotonic() < until:
                        channel.settimeout(max(.001, until-time.monotonic()))
                        try:
                            candidate = json.loads(channel.recv(4096))
                        except (TimeoutError, ConnectionResetError, ConnectionRefusedError, ValueError):
                            break
                        if isinstance(candidate, dict) and candidate.get("protocol") == payload["protocol"] and candidate.get("seq") == seq:
                            reply = candidate
                            break
                    if reply:
                        last_reply = now
                        seen_controller = True
                        if reply["busy"]:
                            self._update(event, "仿真已由另一个 MelodyMap 窗口控制")
                        else:
                            synchronized = True
                            interaction.reading = bool(reply.get("reading_light", False))
                            motion = reply["action"]
                            settled = reply["error_deg"] <= 2 and not reply.get("in_sequence")
                            interaction.observe(reply, settled)
                            executing = motion in ("deliver", "nod", "shake", "reset_toy") and not settled
                            phase = "保持姿态" if settled else "移动中"
                            toy = reply["toy"]
                            if motion == "deliver" and settled:
                                phase = "已送到，保持姿态" if toy["at_owner"] else (reply.get("blocked") or "尚未送进手边区")+"，可重新摆好小车"
                            description = MOTIONS[motion]
                            if interaction.reading and motion == "shake":
                                description = "保持阅读照明，轻轻摇头"
                            if motion == "shake" and interaction.args.get("count") == 2:
                                description += "两次"
                            elif motion == "read" and interaction.action == "shake":
                                description = "摇头结束，继续为笔记本照明"
                            self._update(event, f"{interaction.source}{description} · {phase}", connected=True,
                                         motion=motion, angles=reply["angles"], error_deg=reply["error_deg"],
                                         last_completed=interaction.last_completed, command_token=reply.get("command_token"),
                                         settled=settled, toy=toy, reading_light=reply.get("reading_light", False),
                                         rim_cm=reply["rim_cm"], visible=reply["visible"], fk_error_mm=reply["fk_error_mm"])
                    elif now - last_reply > 0.8:
                        with self.lock:
                            if event.is_set():
                                return
                            if not seen_controller and not launch_attempted and (self.process is None or self.process.poll() is not None) and now - self.last_launch > 5:
                                if not WEBOTS.is_file() or not WORLD.is_file():
                                    raise FileNotFoundError("找不到 Webots 程序或台灯场景文件")
                                # A paused controller still owns its port. Reuse it on resume.
                                with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
                                    try:
                                        probe.bind(ADDRESS)
                                    except OSError:
                                        seen_controller = True
                                if not seen_controller:
                                    self.process = subprocess.Popen([str(WEBOTS), "--mode=realtime", str(WORLD)],
                                        env={**os.environ, "MELODYMAP_LAMP_LINK": "1"})
                                    self.last_launch = now
                                    launch_attempted = True
                        message = ("正在等待 Webots 打开台灯场景…" if now - self.last_launch < 20
                                   else "未收到台灯回报。请在 Webots 点播放；若窗口已关闭，断开后重新连接。")
                        self._update(event, message)
                    event.wait(0.055)
        except OSError as exc:
            self._update(event, f"无法连接台灯：{exc}。关闭联动后可重试。")


lamp_link = LampLink()
