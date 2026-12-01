"""Local microphone capture and rolling speech-emotion inference for MelodyMap."""

from __future__ import annotations

import json
import ctypes
import math
from pathlib import Path
import subprocess
import sys
import threading
import time
from collections import deque
from typing import Any

import numpy as np
from scipy.signal import resample_poly

from emotion_vad import analyse_emotion_vad, _category_hypotheses
from lamp_commands import Utterances, listen
from speech_prosody import analyse_speech_prosody


def windows_default_endpoint():
    # WinMM preferred capture device ID, then its stable Core Audio endpoint ID.
    wave_message = ctypes.windll.winmm.waveInMessage
    device, flags = ctypes.c_uint(), ctypes.c_uint()
    if wave_message(ctypes.c_void_p(-1), 0x2015, ctypes.byref(device), ctypes.byref(flags)):
        return None
    endpoint = ctypes.create_unicode_buffer(512)
    if wave_message(ctypes.c_void_p(device.value), 0x0811, endpoint, ctypes.sizeof(endpoint)):
        return None
    return endpoint.value


class LiveEmotionEngine:
    """Captures the default microphone locally and retains only a short RAM buffer."""

    WINDOW_SECONDS = 3.2
    FIRST_WINDOW_SECONDS = 1.6
    BUFFER_SECONDS = 6.0
    INFERENCE_INTERVAL_SECONDS = 0.70
    SPEECH_THRESHOLD_DBFS = -43.0
    EMA_WEIGHT = 0.34

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._chunks: deque[np.ndarray] = deque()
        self._sample_count = 0
        self._sample_rate = 0
        self._callback_count = 0
        self._last_callback_at: float | None = None
        self._stream_warning: str | None = None
        self._capture: subprocess.Popen | None = None
        self._worker: threading.Thread | None = None
        self._active = False
        self._wake = threading.Event()
        self._ema: dict[str, float] | None = None
        self._state: dict[str, Any] = self._empty_state()

    @staticmethod
    def _empty_state() -> dict[str, Any]:
        return {
            "active": False,
            "status": "idle",
            "message": "点击“开始实时聆听”以使用默认麦克风。",
            "sample_rate": None,
            "device": None,
            "captured_seconds": 0.0,
            "receiving_audio": False,
            "stream_warning": None,
            "level_dbfs": None,
            "speaking": False,
            "phrase_started": 0.0,
            "sound_at": 0.0,
            "tone_reviewed_until": 0.0,
            "lamp_command": None,
            "window_seconds": LiveEmotionEngine.WINDOW_SECONDS,
            "updated_at": None,
            "vad": None,
            "acoustic": None,
            "history": [],
            "error": None,
            "storage": "音频仅在本机内存处理。语气分析使用最近 6 秒，语音转写单句最长 12 秒。",
        }

    def input_devices(self) -> list[dict[str, Any]]:
        # PortAudio caches its device list when loaded. A fresh process sees hot-plugged inputs.
        result = subprocess.run([sys.executable, str(Path(__file__).with_name("audio_input.py")), "list"],
                                capture_output=True, timeout=8, check=True,
                                creationflags=subprocess.CREATE_NO_WINDOW)
        return json.loads(result.stdout)

    @staticmethod
    def _open_capture(device_index):
        args = [sys.executable, str(Path(__file__).with_name("audio_input.py")), "capture"]
        if device_index is not None:
            args.append(str(device_index))
        return subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                creationflags=subprocess.CREATE_NO_WINDOW)

    def start(self, device_index: int | str | None = None) -> dict[str, Any]:
        with self._lock:
            if self._active:
                return self.snapshot()
            self._state = self._empty_state()
            try:
                capture = self._open_capture(device_index)
            except OSError as exc:
                self._state.update(status="error", message="无法启动麦克风。", error=str(exc))
                return self.snapshot()
            self._capture = capture
            self._active = True
            self._worker = None
            self._chunks.clear()
            self._sample_count = self._callback_count = self._sample_rate = 0
            self._last_callback_at = self._stream_warning = self._ema = None
            self._wake.clear()
            self._state.update(active=True, status="starting", message="正在打开麦克风，可随时停止。")
            auto = device_index is None
            baseline = windows_default_endpoint() if auto else None
            threading.Thread(target=self._read_capture, args=(capture, baseline), daemon=True).start()
            if auto:
                threading.Thread(target=self._watch_default, args=(capture, baseline), daemon=True).start()
            return self.snapshot()

    def _watch_default(self, capture, baseline):
        while True:
            time.sleep(1)
            with self._lock:
                if self._capture is not capture:
                    return
            endpoint = windows_default_endpoint()
            if endpoint and endpoint != baseline:
                with self._lock:
                    if self._capture is capture:
                        self.stop()
                        self.start()
                return

    def _read_capture(self, capture, baseline):
        try:
            with capture.stdout as pipe:
                header = json.loads(pipe.readline())
                if "error" in header:
                    raise RuntimeError(header["error"])
                with self._lock:
                    if capture is not self._capture:
                        return
                    self._sample_rate = header["sample_rate"]
                    self._state.update(status="listening", sample_rate=self._sample_rate,
                                       device=header["device"], message="麦克风已打开，正在等待声音。")
                    self._worker = threading.Thread(target=self._run, name="melodymap-live-emotion", daemon=True)
                    self._worker.start()
                size = header["block"] * 4
                utterances = Utterances(header["sample_rate"])
                def current():
                    return self._capture is capture
                def publish(**changes):
                    with self._lock:
                        if current():
                            self._state.update(changes)
                def commit_if_current(operation):
                    with self._lock:
                        if current():
                            operation()
                threading.Thread(target=listen, args=(utterances, current, publish, commit_if_current),
                                 name="melodymap-commands", daemon=False).start()
                audible_blocks = 0
                while True:
                    block = pipe.read(size)
                    if len(block) != size:
                        raise RuntimeError("麦克风输入已中断，请检查设备后重新开始。")
                    chunk = np.frombuffer(block, dtype=np.float32)
                    rms = np.sqrt(np.mean(np.square(chunk)))
                    audible = rms >= 10 ** (self.SPEECH_THRESHOLD_DBFS / 20)
                    utterances.feed(chunk, rms)
                    audible_blocks = audible_blocks + 1 if audible else 0
                    with self._lock:
                        if capture is not self._capture:
                            return
                        self._callback_count += 1
                        self._last_callback_at = time.monotonic()
                        if audible_blocks >= 2:
                            stamp = time.time()
                            if stamp - self._state["sound_at"] > 1.2:
                                self._state["phrase_started"] = stamp - 2 * len(chunk) / self._sample_rate
                                self._ema = None
                            self._state["sound_at"] = stamp
                        self._chunks.append(chunk)
                        self._sample_count += len(chunk)
                        maximum = int(self.BUFFER_SECONDS * self._sample_rate)
                        while self._sample_count > maximum:
                            self._sample_count -= len(self._chunks.popleft())
                    self._wake.set()
        except Exception as exc:
            with self._lock:
                if capture is self._capture:
                    self.stop()
                    endpoint = windows_default_endpoint() if baseline else None
                    if endpoint and endpoint != baseline:
                        self.start()
                    else:
                        self._state.update(status="error", message="麦克风不可用，请检查 Windows 输入设备。", error=str(exc))

    def stop(self) -> dict[str, Any]:
        with self._lock:
            capture = self._capture
            if capture is not None:
                # Terminating this one capture process also releases a driver blocked in open/read.
                if capture.poll() is None:
                    capture.kill()
                capture.wait(timeout=2)
            self._capture = None
            self._active = False
            self._worker = None
            self._wake.set()
            self._chunks.clear()
            self._sample_count = 0
            previous = self._state
            self._state = self._empty_state()
            self._state.update(status="stopped", vad=previous.get("vad"), acoustic=previous.get("acoustic"),
                               message="录制已停止，麦克风已释放。", history=previous.get("history", [])[-20:])
            return self.snapshot()

    def shutdown(self) -> None:
        self.stop()

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            result = dict(self._state)
            result["history"] = [dict(point) for point in self._state.get("history", [])]
            if isinstance(result.get("vad"), dict):
                result["vad"] = dict(result["vad"])
            if isinstance(result.get("acoustic"), dict):
                result["acoustic"] = dict(result["acoustic"])
            return result

    def _current_audio(self) -> np.ndarray:
        with self._lock:
            if not self._chunks:
                return np.zeros(0, dtype=np.float32)
            audio = np.concatenate(list(self._chunks)).astype(np.float32, copy=False)
            maximum = int(self.BUFFER_SECONDS * self._sample_rate)
            return audio[-maximum:]

    def _run(self) -> None:
        last_inference = 0.0
        while True:
            self._wake.wait(timeout=0.15)
            self._wake.clear()
            with self._lock:
                if not self._active or threading.current_thread() is not self._worker:
                    return
                sample_rate = self._sample_rate
            audio = self._current_audio()
            if not len(audio) or not sample_rate:
                continue
            meter_samples = max(1, int(min(0.2, len(audio) / sample_rate) * sample_rate))
            rms = float(np.sqrt(np.mean(np.square(audio[-meter_samples:], dtype=np.float32))))
            level = 20.0 * math.log10(max(rms, 1e-8))
            speaking = level >= self.SPEECH_THRESHOLD_DBFS
            now = time.monotonic()
            with self._lock:
                if not self._active or threading.current_thread() is not self._worker:
                    return
                captured_seconds = round(self._sample_count / sample_rate, 2)
                receiving_audio = self._callback_count > 0 and self._last_callback_at is not None and time.monotonic() - self._last_callback_at < 1.0
                self._state.update(
                    {
                        "level_dbfs": round(level, 1),
                        "speaking": speaking,
                        "updated_at": round(time.time(), 3),
                        "status": "speaking" if speaking else "listening",
                        "message": "正在分析最近 3.2 秒的语气。" if speaking else "已接收到麦克风信号；请连续说话以开始分析。",
                        "captured_seconds": captured_seconds,
                        "receiving_audio": receiving_audio,
                        "stream_warning": self._stream_warning,
                    }
                )
                phrase = self._state["phrase_started"]
                phrase_age = time.time() - phrase
            if not phrase or not receiving_audio or not speaking or phrase_age < self.FIRST_WINDOW_SECONDS or now - last_inference < self.INFERENCE_INTERVAL_SECONDS:
                continue
            last_inference = now
            length = int(min(phrase_age, self.WINDOW_SECONDS) * sample_rate)
            self._infer(audio[-length:], sample_rate, phrase)

    def _infer(self, audio: np.ndarray, sample_rate: int, phrase: float) -> None:
        try:
            duration = len(audio) / sample_rate
            if sample_rate != 16000:
                divisor = math.gcd(sample_rate, 16000)
                audio = resample_poly(audio, 16000 // divisor, sample_rate // divisor)
            prosody = analyse_speech_prosody(audio, 16000, duration)
            emotion = analyse_emotion_vad(
                audio,
                16000,
                duration,
                acoustic_activation_score=prosody["activation"]["score"],
            )
            raw = emotion["overall"]
            values = {"valence": float(raw["valence"]), "arousal": float(raw["arousal"]), "dominance": float(raw["dominance"])}
            with self._lock:
                if not self._active or threading.current_thread() is not self._worker:
                    return
                if phrase != self._state["phrase_started"]:
                    return
                if self._ema is None:
                    self._ema = values
                else:
                    self._ema = {key: self.EMA_WEIGHT * values[key] + (1.0 - self.EMA_WEIGHT) * self._ema[key] for key in values}
                point = {
                    "phrase_started": phrase,
                    "time": round(time.time(), 3),
                    **{key: round(value, 4) for key, value in self._ema.items()},
                    "activation": int(prosody["activation"]["score"]),
                    "confidence": float(prosody["metrics"]["extraction_confidence"]),
                }
                history = [*self._state.get("history", []), point][-40:]
                self._state.update(
                    {
                        "status": "speaking",
                        "message": "实时语气结果已更新。",
                        "vad": {
                            **{key: round(value, 4) for key, value in self._ema.items()},
                            "uncertainty": emotion["uncertainty"],
                            "hypotheses": _category_hypotheses(**self._ema),
                        },
                        "reading_blocked": None,
                        "acoustic": {
                            "activation": prosody["activation"],
                            "metrics": prosody["metrics"],
                            "emphasis_events": prosody["emphasis_events"],
                        },
                        "history": history,
                        "error": None,
                        "updated_at": round(time.time(), 3),
                    }
                )
        except ValueError as exc:
            with self._lock:
                if threading.current_thread() is not self._worker or phrase != self._state["phrase_started"]:
                    return
                self._state["reading_blocked"] = str(exc)
                self._state["message"] = str(exc)
        except Exception as exc:
            with self._lock:
                if threading.current_thread() is not self._worker or phrase != self._state["phrase_started"]:
                    return
                self._state.update({"status": "error", "message": "实时分析暂时失败。", "error": str(exc)})


live_engine = LiveEmotionEngine()
