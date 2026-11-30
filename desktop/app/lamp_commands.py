"""Recognize a short lamp command in an utterance captured by MelodyMap."""
from collections import deque
import io
import math
import os
from pathlib import Path
import re
import threading
import queue
import time
import wave

import numpy as np
from scipy.signal import resample_poly

COMMANDS = {"点点头": "nod", "摇摇头": "shake", "抬起头": "lift", "回到待机": "rest",
            "我有点沮丧": "deliver", "我有点难过": "deliver", "把小车推给我": "deliver",
            "陪我看书": "read", "陪我看书吧": "read", "陪我读书": "read", "打开阅读灯": "read",
            "摇头": "shake", "摇一下头": "shake", "摇一摇头": "shake", "摇摇头吧": "shake"}
NEGATIONS = ("不要摇头", "别摇头", "不要摇摇头", "不用摇头", "不要陪我看书", "不用陪我看书",
             "别陪我看书", "别推小车", "不要把小车推给我")


class Utterances:
    def __init__(self, rate):
        self.rate = rate
        self.frames = []
        self.silent = 0
        self.lead = deque()
        self.noise = deque()
        self.voiced_samples = 0
        self.jobs = queue.Queue(maxsize=2)

    def feed(self, chunk, rms):
        block = len(chunk)
        self.noise.append(float(rms))
        if len(self.noise) > math.ceil(2.5*self.rate/block):
            self.noise.popleft()
        # Quiet onsets may be far below the threshold used for emotion analysis.
        # Estimate background from the quieter frames and preserve the leading consonant.
        floor = sorted(self.noise)[len(self.noise)//8] if len(self.noise)*block >= self.rate//2 else 0
        threshold = max(.0009, floor*2.6)
        audible = rms >= threshold
        if not self.frames:
            if not audible:
                self.lead.append(chunk)
                if len(self.lead) > math.ceil(.22*self.rate/block):
                    self.lead.popleft()
                return
            self.frames.extend(self.lead)
            self.lead.clear()
        self.silent = 0 if audible else self.silent + block
        self.voiced_samples += block if audible else 0
        self.frames.append(chunk)
        if self.silent >= .48*self.rate or len(self.frames)*block >= 6*self.rate:
            if self.voiced_samples >= .15*self.rate:
                if self.jobs.full():
                    try:
                        self.jobs.get_nowait()
                    except queue.Empty:
                        pass
                self.jobs.put_nowait((time.monotonic(), np.concatenate(self.frames)))
            self.frames.clear()
            self.voiced_samples = 0
            self.silent = 0


def recognizer():
    import clr
    clr.AddReference("System.Speech, Version=4.0.0.0, Culture=neutral, PublicKeyToken=31bf3856ad364e35")
    from System.Globalization import CultureInfo
    from System.Speech.Recognition import Choices, DictationGrammar, Grammar, GrammarBuilder, SpeechRecognitionEngine
    engine = SpeechRecognitionEngine(CultureInfo("zh-CN"))
    words = Choices()
    for word in (*COMMANDS, *NEGATIONS):
        words.Add(word)
    builder = GrammarBuilder()
    builder.Culture = engine.RecognizerInfo.Culture
    builder.Append(words)
    grammar = Grammar(builder)
    grammar.Name = "lamp"
    engine.LoadGrammar(grammar)
    engine.LoadGrammar(DictationGrammar())
    return engine


def recognize(engine, samples, rate):
    from System.IO import MemoryStream
    if rate != 16000:
        gcd = math.gcd(rate, 16000)
        samples = resample_poly(samples, 16000//gcd, rate//gcd)
    # Apply gain to the command copy only. Emotion analysis keeps the original level.
    peak = np.max(np.abs(samples))
    samples = samples * min(12., .85/max(peak, .001))
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", ""))
        wav.writeframes((np.clip(samples, -1, 1)*32767).astype("<i2").tobytes())
    stream = MemoryStream(buffer.getvalue())
    try:
        engine.SetInputToWaveStream(stream)
        result = engine.Recognize()
        if result is None:
            return "", None
        text = str(result.Text).strip()
        word = "".join(text.split()).strip("。，！？、.?!")
        motion = COMMANDS.get(word) if result.Confidence >= .60 else None
        return text, motion
    finally:
        engine.SetInputToNull()
        stream.Dispose()


_model = None
_model_lock = threading.Lock()


def local_model():
    global _model
    with _model_lock:
        if _model is None:
            import sherpa_onnx
            base = Path(os.environ.get("MELODYMAP_ROOT", r"D:\MelodyMap")) / "models" / "sensevoice-small-int8"
            weights, tokens = base/"model.int8.onnx", base/"tokens.txt"
            if not weights.is_file() or not tokens.is_file():
                raise FileNotFoundError("缺少本地 SenseVoice 模型")
            _model = sherpa_onnx.OfflineRecognizer.from_sense_voice(
                model=str(weights), tokens=str(tokens), language="zh", use_itn=True, num_threads=2)
        return _model


def transcribe(model, audio, rate):
    if rate != 16000:
        divisor = math.gcd(16000, rate)
        audio = resample_poly(audio, 16000//divisor, rate//divisor)
    peak = max(float(np.max(np.abs(audio))), .001)
    stream = model.create_stream()
    stream.accept_waveform(16000, np.ascontiguousarray(audio * min(16., .8/peak), dtype=np.float32))
    with _model_lock:
        model.decode_stream(stream)
    text = stream.result.text.strip()
    words = re.sub(r"[\s，。！？、,.!?]+", "", text)
    return text, COMMANDS.get(words)


def listen(utterances, current, publish):
    engine = None
    try:
        try:
            model = local_model()
            backend = "本地 SenseVoice 普通话"
        except (ImportError, OSError, RuntimeError):
            model = None
            engine = recognizer()
            backend = "Windows 中文语音（备用）"
        publish(command_status="可用", command_backend=backend)
        while current():
            try:
                end, audio = utterances.jobs.get(timeout=.25)
            except queue.Empty:
                continue
            if time.monotonic()-end > 4:
                publish(command_feedback="这句等待识别超时，请再说一次。")
                continue
            text, motion = transcribe(model, audio, utterances.rate) if model is not None else recognize(engine, audio, utterances.rate)
            elapsed = time.monotonic()-end
            if elapsed >= 5:
                publish(command_feedback="这句识别超时，请再说一次。")
            elif motion:
                publish(lamp_command={"text": text, "motion": motion, "time": time.time()},
                        command_feedback=f"已识别口令「{text}」")
            else:
                if text.strip("。，！？、.?! ") in NEGATIONS:
                    feedback = f"听到「{text}」，已跳过这条动作口令。"
                else:
                    if text:
                        feedback = f"识别文字「{text}」 · 未匹配台灯口令"
                    else:
                        level = round(20*math.log10(max(.000001, float(np.sqrt(np.mean(audio**2))))))
                        feedback = f"未识别出文字 · 本段平均 {level} dBFS。请确认当前输入，说一句完整的话。" 
                publish(command_feedback=feedback)
    except Exception as exc:
        publish(command_status=f"中文口令不可用：{exc}")
    finally:
        if engine is not None:
            engine.Dispose()
