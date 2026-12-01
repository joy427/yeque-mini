"""Recognize a short lamp command in an utterance captured by MelodyMap."""
from collections import deque
import io
import math
import os
from pathlib import Path
import threading
import queue
import sqlite3
import time
import wave

import numpy as np
from scipy.signal import resample_poly

from lamp_intents import COMMANDS, NEGATIONS, PREFIX, command_words, personal_need
from lamp_semantics import interpret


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
        words.Add("小页雀" + word)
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
        if result.Confidence < .60:
            return "", None
        text = str(result.Text).strip()
        word = command_words(text)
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
    return text, COMMANDS.get(command_words(text))


def speak_question(text):
    import clr
    clr.AddReference("System.Speech, Version=4.0.0.0, Culture=neutral, PublicKeyToken=31bf3856ad364e35")
    from System.Speech.Synthesis import SpeechSynthesizer
    synth = SpeechSynthesizer()
    try:
        for voice in synth.GetInstalledVoices():
            if voice.VoiceInfo.Culture.Name == "zh-CN":
                synth.SelectVoice(voice.VoiceInfo.Name)
                break
        synth.Speak(text)
    finally:
        synth.Dispose()


def listen(utterances, current, publish, commit_if_current=None):
    from lamp_link import lamp_link
    import preference_memory as memory
    pending = queue.Queue(maxsize=1)
    gate = threading.Lock()
    latest = 0
    def memory_fields():
        saved = memory.facts()
        return {"saved_preferences": saved}

    def semantic_worker():
        while current():
            try:
                turn, text = pending.get(timeout=.25)
            except queue.Empty:
                continue
            try:
                desk = lamp_link.snapshot()
                proposal = memory.plan(text, memory.facts())
                if not proposal:
                    args, message, ask = interpret(text, desk)
            except Exception:
                proposal = None
                args, message, ask = None, "本地模型或偏好文件不可用，未更改记忆。", False
            with gate:
                if turn != latest or not current():
                    continue
                if time.monotonic()-turn >= (25 if proposal else 5):
                    publish(command_feedback="这句理解超时，请再说一次。")
                    continue
                if proposal:
                    def commit():
                        try:
                            feedback, motion, quiet = memory.apply(proposal, text, lamp_link.snapshot())
                            changes = memory_fields()
                            if quiet is not None:
                                changes["quiet_session"] = quiet
                            if motion:
                                changes["lamp_command"] = dict(motion, text=text, time=time.time())
                            publish(command_feedback=f"听到「{text}」 · {feedback}", **changes)
                        except (OSError, sqlite3.Error):
                            publish(command_feedback="读写本地偏好失败，请检查 D 盘。")
                    if commit_if_current:
                        commit_if_current(commit)
                    else:
                        commit()
                    continue
                changes = {"command_feedback": f"听到「{text}」 · {message}"}
                if args:
                    changes["lamp_command"] = dict(args, text=text, time=time.time())
                    changes["quiet_session"] = False
                publish(**changes)
            if ask:
                try:
                    reading = memory.facts().get("reading", {})
                    if not (reading.get("behavior") == "quiet" and lamp_link.snapshot().get("reading_light")):
                        speak_question(message)
                except Exception:
                    pass  # The same question is already visible in the live panel.
    threading.Thread(target=semantic_worker, name="yeque-intents", daemon=True).start()
    engine = None
    try:
        try:
            model = local_model()
            backend = "本地 SenseVoice 普通话"
        except (ImportError, OSError, RuntimeError):
            model = None
            engine = recognizer()
            backend = "Windows 中文语音（备用）"
        publish(command_status="可用", command_backend=backend, **memory_fields())
        prefix, prefix_end = "", 0
        while current():
            try:
                end, audio = utterances.jobs.get(timeout=.25)
            except queue.Empty:
                continue
            if time.monotonic()-end > 4:
                publish(command_feedback="这句等待识别超时，请再说一次。")
                continue
            text, motion = transcribe(model, audio, utterances.rate) if model is not None else recognize(engine, audio, utterances.rate)
            words = command_words(text)
            if words:
                with gate:
                    latest = end
            if prefix and end-prefix_end > 3.5:
                prefix = ""
            if not words and prefix:
                continue
            if PREFIX.fullmatch(words):
                prefix, prefix_end = words, end
                publish(command_feedback=f"只听到「{text}」，请继续说或再说一遍。",
                        incomplete_until=time.time()+3.5)
                continue
            if prefix and words and not motion and personal_need(prefix + words):
                text = prefix + words
                motion = COMMANDS.get(text)
            prefix = ""
            elapsed = time.monotonic()-end
            if elapsed >= 5:
                publish(command_feedback="这句识别超时，请再说一次。")
            elif motion and personal_need(command_words(text)) != "deliver":
                publish(lamp_command={"text": text, "motion": motion, "time": time.time()},
                        quiet_session=False, command_feedback=f"已识别口令「{text}」")
            else:
                if command_words(text) in NEGATIONS:
                    feedback = f"听到「{text}」，已跳过这条动作口令。"
                else:
                    if text:
                        try:
                            pending.get_nowait()
                        except queue.Empty:
                            pass
                        pending.put_nowait((end, text))
                        continue
                    else:
                        level = round(20*math.log10(max(.000001, float(np.sqrt(np.mean(audio**2))))))
                        feedback = f"未识别出文字 · 本段平均 {level} dBFS。请确认当前输入，说一句完整的话。" 
                publish(command_feedback=feedback)
    except Exception as exc:
        publish(command_status=f"中文口令不可用：{exc}")
    finally:
        if engine is not None:
            engine.Dispose()
