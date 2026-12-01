"""Recognize a short lamp command in an utterance captured by MelodyMap."""
from collections import deque
from functools import lru_cache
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

from lamp_intents import COMMANDS, NEGATIONS, PREFIX, command_words, conditional_parts, personal_need
from lamp_semantics import REPORT, interpret
from preference_dialogue import CANCEL, EXCLUDED, SlotQuestion, action_id, missing_slot, slots


class Utterances:
    def __init__(self, rate):
        self.rate = rate
        self.frames = []
        self.silent = 0
        self.lead = deque()
        self.noise = deque()
        self.voiced_samples = 0
        self.samples = 0
        self.release = None
        self.overlong = False
        self.onset = None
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
        audible = rms >= (self.release if self.frames and self.release is not None else threshold)
        if self.overlong:
            self.silent = 0 if rms >= threshold else self.silent + block
            if self.silent >= .9*self.rate:
                self.silent = 0
                self.overlong = False
            return
        if not self.frames:
            if not audible:
                self.lead.append(chunk)
                if len(self.lead) > math.ceil(.22*self.rate/block):
                    self.lead.popleft()
                return
            self.frames.extend(self.lead)
            self.onset = time.monotonic() - block/self.rate
            self.samples = sum(map(len, self.lead))
            self.lead.clear()
            # Do not let the speaker's own loud vowels raise the cutoff for the tail.
            self.release = max(.00065, threshold * .72) if len(self.noise)*block >= self.rate//2 else None
        self.silent = 0 if audible else self.silent + block
        self.voiced_samples += block if audible else 0
        self.frames.append(chunk)
        self.samples += block
        if self.silent >= .9*self.rate or self.samples >= 12*self.rate:
            self.overlong = self.silent < .9*self.rate and self.samples >= 12*self.rate
            if self.voiced_samples >= .15*self.rate:
                if self.jobs.full():
                    try:
                        self.jobs.get_nowait()
                    except queue.Empty:
                        pass
                self.jobs.put_nowait((time.monotonic(), None if self.overlong else np.concatenate(self.frames)))
            self.frames.clear()
            self.onset = None
            self.samples = 0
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


@lru_cache(maxsize=1)
def verification_model():
    import sherpa_onnx
    base = Path(os.environ.get("MELODYMAP_ROOT", r"D:\MelodyMap")) / "models/paraformer-zh-int8"
    weights, tokens = base / "model.int8.onnx", base / "tokens.txt"
    if weights.is_file() and tokens.is_file():
        return sherpa_onnx.OfflineRecognizer.from_paraformer(
            paraformer=str(weights), tokens=str(tokens), num_threads=2)
    return None


def review_condition(text, second, saved):
    import preference_memory as memory
    primary = memory.plan(text, saved) or memory.Tool("clarify")
    if primary.op != "remember" or second is None:
        return primary
    if not conditional_parts(second):
        return memory.Tool("clarify")
    def normalized(words):
        return command_words(words).replace("地时候", "的时候").replace("得时候", "的时候")
    if normalized(text) == normalized(second):
        return primary
    alternate = memory.plan(second, saved)
    return primary if alternate == primary else memory.Tool("clarify")


def speak_question(text, current=None):
    import clr
    clr.AddReference("System.Speech, Version=4.0.0.0, Culture=neutral, PublicKeyToken=31bf3856ad364e35")
    from System.Speech.Synthesis import SpeechSynthesizer
    synth = SpeechSynthesizer()
    try:
        for voice in synth.GetInstalledVoices():
            if voice.VoiceInfo.Culture.Name == "zh-CN":
                synth.SelectVoice(voice.VoiceInfo.Name)
                break
        if current is None:
            synth.Speak(text)
        elif current():
            prompt = synth.SpeakAsync(text)
            while not prompt.IsCompleted:
                if not current():
                    synth.SpeakAsyncCancelAll()
                    break
                time.sleep(.05)
    finally:
        synth.Dispose()


def second_transcript(audio, rate):
    try:
        verifier = verification_model()
        return transcribe(verifier, audio, rate)[0] if verifier is not None else None
    except (ImportError, OSError, RuntimeError):
        return ""


class PreferenceTurns:
    """Session-local audio for a resumable turn and text for one pending question."""
    def __init__(self, utterances, current, publish, decode, can_speak):
        self.input = utterances
        self.current = current
        self.publish = publish
        self.decode = decode
        self.can_speak = can_speak
        self.fragment = None
        self.question = None
        self.context = {}
        self.deadline = 0

    def clear(self):
        self.fragment = self.question = None
        self.context = {}
        self.deadline = 0

    def feedback(self, message, seconds=0):
        self.publish(command_feedback=message, condition_review={**self.context, "result": message},
                     incomplete_until=time.time()+seconds)

    def ask(self, question):
        self.question = question
        self.deadline = time.monotonic() + 20
        self.feedback(question.prompt + "　也可以说“取消”。", 20)

        def announce():
            try:
                if self.can_speak():
                    speak_question(question.prompt, lambda: self.current() and self.question is question)
            except Exception:
                pass  # The same question remains visible when no speaker is available.
        threading.Thread(target=announce, name="yeque-clarification", daemon=True).start()

    def tick(self):
        if not self.deadline or time.monotonic() < self.deadline:
            return
        onset = self.input.onset
        if onset is not None and onset <= self.deadline:
            return  # The user resumed in time and is still finishing the answer.
        if self.fragment:
            self.fragment = None
            question = missing_slot(self.context["primary"], self.context["second"])
            self.ask(question or SlotQuestion("both", ""))
            return
        else:
            self.feedback("这条偏好没有补全，已结束等待。")
        self.clear()

    def prepare(self, text, audio, end):
        words = command_words(text)
        if (self.fragment or self.question) and CANCEL.fullmatch(words):
            self.feedback("已取消这条未完成的偏好。")
            self.clear()
            return None
        is_condition = conditional_parts(text) is not None
        if not (self.question or self.fragment or is_condition):
            return text, None, False, None
        if not words:
            return None
        rate = self.input.rate
        start = end - len(audio)/rate
        second = second_transcript(audio, rate)
        if not self.current():
            return None
        if self.fragment:
            first_end, earlier = self.fragment
            gap = start - first_end
            # The first clip includes 900 ms trailing silence, the next includes pre-roll.
            # Place both recordings on their original timeline, without duplicating silence.
            offset = max(0, len(earlier) + round(gap*rate))
            action = slots(text)[1]
            verified_action = action if second and action == slots(second)[1] else None
            tail = bool(action or (second and slots(second)[1]))
            explicit_new = words.startswith(("现在", "这次", "马上", "取消", "回到待机"))
            if start <= self.deadline and tail and not explicit_new and not is_condition and offset+len(audio) <= 12*rate:
                joined = np.zeros(max(len(earlier), offset+len(audio)), dtype=np.float32)
                joined[:len(earlier)] = earlier
                joined[offset:offset+len(audio)] = audio
                text = self.decode(joined)
                second = second_transcript(joined, rate)
                audio = joined
                self.clear()
                # A reopened fragment must never turn into a standalone command.
                if not conditional_parts(text):
                    self.context = {"primary": text, "second": second}
                    self.ask(SlotQuestion("condition", verified_action) if verified_action else SlotQuestion("both", ""))
                    return None
                is_condition = True
            elif not is_condition and not explicit_new and tail:
                question = missing_slot(self.context["primary"], self.context["second"])
                self.fragment = None
                self.question = question or SlotQuestion("both", "")
                self.deadline = first_end + 20
            else:
                self.clear()
        if self.question:
            question = self.question
            if start <= self.deadline:
                if question.missing == "both" and not is_condition:
                    action = action_id(words)
                    if action and second and action_id(command_words(second)) == action:
                        self.context = {"primary": text, "second": second}
                        self.ask(SlotQuestion("condition", action))
                        return None
                complete = question.complete(text, second)
                if complete:
                    evidence = {"earlier": self.context["primary"], "earlier_second": self.context["second"],
                                "primary": text, "second": second}
                    self.clear()
                    return complete, complete, True, evidence
                full_request = conditional_parts(text)
                if not (full_request and full_request[1]):
                    switch_command = (words == "回到待机" or
                                      (question.missing == "condition" and words in COMMANDS
                                       and not personal_need(words) and action_id(words) != question.known))
                    if not switch_command:
                        self.feedback("这句还没有补全偏好。" + question.prompt, max(0, self.deadline-time.monotonic()))
                        return None
            self.clear()
        if not is_condition:
            return text, None, False, None
        self.context = {"primary": text, "second": second}
        if not conditional_parts(text)[1] and not slots(text)[1] and not (
                REPORT.search(text) or EXCLUDED.search(command_words(text))):
            self.fragment = end, audio
            self.deadline = end + 1.15  # ~2 seconds from the last voiced frame
            self.feedback("听到了前半句，可以接着说。", 3)
            return None
        question = missing_slot(text, second)
        if question:
            self.ask(question)
            return None
        self.clear()
        return text, second, True, None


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
                turn, text, check, second, evidence = pending.get(timeout=.25)
            except queue.Empty:
                continue
            try:
                desk = lamp_link.snapshot()
                saved = memory.facts()
                proposal = review_condition(text, second, saved) if check else memory.plan(text, saved)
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
                            if check:
                                sources = evidence or {"primary": text, "second": second}
                                changes["condition_review"] = {**sources, "result": feedback}
                            line = feedback if evidence else f"听到「{text}」 · {feedback}"
                            publish(command_feedback=line, **changes)
                        except (OSError, sqlite3.Error):
                            publish(command_feedback="读写本地偏好失败，请检查 D 盘。")
                    if commit_if_current:
                        commit_if_current(commit)
                    else:
                        commit()
                    continue
                changes = {"command_feedback": f"听到「{text}」 · {message}"}
                if not check:
                    changes["tone_reviewed_until"] = time.time() - (time.monotonic() - turn)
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
        def decode(audio):
            if model is not None:
                return transcribe(model, audio, utterances.rate)
            return recognize(engine, audio, utterances.rate)
        def can_speak():
            reading = memory.facts().get("reading", {})
            return not (reading.get("behavior") == "quiet" and lamp_link.snapshot().get("reading_light"))
        turns = PreferenceTurns(utterances, current, publish, lambda audio: decode(audio)[0], can_speak)
        while current():
            try:
                end, audio = utterances.jobs.get(timeout=.25)
            except queue.Empty:
                turns.tick()
                continue
            if time.monotonic()-end > 4:
                publish(command_feedback="这句等待识别超时，请再说一次。")
                continue
            if audio is None:
                with gate:
                    latest = end
                prefix = ""
                turns.clear()
                publish(command_feedback="这段连续声音超过 12 秒，请停顿后单独说一句条件和动作。")
                continue
            text, motion = decode(audio)
            words = command_words(text)
            if words:
                with gate:
                    latest = end
            if prefix and end-prefix_end > 3.5:
                prefix = ""
            if not words and prefix:
                continue
            prepared = turns.prepare(text, audio, end)
            if not current():
                return
            if prepared is None:
                prefix = ""
                continue
            text, second, check, evidence = prepared
            words = command_words(text)
            if check:
                motion, prefix = None, ""
                publish(command_feedback="正在核对条件和动作。", incomplete_until=time.time()+5)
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
            if elapsed >= (25 if check else 5):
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
                        pending.put_nowait((end, text, check, second, evidence))
                        continue
                    else:
                        level = round(20*math.log10(max(.000001, float(np.sqrt(np.mean(audio**2))))))
                        publish(tone_reviewed_until=time.time() - elapsed)
                        feedback = f"未识别出文字 · 本段平均 {level} dBFS。请确认当前输入，说一句完整的话。" 
                publish(command_feedback=feedback)
    except Exception as exc:
        publish(command_status=f"中文口令不可用：{exc}")
    finally:
        if engine is not None:
            engine.Dispose()
