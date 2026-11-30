from __future__ import annotations

import math
import os
import threading
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import torch
from safetensors.torch import load_file
from torch import nn


ROOT = Path(os.environ.get("MELODYMAP_ROOT", r"D:\MelodyMap"))
MODEL_DIR = ROOT / "models" / "audeering-wav2small"
MODEL_FILE = MODEL_DIR / "model.safetensors"
_model: "Wav2Small | None" = None
_model_lock = threading.Lock()


def _round(value: float, digits: int = 4) -> float:
    return round(float(value), digits)


def _prenorm(x: torch.Tensor) -> torch.Tensor:
    x = x - x.mean(1, keepdim=True)
    variance = (x * x).mean(1, keepdim=True)
    return x / torch.sqrt(variance + 1e-7)


class Spectrogram(nn.Module):
    def __init__(self, n_fft: int = 64, n_time: int = 64, hop_length: int = 32) -> None:
        super().__init__()
        out_channels = n_fft // 2 + 1
        self.conv_real = nn.Conv1d(1, out_channels, n_fft, stride=hop_length, bias=False)
        self.conv_imag = nn.Conv1d(1, out_channels, n_fft, stride=hop_length, bias=False)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        values = values[:, None, :]
        real = self.conv_real(values)
        imaginary = self.conv_imag(values)
        return real**2 + imaginary**2


class LogmelFilterBank(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("melW", torch.zeros(33, 26))
        self.register_buffer("amin", torch.tensor([1e-10]))

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        values = torch.matmul(values[:, None, :, :].transpose(2, 3), self.melW)
        values = torch.where(values > self.amin, values, self.amin)
        return 10 * torch.log10(values)


class Conv(nn.Module):
    def __init__(self, channels_in: int, channels_out: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(channels_in, channels_out, 3, stride=1, padding=1, bias=False)
        self.norm = nn.BatchNorm2d(channels_out)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return torch.relu_(self.norm(self.conv(values)))


class Vgg7(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.l1 = Conv(1, 13)
        self.l2 = Conv(13, 13)
        self.l3 = Conv(13, 13)
        self.maxpool_A = nn.MaxPool2d(3, stride=2, padding=1)
        self.l4 = Conv(13, 13)
        self.l5 = Conv(13, 13)
        self.l6 = Conv(13, 13)
        self.l7 = Conv(13, 13)
        self.lin = nn.Conv2d(13, 13, 1)
        self.sof = nn.Conv2d(13, 13, 1)
        self.spectrogram_extractor = Spectrogram()
        self.logmel_extractor = LogmelFilterBank()

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        values = _prenorm(values)
        values = self.spectrogram_extractor(values)
        values = self.logmel_extractor(values)
        values = self.l1(values)
        values = self.l2(values)
        values = self.l3(values)
        values = self.maxpool_A(values)
        values = self.l4(values)
        values = self.l5(values)
        values = self.l6(values)
        values = self.l7(values)
        values = self.lin(values) * self.sof(values).softmax(2)
        values = values.sum(2)
        values = torch.cat([values, torch.bmm(values, values.transpose(1, 2))], 2)
        return values.reshape(-1, 338)


class Wav2Small(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.vgg7 = Vgg7()
        self.adv = nn.Linear(338, 3)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.adv(self.vgg7(values))


def _get_model() -> Wav2Small:
    global _model
    with _model_lock:
        if _model is None:
            if not MODEL_FILE.is_file():
                raise FileNotFoundError(
                    f"Local VAD model is missing: {MODEL_FILE}. "
                    "Install audeering/wav2small under D:\\MelodyMap\\models first."
                )
            candidate = Wav2Small()
            candidate.load_state_dict(load_file(str(MODEL_FILE)), strict=True)
            candidate.eval()
            _model = candidate
    return _model


def _predict(signal: np.ndarray) -> np.ndarray:
    minimum = 16000 // 2
    signal = np.asarray(signal, dtype=np.float32)
    if len(signal) < minimum:
        signal = np.pad(signal, (0, minimum - len(signal)))
    tensor = torch.from_numpy(signal)[None, :]
    model = _get_model()
    with _model_lock, torch.inference_mode():
        output = model(tensor)[0].detach().cpu().numpy()
    return np.clip(output.astype(np.float64), 0.0, 1.0)


def _category_hypotheses(arousal: float, dominance: float, valence: float) -> list[dict[str, Any]]:
    # Prototypes are a transparent UI mapping, not additional model training.
    point = np.asarray([valence * 2 - 1, arousal * 2 - 1, dominance * 2 - 1], dtype=np.float64)
    prototypes = {
        "平静": (0.25, -0.65, 0.05),
        "中性": (0.0, -0.05, 0.0),
        "愉快": (0.70, 0.55, 0.35),
        "悲伤": (-0.70, -0.55, -0.35),
        "愤怒": (-0.65, 0.78, 0.58),
        "恐惧/紧张": (-0.65, 0.75, -0.55),
        "惊讶/高唤醒": (0.12, 0.88, 0.12),
    }
    distances = {
        label: float(np.linalg.norm(point - np.asarray(prototype, dtype=np.float64)))
        for label, prototype in prototypes.items()
    }
    logits = {label: math.exp(-(distance**2) / 0.58) for label, distance in distances.items()}
    total = max(sum(logits.values()), 1e-9)
    ranked = sorted(logits, key=logits.get, reverse=True)
    return [
        {
            "label": label,
            "probability": _round(logits[label] / total, 3),
            "basis": "由 VAD 坐标到情绪原型的解释性距离映射，不是模型直接分类。",
        }
        for label in ranked[:4]
    ]


def analyse_emotion_vad(
    audio: np.ndarray,
    sample_rate: int,
    duration_s: float,
    acoustic_activation_score: float | None = None,
) -> dict[str, Any]:
    signal = librosa.resample(np.asarray(audio, dtype=np.float32), orig_sr=sample_rate, target_sr=16000)
    model_sample_rate = 16000
    window_s = 3.2
    step_s = 1.0
    window_samples = int(window_s * model_sample_rate)
    if duration_s <= window_s:
        starts = [0.0]
    else:
        starts = list(np.arange(0.0, max(duration_s - window_s, 0.0) + 1e-6, step_s))
        final_start = max(0.0, duration_s - window_s)
        if final_start - starts[-1] > 0.35:
            starts.append(final_start)

    timeline: list[dict[str, Any]] = []
    predictions = []
    for start_s in starts:
        start = int(round(start_s * model_sample_rate))
        segment = signal[start : start + window_samples]
        prediction = _predict(segment)
        predictions.append(prediction)
        timeline.append(
            {
                "start_s": _round(start_s, 3),
                "end_s": _round(min(duration_s, start_s + window_s), 3),
                "center_s": _round(min(duration_s, start_s + window_s / 2), 3),
                "arousal": _round(prediction[0]),
                "dominance": _round(prediction[1]),
                "valence": _round(prediction[2]),
            }
        )

    matrix = np.vstack(predictions)
    overall = np.mean(matrix, axis=0)
    temporal_spread = float(np.mean(np.std(matrix, axis=0))) if len(matrix) > 1 else 0.0
    duration_penalty = 1.0 - float(np.clip(duration_s / 8.0, 0.0, 1.0))
    uncertainty = float(np.clip(0.35 + temporal_spread * 1.4 + duration_penalty * 0.20, 0.0, 0.95))
    arousal, dominance, valence = map(float, overall)
    hypotheses = _category_hypotheses(arousal, dominance, valence)
    trend_agreement = None
    if acoustic_activation_score is not None:
        trend_agreement = 1.0 - min(1.0, abs(arousal * 100 - float(acoustic_activation_score)) / 65.0)

    return {
        "version": "0.8",
        "model": "audeering/wav2small",
        "model_path": str(MODEL_DIR),
        "sample_rate": model_sample_rate,
        "window_s": window_s,
        "step_s": step_s,
        "overall": {
            "arousal": _round(arousal),
            "dominance": _round(dominance),
            "valence": _round(valence),
            "arousal_label": "高" if arousal >= 0.67 else "中" if arousal >= 0.38 else "低",
            "dominance_label": "强" if dominance >= 0.67 else "中" if dominance >= 0.38 else "弱",
            "valence_label": "偏积极" if valence >= 0.62 else "中性附近" if valence >= 0.38 else "偏消极",
        },
        "timeline": timeline,
        "category_hypotheses": hypotheses,
        "uncertainty": {
            "score": _round(uncertainty),
            "label": "高" if uncertainty >= 0.66 else "中" if uncertainty >= 0.38 else "低",
            "temporal_spread": _round(temporal_spread),
            "trend_agreement_with_acoustics": _round(trend_agreement, 3) if trend_agreement is not None else None,
            "reasons": [
                "模型训练来源为 MSP-Podcast，中文、家庭房间与当前说话人都可能产生域偏移。",
                "短片段和窗口间变化会提高不确定度。",
                "VAD 表示听感趋势，不是对真实心理状态的测量。",
            ],
        },
        "license": {
            "spdx": "CC-BY-NC-SA-4.0",
            "commercial_use": False,
            "note": "当前权重仅限研究用途；商业版本需向 audEERING 取得许可或用自有合规数据重新训练。",
        },
        "source": {
            "model_card": "https://huggingface.co/audeering/wav2small",
            "paper": "https://arxiv.org/abs/2408.13920",
        },
    }
