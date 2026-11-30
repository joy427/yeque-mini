"""Emit the capture pipe protocol with a WAV gated by a test-controlled marker."""
import json
from pathlib import Path
import sys
import time

import numpy as np
import soundfile as sf

audio, rate = sf.read(sys.argv[1], dtype="float32")
gate = Path(sys.argv[2])
size = rate // 20
sys.stdout.buffer.write(json.dumps({"sample_rate": rate, "block": size,
    "device": {"index": 0, "name": "fixture"}}).encode() + b"\n")
offset = 0
while True:
    block = np.zeros(size, np.float32)
    if gate.exists():
        if offset + size > len(audio):
            offset = 0
        block = audio[offset:offset + size]
        offset += size
        onset = gate.with_suffix(".onset")
        if np.sqrt(np.mean(block ** 2)) > 10 ** (-43 / 20) and not onset.exists():
            onset.write_text(str(time.monotonic()), encoding="ascii")
    sys.stdout.buffer.write(block.tobytes())
    sys.stdout.buffer.flush()
    time.sleep(size / rate)
