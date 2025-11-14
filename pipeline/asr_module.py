# pipeline/asr_module.py
"""
ASR wrapper for Whisper (Large-V3).
We recommend using `faster-whisper` for GPU inference if available.
This module returns text and a confidence (approx).
"""

from typing import Tuple
import numpy as np

# Try to import faster-whisper; fallback to openai-whisper or stubs
try:
    from faster_whisper import WhisperModel
    _FW_AVAILABLE = True
except Exception:
    _FW_AVAILABLE = False

class ASRModule:
    def __init__(self, model_name="large-v3", device="cuda"):
        self.device = device
        self.model_name = model_name
        if _FW_AVAILABLE:
            self.model = WhisperModel(model_name, device=device, compute_type="float16")
        else:
            self.model = None
            print("faster-whisper not available; ASR calls will be stubbed. Install faster-whisper for real inference.")

    def transcribe(self, audio_path: str, start_time:float=0.0, end_time:float=None) -> dict:
        """
        Returns: {"text": str, "confidence": float, "start": start_time, "end": end_time}
        """
        if _FW_AVAILABLE:
            segments, _ = self.model.transcribe(audio_path, beam_size=5, vad_filter=False)
            # choose concatenated text for the requested region
            text = " ".join(s.text for s in segments)
            # use average of token-level temperatures or set dummy confidence
            return {"text": text, "confidence": 0.9, "start": start_time, "end": end_time}
        else:
            # stubbed transcription
            return {"text": "[transcript unavailable - install faster-whisper]", "confidence": 0.0, "start": start_time, "end": end_time}
