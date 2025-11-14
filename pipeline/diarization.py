# pipeline/diarization.py
"""
Diarization using pyannote - voice activity detection, segmentation, overlap handling.
This module will produce speaker segments with labels and times.
"""

from pyannote.audio import Pipeline
from typing import List, Dict

class Diarizer:
    def __init__(self, device='cuda', pipeline_model="pyannote/speaker-diarization"):
        # Using pyannote prebuilt pipeline; requires huggingface token in env if private
        self.pipeline = Pipeline.from_pretrained(pipeline_model, use_auth_token=False)  # if public
    def diarize(self, audio_path: str) -> List[Dict]:
        diarization = self.pipeline(audio_path)
        segments = []
        for turn, _, speaker in diarization.itertracks(yield_label=True):
            segments.append({
                "speaker": speaker,
                "start": float(turn.start),
                "end": float(turn.end)
            })
        return segments
