# pipeline/postprocess.py
"""
Punctuation restoration & simple JSON formatter.
CT-Transformer or any seq2seq punctuation model can be plugged here.
"""

from typing import List, Dict

class PostProcessor:
    def __init__(self):
        # load punctuation restoration model here (CT-Transformer)
        pass

    def restore_punctuation(self, text:str) -> str:
        # placeholder: identity
        # Replace with model that restores punctuation/casing
        return text

    def format_json(self, segments: List[Dict]) -> List[Dict]:
        # ensure numeric types and required fields
        out = []
        for s in segments:
            out.append({
                "speaker": s.get("speaker", "Unknown"),
                "start": round(float(s.get("start", 0.0)), 2),
                "end": round(float(s.get("end", 0.0)), 2),
                "text": s.get("text", ""),
                "confidence": round(float(s.get("confidence", 0.0)), 2)
            })
        return out
