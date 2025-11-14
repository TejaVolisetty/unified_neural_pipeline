# pipeline/denoise.py
"""
Stub for UVR-MDX-Net denoising wrapper.
Replace with real UVR model inference.
"""

import numpy as np
from .audio_utils import write_wav

class Denoiser:
    def __init__(self, device='cuda'):
        self.device = device
        # load UVR model here (placeholder)
    def enhance(self, audio, sr):
        # placeholder: identity (no-op)
        # Insert UVR-MDX-Net inference here and return enhanced audio
        return audio
    def save(self, audio, sr, path):
        write_wav(path, audio, sr)
