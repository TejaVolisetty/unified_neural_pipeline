# pipeline/separation.py
"""
Stub wrapper for MossFormer2 separation. Exposes `separate` which returns
a list of separated tracks (numpy arrays).
"""

import numpy as np
from typing import List

class Separator:
    def __init__(self, device='cuda'):
        self.device = device
        # load mossformer2 weights and model here

    def separate(self, mixture_audio, sr, n_sources=2) -> List[np.ndarray]:
        # Placeholder: naive copy for now; replace with MossFormer2 inference
        # For demo: return mixture and a slightly attenuated copy as 'other'
        return [mixture_audio, 0.6 * mixture_audio]
