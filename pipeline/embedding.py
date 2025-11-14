# pipeline/embedding.py
"""
Embedder for target speaker using ERes2NetV2-Large or similar.
Provides `get_embedding` and `score_similarity`.
"""

import numpy as np

class SpeakerEmbedder:
    def __init__(self, device='cuda'):
        self.device = device
        # load pre-trained ERes2NetV2-Large here

    def get_embedding(self, audio, sr):
        # Return a fixed-size vector (placeholder)
        # Replace with model forward pass to get embedding
        return np.random.rand(512).astype('float32')

    def similarity(self, emb1, emb2):
        # cosine similarity
        a = emb1 / (np.linalg.norm(emb1) + 1e-8)
        b = emb2 / (np.linalg.norm(emb2) + 1e-8)
        return float(np.dot(a,b))
