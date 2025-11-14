# pipeline/audio_utils.py
import soundfile as sf
import numpy as np

def load_audio(path, sr=16000):
    audio, orig_sr = sf.read(path, dtype='float32')
    if audio.ndim>1:
        audio = np.mean(audio, axis=1)
    # optionally resample if needed (keep simple here)
    return audio, orig_sr

def write_wav(path, audio, sr=16000):
    sf.write(path, audio, sr)
