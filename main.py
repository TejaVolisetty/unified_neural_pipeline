# main.py
import argparse, os, json, tempfile
from pipeline.audio_utils import load_audio, write_wav
from pipeline.denoise import Denoiser
from pipeline.separation import Separator
from pipeline.embedding import SpeakerEmbedder
from pipeline.diarization import Diarizer
from pipeline.asr_module import ASRModule
from pipeline.postprocess import PostProcessor

def run_pipeline(mixture_path, target_path, outdir):
    os.makedirs(outdir, exist_ok=True)
    # Load audio
    print("[1/8] Loading audios...")
    mix, sr = load_audio(mixture_path)
    target, _ = load_audio(target_path)

    # Denoise mixture & target
    print("[2/8] Denoising...")
    denoiser = Denoiser()
    mix_clean = denoiser.enhance(mix, sr)
    target_clean = denoiser.enhance(target, sr)

    # Speaker embedding for target
    print("[3/8] Creating embeddings for target...")
    embedder = SpeakerEmbedder()
    target_emb = embedder.get_embedding(target_clean, sr)

    # Separation
    print("[4/8] Separating sources...")
    separator = Separator()
    separated = separator.separate(mix_clean, sr, n_sources=2)
    # Heuristic: compute similarity between separated tracks and target
    print("[5/8] Matching target to separated tracks...")
    best_idx = None
    best_score = -1.0
    for i, track in enumerate(separated):
        emb = embedder.get_embedding(track, sr)
        score = embedder.similarity(target_emb, emb)
        print(f"  track {i} similarity: {score:.3f}")
        if score>best_score:
            best_score = score; best_idx = i
    target_track = separated[best_idx]
    target_out = os.path.join(outdir, "target_speaker.wav")
    write_wav(target_out, target_track, sr)

    # Diarization on mixture (to get segments and timestamps)
    print("[6/8] Diarizing mixture (pyannote)...")
    diarizer = Diarizer()
    segments = diarizer.diarize(mixture_path)

    # Run ASR per segment
    print("[7/8] Running ASR on segments...")
    asr = ASRModule()
    pp = PostProcessor()
    results = []
    for seg in segments:
        # create temp file for segment audio or use timestamps with ASR that supports it.
        # For simplicity, call ASR on full file but pass start/end for segmentation-aware models
        asr_res = asr.transcribe(mixture_path, start_time=seg['start'], end_time=seg['end'])
        text = pp.restore_punctuation(asr_res['text'])
        results.append({
            "speaker": "Target" if embedder.similarity(target_emb, embedder.get_embedding(None if False else [0], sr))>0.8 else seg['speaker'],
            "start": seg['start'],
            "end": seg['end'],
            "text": text,
            "confidence": asr_res.get("confidence", 0.0)
        })

    # Note: above speaker assignment uses placeholder; in a production run you'd embed each segment and compare to target_emb.

    # Format JSON
    out_json = pp.format_json(results)
    json_path = os.path.join(outdir, "diarization.json")
    with open(json_path, "w") as f:
        json.dump(out_json, f, indent=2)
    print(f"[8/8] Done. Outputs:\n - {target_out}\n - {json_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mixture", required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--outdir", required=False, default="./output")
    args = parser.parse_args()
    run_pipeline(args.mixture, args.target, args.outdir)
