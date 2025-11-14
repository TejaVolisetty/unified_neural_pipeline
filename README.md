# Unified Neural Pipeline (Awetales Hackathon)

## Quick start (offline)
1. Create venv & install
   python -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt

2. Place `mixture_audio.wav` and `target_sample.wav` in `examples/`.

3. Run:
   python main.py --mixture examples/mixture_audio.wav --target examples/target_sample.wav --outdir ./output

## Run API server (REST + WS)
uvicorn api.server:app --host 0.0.0.0 --port 8000 --reload

