# api/server.py
from fastapi import FastAPI, UploadFile, File, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse, FileResponse
import uvicorn, os, uuid, shutil
from typing import Dict

app = FastAPI(title="Unified Neural Pipeline API")

UPLOAD_DIR = "./uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

@app.post("/infer/offline")
async def infer_offline(mixture: UploadFile = File(...), target: UploadFile = File(...)):
    uid = str(uuid.uuid4())[:8]
    mix_path = os.path.join(UPLOAD_DIR, f"{uid}_mix.wav")
    tgt_path = os.path.join(UPLOAD_DIR, f"{uid}_tgt.wav")
    with open(mix_path, "wb") as f:
        shutil.copyfileobj(mixture.file, f)
    with open(tgt_path, "wb") as f:
        shutil.copyfileobj(target.file, f)

    # Run pipeline (synchronously for now)
    from main import run_pipeline
    outdir = os.path.join("api_output", uid)
    run_pipeline(mix_path, tgt_path, outdir)
    return JSONResponse({"status":"ok", "outdir": outdir})

@app.websocket("/ws/stream")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    try:
        # Example simple echoing and acknowledgement; production: stream audio frames, buffer & run incremental pipeline
        while True:
            data = await websocket.receive_bytes()
            # data: raw audio frame bytes. You would buffer and run VAD/separation/ASR incrementally.
            # For demo: send ack
            await websocket.send_json({"ack": True, "received_bytes": len(data)})
    except WebSocketDisconnect:
        print("WebSocket disconnected")
