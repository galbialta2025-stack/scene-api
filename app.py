import os
import tempfile

import requests
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from scenedetect import detect, ContentDetector

app = FastAPI(title="Scene Detection API")


class VideoRequest(BaseModel):
    video_url: str
    threshold: float = 27.0  # PySceneDetect ContentDetector default sensitivity


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/detect-scenes")
def detect_scenes(req: VideoRequest):
    # Download the video to a temp file
    try:
        response = requests.get(req.video_url, stream=True, timeout=60)
        response.raise_for_status()
    except requests.RequestException as e:
        raise HTTPException(status_code=400, detail=f"Video download failed: {e}")

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
            for chunk in response.iter_content(chunk_size=8192):
                if chunk:
                    tmp.write(chunk)
            tmp_path = tmp.name

        # Run scene detection
        try:
            scene_list = detect(tmp_path, ContentDetector(threshold=req.threshold))
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Scene detection failed: {e}")

        scenes = []
        for i, (start, end) in enumerate(scene_list):
            start_sec = start.get_seconds()
            end_sec = end.get_seconds()
            scenes.append({
                "scene_index": i,
                "start_seconds": round(start_sec, 2),
                "end_seconds": round(end_sec, 2),
                "duration_seconds": round(end_sec - start_sec, 2),
            })

        return {
            "video_url": req.video_url,
            "scene_count": len(scenes),
            "scenes": scenes,
        }
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)
