import os
import subprocess
import tempfile
import uuid

import requests
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel
from scenedetect import detect, ContentDetector
from starlette.background import BackgroundTask

app = FastAPI(title="Scene Detection API")


class VideoRequest(BaseModel):
    video_url: str
    threshold: float = 27.0  # PySceneDetect ContentDetector default sensitivity


class ExtractClipRequest(BaseModel):
    video_url: str
    start_seconds: float
    end_seconds: float


class ExtractFrameRequest(BaseModel):
    video_url: str
    timestamp_seconds: float


def _cleanup_file(path: str):
    if path and os.path.exists(path):
        os.remove(path)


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


@app.post("/extract-clip")
def extract_clip(req: ExtractClipRequest):
    duration = req.end_seconds - req.start_seconds
    if duration <= 0:
        raise HTTPException(status_code=400, detail="end_seconds must be greater than start_seconds")

    try:
        response = requests.get(req.video_url, stream=True, timeout=60)
        response.raise_for_status()
    except requests.RequestException as e:
        raise HTTPException(status_code=400, detail=f"Video download failed: {e}")

    input_path = None
    output_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp_in:
            for chunk in response.iter_content(chunk_size=8192):
                if chunk:
                    tmp_in.write(chunk)
            input_path = tmp_in.name

        output_path = os.path.join(tempfile.gettempdir(), f"clip_{uuid.uuid4().hex}.mp4")

        cmd = [
            "ffmpeg", "-y",
            "-ss", str(req.start_seconds),
            "-i", input_path,
            "-t", str(duration),
            "-c:v", "libx264", "-preset", "fast", "-crf", "23",
            "-c:a", "aac",
            output_path,
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)

        if result.returncode != 0 or not os.path.exists(output_path):
            raise HTTPException(status_code=500, detail=f"ffmpeg failed: {result.stderr[-800:]}")

        return FileResponse(
            output_path,
            media_type="video/mp4",
            filename="clip.mp4",
            background=BackgroundTask(_cleanup_file, output_path),
        )
    finally:
        _cleanup_file(input_path)


@app.post("/extract-frame")
def extract_frame(req: ExtractFrameRequest):
    try:
        response = requests.get(req.video_url, stream=True, timeout=60)
        response.raise_for_status()
    except requests.RequestException as e:
        raise HTTPException(status_code=400, detail=f"Video download failed: {e}")

    input_path = None
    output_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp_in:
            for chunk in response.iter_content(chunk_size=8192):
                if chunk:
                    tmp_in.write(chunk)
            input_path = tmp_in.name

        output_path = os.path.join(tempfile.gettempdir(), f"frame_{uuid.uuid4().hex}.jpg")

        cmd = [
            "ffmpeg", "-y",
            "-ss", str(req.timestamp_seconds),
            "-i", input_path,
            "-frames:v", "1",
            "-q:v", "2",
            output_path,
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)

        if result.returncode != 0 or not os.path.exists(output_path):
            raise HTTPException(status_code=500, detail=f"ffmpeg failed: {result.stderr[-800:]}")

        return FileResponse(
            output_path,
            media_type="image/jpeg",
            filename="frame.jpg",
            background=BackgroundTask(_cleanup_file, output_path),
        )
    finally:
        _cleanup_file(input_path)
