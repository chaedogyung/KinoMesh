import base64
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

app = FastAPI(title="KinoMesh Local RTX GPU Face-Swap Server")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
INSWAPPER_PATH = MODELS_DIR / "inswapper_128.onnx"

_face_analyser = None
_face_swapper = None
_active_provider = "unknown"


def pick_execution_providers() -> list[str]:
    available = ort.get_available_providers()
    preferred = [
        "CUDAExecutionProvider",
        "DmlExecutionProvider",
        "CPUExecutionProvider",
    ]
    selected = [p for p in preferred if p in available]
    return selected or ["CPUExecutionProvider"]


def ensure_inswapper_model() -> Path:
    if INSWAPPER_PATH.exists() and INSWAPPER_PATH.stat().st_size > 100_000_000:
        return INSWAPPER_PATH

    print("[KinoMesh GPU] Downloading inswapper_128.onnx (~554MB) on first run...")
    from huggingface_hub import hf_hub_download

    token = os.environ.get("HF_TOKEN") or None
    downloaded = hf_hub_download(
        repo_id="ezioruan/inswapper_128.onnx",
        filename="inswapper_128.onnx",
        local_dir=str(MODELS_DIR),
        token=token,
    )
    return Path(downloaded)


def get_models():
    global _face_analyser, _face_swapper, _active_provider
    if _face_analyser is not None and _face_swapper is not None:
        return _face_analyser, _face_swapper

    import insightface
    from insightface.app import FaceAnalysis

    providers = pick_execution_providers()
    _active_provider = providers[0]
    print(f"[KinoMesh GPU] Initializing InsightFace with providers: {providers}")

    analyser = FaceAnalysis(name="buffalo_l", providers=providers)
    ctx_id = 0 if "CUDAExecutionProvider" in providers else -1
    analyser.prepare(ctx_id=ctx_id, det_size=(640, 640))

    model_path = ensure_inswapper_model()
    swapper = insightface.model_zoo.get_model(str(model_path), providers=providers)

    _face_analyser = analyser
    _face_swapper = swapper
    print(f"[KinoMesh GPU] Ready! Active provider: {_active_provider}")
    return _face_analyser, _face_swapper


def decode_base64_image(b64: str) -> np.ndarray:
    raw = base64.b64decode(b64)
    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("이미지 디코딩에 실패했습니다.")
    return img


def get_primary_face(faces):
    if not faces:
        return None
    # Pick largest face by bounding box area
    return max(
        faces,
        key=lambda f: max(0, (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1])),
    )


class PreviewRequest(BaseModel):
    sourceFaceBase64: str
    targetFrameBase64: str


class SwapVideoRequest(BaseModel):
    sourceFaceBase64: str
    targetVideoBase64: str
    targetVideoFileName: Optional[str] = "source.mp4"


@app.get("/health")
def health():
    providers = pick_execution_providers()
    return {
        "ok": True,
        "provider": _active_provider if _face_swapper is not None else providers[0],
        "availableProviders": providers,
        "modelLoaded": _face_swapper is not None,
    }


@app.post("/preview")
def preview_face_swap(req: PreviewRequest):
    try:
        analyser, swapper = get_models()
        src_img = decode_base64_image(req.sourceFaceBase64)
        dst_img = decode_base64_image(req.targetFrameBase64)

        src_face = get_primary_face(analyser.get(src_img))
        if src_face is None:
            raise HTTPException(
                status_code=400,
                detail="첨부한 인물 사진에서 얼굴을 감지하지 못했습니다.",
            )

        dst_faces = analyser.get(dst_img)
        result = dst_img.copy()
        for dst_face in dst_faces:
            result = swapper.get(result, dst_face, src_face, paste_back=True)

        ok, enc = cv2.imencode(".jpg", result, [int(cv2.IMWRITE_JPEG_QUALITY), 93])
        if not ok:
            raise RuntimeError("미리보기 이미지 인코딩 실패")

        return {
            "previewDataUrl": "data:image/jpeg;base64,"
            + base64.b64encode(enc.tobytes()).decode("ascii"),
            "provider": _active_provider,
            "detectedFaces": len(dst_faces),
        }
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/swap-video")
def swap_video(req: SwapVideoRequest):
    tmp_dir = Path(tempfile.mkdtemp(prefix="kinomesh_gpu_"))
    try:
        analyser, swapper = get_models()
        src_img = decode_base64_image(req.sourceFaceBase64)
        src_face = get_primary_face(analyser.get(src_img))
        if src_face is None:
            raise HTTPException(
                status_code=400,
                detail="첨부한 인물 사진에서 얼굴을 감지하지 못했습니다.",
            )

        ext = Path(req.targetVideoFileName or "source.mp4").suffix or ".mp4"
        in_video = tmp_dir / f"input{ext}"
        raw_out_video = tmp_dir / "swapped_no_audio.mp4"
        final_out_video = tmp_dir / "swapped_final.mp4"

        in_video.write_bytes(base64.b64decode(req.targetVideoBase64))

        cap = cv2.VideoCapture(str(in_video))
        if not cap.isOpened():
            raise HTTPException(status_code=400, detail="원본 영상을 열지 못했습니다.")

        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720)

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(raw_out_video), fourcc, fps, (width, height))

        frame_idx = 0
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                dst_faces = analyser.get(frame)
                out_frame = frame
                for dst_face in dst_faces:
                    out_frame = swapper.get(
                        out_frame, dst_face, src_face, paste_back=True
                    )
                writer.write(out_frame)
                frame_idx += 1
        finally:
            cap.release()
            writer.release()

        if frame_idx == 0 or not raw_out_video.exists():
            raise RuntimeError("영상 프레임 처리에 실패했습니다.")

        # Re-encode to H.264 + copy original audio if ffmpeg is available
        ffmpeg_bin = shutil.which("ffmpeg")
        output_path = raw_out_video
        if ffmpeg_bin:
            cmd = [
                ffmpeg_bin,
                "-y",
                "-i",
                str(raw_out_video),
                "-i",
                str(in_video),
                "-c:v",
                "libx264",
                "-preset",
                "fast",
                "-crf",
                "20",
                "-pix_fmt",
                "yuv420p",
                "-map",
                "0:v:0",
                "-map",
                "1:a:0?",
                "-c:a",
                "aac",
                "-shortest",
                str(final_out_video),
            ]
            proc = subprocess.run(cmd, capture_output=True)
            if proc.returncode == 0 and final_out_video.exists():
                output_path = final_out_video

        video_b64 = base64.b64encode(output_path.read_bytes()).decode("ascii")
        return {
            "videoBase64": video_b64,
            "mimeType": "video/mp4",
            "provider": _active_provider,
            "frames": frame_idx,
        }
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("LOCAL_GPU_PORT", "8765"))
    print(f"[KinoMesh GPU] Starting Local RTX Face-Swap Server on http://127.0.0.1:{port}")
    uvicorn.run(app, host="127.0.0.1", port=port)
