import base64
import faulthandler
import math
import os
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from pydantic import BaseModel

faulthandler.enable()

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

_model_lock = threading.Lock()
_inference_lock = threading.Lock()
_face_analyser = None
_face_swapper = None
_active_provider = "unknown"

_jobs_lock = threading.Lock()
_video_jobs: dict[str, dict[str, Any]] = {}
_JOB_TTL_SECONDS = 60 * 30

# Precomputed soft elliptical mask in 128x128 aligned space (avoids overwriting forehead hair & outer corners)
_ALIGNED_SIZE = 128
_BASE_ELLIPSE_MASK = np.zeros((_ALIGNED_SIZE, _ALIGNED_SIZE), dtype=np.float32)
cv2.ellipse(
    _BASE_ELLIPSE_MASK,
    center=(64, 68),
    axes=(48, 54),
    angle=0,
    startAngle=0,
    endAngle=360,
    color=1.0,
    thickness=-1,
)
_BASE_ELLIPSE_MASK = cv2.GaussianBlur(_BASE_ELLIPSE_MASK, (21, 21), 0)
_BASE_ELLIPSE_MASK = np.clip(_BASE_ELLIPSE_MASK, 0.0, 1.0)
_MASK_BOOL = _BASE_ELLIPSE_MASK > 0.35


def _cleanup_old_jobs() -> None:
    now = time.time()
    with _jobs_lock:
        expired = [
            jid
            for jid, data in _video_jobs.items()
            if now - data.get("createdAt", now) > _JOB_TTL_SECONDS
        ]
        for jid in expired:
            tmp_dir = _video_jobs[jid].get("tmpDir")
            if tmp_dir:
                shutil.rmtree(tmp_dir, ignore_errors=True)
            _video_jobs.pop(jid, None)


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

    with _model_lock:
        if _face_analyser is not None and _face_swapper is not None:
            return _face_analyser, _face_swapper

        import insightface
        from insightface.app import FaceAnalysis

        providers = pick_execution_providers()
        _active_provider = providers[0]
        print(f"[KinoMesh GPU] Initializing InsightFace with providers: {providers}")

        # Only load detection + recognition (skip 2d106, 3d68, genderage to save VRAM & 3x-5x speed)
        analyser = FaceAnalysis(
            name="buffalo_l",
            providers=providers,
            allowed_modules=["detection", "recognition"],
        )
        # Keep GPU provider active for both CUDA and DirectML (ctx_id < 0 forces CPUExecutionProvider!)
        ctx_id = (
            0
            if (
                "CUDAExecutionProvider" in providers
                or "DmlExecutionProvider" in providers
            )
            else -1
        )
        # Lower det_thresh (0.35) to catch motion-blurred and heavily angled faces
        analyser.prepare(ctx_id=ctx_id, det_size=(640, 640), det_thresh=0.35)

        model_path = ensure_inswapper_model()
        swapper = insightface.model_zoo.get_model(str(model_path), providers=providers)

        _face_analyser = analyser
        _face_swapper = swapper
        print(
            f"[KinoMesh GPU] Ready! Active provider: {_active_provider} "
            f"(det={analyser.det_model.session.get_providers()}, "
            f"swapper={swapper.session.get_providers()})"
        )
        return _face_analyser, _face_swapper


def detect_faces_fast(analyser, img: np.ndarray):
    """Run ONLY face detection (bbox + 5-point kps) for target frames.
    INSwapper only needs target_face.kps, so skipping recognition saves significant time per frame.
    """
    from insightface.app.common import Face

    bboxes, kpss = analyser.det_model.detect(img, max_num=0, metric="default")
    if bboxes is None or bboxes.shape[0] == 0:
        return []
    faces = []
    for i in range(bboxes.shape[0]):
        bbox = bboxes[i, 0:4]
        det_score = float(bboxes[i, 4])
        kps = kpss[i] if kpss is not None else None
        faces.append(Face(bbox=bbox, kps=kps, det_score=det_score))
    return faces


def _estimate_roll_degrees(kps: np.ndarray) -> float:
    dx = float(kps[1, 0] - kps[0, 0])
    dy = float(kps[1, 1] - kps[0, 1])
    return math.degrees(math.atan2(dy, dx))


def _rotate_image_and_matrix(img: np.ndarray, angle_deg: float):
    h, w = img.shape[:2]
    center = (w * 0.5, h * 0.5)
    M = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    rotated = cv2.warpAffine(
        img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )
    inv_M = cv2.invertAffineTransform(M)
    return rotated, inv_M


def _transform_points(pts: np.ndarray, M: np.ndarray) -> np.ndarray:
    ones = np.ones((pts.shape[0], 1), dtype=np.float32)
    pts_h = np.hstack([pts.astype(np.float32), ones])
    return (pts_h @ M.T).astype(np.float32)


def detect_faces_with_rotation_fallback(
    analyser, img: np.ndarray, prev_kps: Optional[np.ndarray] = None
):
    """Detect faces upright first; if missed (e.g., head tilted 45-120 deg),
    retry with rotated views and map bbox/kps back to original coordinates.
    """
    from insightface.app.common import Face

    faces = detect_faces_fast(analyser, img)
    if faces:
        return faces

    candidate_angles: list[float] = []
    if prev_kps is not None:
        roll = _estimate_roll_degrees(prev_kps)
        if abs(roll) > 18.0:
            candidate_angles.append(roll)
    for fallback_angle in (45.0, -45.0, 90.0, -90.0):
        if all(abs(fallback_angle - a) > 15.0 for a in candidate_angles):
            candidate_angles.append(fallback_angle)

    for angle in candidate_angles:
        rotated, inv_M = _rotate_image_and_matrix(img, angle)
        rot_faces = detect_faces_fast(analyser, rotated)
        if not rot_faces:
            continue

        mapped_faces = []
        for f in rot_faces:
            if f.kps is None:
                continue
            orig_kps = _transform_points(f.kps, inv_M)
            x1, y1, x2, y2 = f.bbox[:4]
            corners = np.array(
                [[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32
            )
            orig_corners = _transform_points(corners, inv_M)
            orig_bbox = np.array(
                [
                    float(orig_corners[:, 0].min()),
                    float(orig_corners[:, 1].min()),
                    float(orig_corners[:, 0].max()),
                    float(orig_corners[:, 1].max()),
                ],
                dtype=np.float32,
            )
            mapped_faces.append(
                Face(bbox=orig_bbox, kps=orig_kps, det_score=float(f.det_score))
            )
        if mapped_faces:
            return mapped_faces

    return []


def _face_size(bbox: np.ndarray) -> float:
    return max(1.0, float(max(bbox[2] - bbox[0], bbox[3] - bbox[1])))


class FaceTemporalTracker:
    """Stabilizes face landmarks across frames using Optical Flow + velocity-adaptive EMA
    to prevent original-face flickering and shifted/ghosted double-face artifacts during shakes.
    """

    def __init__(self, max_missed_frames: int = 8):
        self.max_missed_frames = max_missed_frames
        self.prev_gray: Optional[np.ndarray] = None
        self.prev_kps: Optional[np.ndarray] = None
        self.prev_bbox: Optional[np.ndarray] = None
        self.missed_frames = 0

    def _predict_flow_kps(
        self, gray: np.ndarray
    ) -> Optional[tuple[np.ndarray, np.ndarray]]:
        if self.prev_gray is None or self.prev_kps is None or self.prev_bbox is None:
            return None
        pts_in = self.prev_kps.reshape(-1, 1, 2).astype(np.float32)
        pts_next, status, _err = cv2.calcOpticalFlowPyrLK(
            self.prev_gray,
            gray,
            pts_in,
            None,
            winSize=(25, 25),
            maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 15, 0.03),
        )
        if pts_next is None or status is None:
            return None
        valid = status.reshape(-1) == 1
        if int(valid.sum()) < 3:
            return None

        flow_kps = pts_next.reshape(-1, 2)
        deltas = flow_kps[valid] - self.prev_kps[valid]
        median_shift = np.median(deltas, axis=0)
        fsize = _face_size(self.prev_bbox)
        if float(np.linalg.norm(median_shift)) > fsize * 0.65:
            return None

        # Repair any individual invalid landmark using the median rigid shift
        for idx in range(5):
            if not valid[idx]:
                flow_kps[idx] = self.prev_kps[idx] + median_shift

        shifted_bbox = self.prev_bbox.copy()
        shifted_bbox[0] += median_shift[0]
        shifted_bbox[2] += median_shift[0]
        shifted_bbox[1] += median_shift[1]
        shifted_bbox[3] += median_shift[1]
        return flow_kps, shifted_bbox

    def update(self, frame: np.ndarray, detected_faces: list):
        from insightface.app.common import Face

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        flow_pred = self._predict_flow_kps(gray)

        chosen = None
        if detected_faces:
            if flow_pred is not None:
                pred_center = flow_pred[0].mean(axis=0)
                chosen = min(
                    detected_faces,
                    key=lambda f: float(
                        np.linalg.norm(f.kps.mean(axis=0) - pred_center)
                    )
                    if f.kps is not None
                    else 1e9,
                )
            else:
                chosen = get_primary_face(detected_faces)

        # Validate chosen detection against sudden false-positive jumps
        if chosen is not None and chosen.kps is not None:
            det_kps = chosen.kps.astype(np.float32)
            det_bbox = chosen.bbox[:4].astype(np.float32)
            det_score = float(getattr(chosen, "det_score", 0.5))
            eye_dist = float(np.linalg.norm(det_kps[1] - det_kps[0]))

            is_plausible = eye_dist >= 6.0
            if is_plausible and flow_pred is not None:
                flow_kps, _ = flow_pred
                fsize = _face_size(det_bbox)
                jump = float(np.mean(np.linalg.norm(det_kps - flow_kps, axis=1)))
                # Reject weak-confidence sudden jump
                if jump > fsize * 0.85 and det_score < 0.45:
                    is_plausible = False

            if is_plausible:
                if flow_pred is not None:
                    flow_kps, _ = flow_pred
                    fsize = _face_size(det_bbox)
                    rel_move = float(
                        np.mean(np.linalg.norm(det_kps - flow_kps, axis=1)) / fsize
                    )
                    # Velocity-adaptive smoothing: smooth jitter when steady, follow fast shakes closely
                    alpha = min(0.90, max(0.55, 0.55 + rel_move * 1.8))
                    if det_score < 0.45:
                        alpha = min(alpha, 0.60)
                    smooth_kps = (alpha * det_kps + (1.0 - alpha) * flow_kps).astype(
                        np.float32
                    )
                else:
                    smooth_kps = det_kps

                self.prev_gray = gray
                self.prev_kps = smooth_kps
                self.prev_bbox = det_bbox
                self.missed_frames = 0
                return Face(bbox=det_bbox, kps=smooth_kps, det_score=det_score), 1.0

        # Fallback: optical flow tracking during brief motion blur / occlusion
        if flow_pred is not None and self.missed_frames < self.max_missed_frames:
            flow_kps, shifted_bbox = flow_pred
            self.missed_frames += 1
            self.prev_gray = gray
            self.prev_kps = flow_kps
            self.prev_bbox = shifted_bbox
            if self.missed_frames <= 3:
                strength = 0.95
            else:
                strength = max(0.25, 0.95 - (self.missed_frames - 3) * 0.14)
            return Face(bbox=shifted_bbox, kps=flow_kps, det_score=0.35), strength

        # Track lost completely
        self.prev_gray = gray
        self.prev_kps = None
        self.prev_bbox = None
        self.missed_frames = 0
        return None, 0.0


def _match_color_and_blur(
    bgr_fake: np.ndarray, orig_crop: np.ndarray
) -> np.ndarray:
    """Match skin tone/luminance and motion blur of the swapped face to the target crop."""
    # 1) Damped LAB color transfer inside the face mask
    fake_lab = cv2.cvtColor(bgr_fake, cv2.COLOR_BGR2LAB).astype(np.float32)
    orig_lab = cv2.cvtColor(orig_crop, cv2.COLOR_BGR2LAB).astype(np.float32)

    for c in range(3):
        f_vals = fake_lab[:, :, c][_MASK_BOOL]
        o_vals = orig_lab[:, :, c][_MASK_BOOL]
        f_mean, f_std = float(f_vals.mean()), float(f_vals.std()) + 1e-4
        o_mean, o_std = float(o_vals.mean()), float(o_vals.std()) + 1e-4
        # Limit std scaling so extreme dark/blurry frames don't blow out contrast
        scale = np.clip(o_std / f_std, 0.65, 1.35)
        transferred = (fake_lab[:, :, c] - f_mean) * scale + o_mean
        # 65% transfer preserves source identity while matching target lighting
        fake_lab[:, :, c] = np.clip(
            0.65 * transferred + 0.35 * fake_lab[:, :, c], 0.0, 255.0
        )

    matched = cv2.cvtColor(fake_lab.astype(np.uint8), cv2.COLOR_LAB2BGR)

    # 2) Motion-blur matching: if target face is blurred, soften swapped face to match
    orig_gray = cv2.cvtColor(orig_crop, cv2.COLOR_BGR2GRAY)
    fake_gray = cv2.cvtColor(matched, cv2.COLOR_BGR2GRAY)
    orig_sharp = float(cv2.Laplacian(orig_gray, cv2.CV_32F)[_MASK_BOOL].var())
    fake_sharp = float(cv2.Laplacian(fake_gray, cv2.CV_32F)[_MASK_BOOL].var()) + 1e-3

    ratio = orig_sharp / fake_sharp
    if ratio < 0.65:
        sigma = float(np.clip((0.75 - ratio) * 2.4, 0.4, 1.8))
        matched = cv2.GaussianBlur(matched, (0, 0), sigmaX=sigma, sigmaY=sigma)

    return matched


def paste_swapped_face_blended(
    target_img: np.ndarray,
    bgr_fake: np.ndarray,
    M: np.ndarray,
    blend_strength: float = 1.0,
) -> np.ndarray:
    """Seamless elliptical paste-back with LAB color transfer and motion-blur matching."""
    h, w = target_img.shape[:2]
    orig_crop = cv2.warpAffine(
        target_img,
        M,
        (_ALIGNED_SIZE, _ALIGNED_SIZE),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    matched_fake = _match_color_and_blur(bgr_fake, orig_crop)

    IM = cv2.invertAffineTransform(M)
    warped_fake = cv2.warpAffine(
        matched_fake, IM, (w, h), flags=cv2.INTER_LINEAR, borderValue=0.0
    )
    warped_mask = cv2.warpAffine(
        _BASE_ELLIPSE_MASK, IM, (w, h), flags=cv2.INTER_LINEAR, borderValue=0.0
    )
    if blend_strength < 1.0:
        warped_mask = warped_mask * float(blend_strength)

    mask_3ch = np.clip(warped_mask, 0.0, 1.0)[:, :, None]
    out = (
        mask_3ch * warped_fake.astype(np.float32)
        + (1.0 - mask_3ch) * target_img.astype(np.float32)
    )
    return np.clip(out, 0, 255).astype(np.uint8)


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


def _process_video_file(
    source_face_b64: str,
    target_video_b64: str,
    target_video_filename: str,
    tmp_dir: Path,
    on_progress=None,
) -> tuple[Path, int]:
    analyser, swapper = get_models()
    src_img = decode_base64_image(source_face_b64)
    with _inference_lock:
        src_face = get_primary_face(analyser.get(src_img))
    if src_face is None:
        raise ValueError("첨부한 인물 사진에서 얼굴을 감지하지 못했습니다.")

    ext = Path(target_video_filename or "source.mp4").suffix or ".mp4"
    in_video = tmp_dir / f"input{ext}"
    raw_out_video = tmp_dir / "swapped_no_audio.mp4"
    final_out_video = tmp_dir / "swapped_final.mp4"

    in_video.write_bytes(base64.b64decode(target_video_b64))

    cap = cv2.VideoCapture(str(in_video))
    if not cap.isOpened():
        raise ValueError("원본 영상을 열지 못했습니다.")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(raw_out_video), fourcc, fps, (width, height))

    tracker = FaceTemporalTracker(max_missed_frames=8)
    frame_idx = 0
    t_start = time.time()
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            with _inference_lock:
                detected_faces = detect_faces_with_rotation_fallback(
                    analyser, frame, prev_kps=tracker.prev_kps
                )
                tracked_face, blend_strength = tracker.update(frame, detected_faces)
                out_frame = frame
                if tracked_face is not None and blend_strength > 0.05:
                    bgr_fake, M = swapper.get(
                        out_frame, tracked_face, src_face, paste_back=False
                    )
                    out_frame = paste_swapped_face_blended(
                        out_frame, bgr_fake, M, blend_strength=blend_strength
                    )
            writer.write(out_frame)
            frame_idx += 1
            if on_progress and (
                frame_idx == 1 or frame_idx % 5 == 0 or frame_idx == total_frames
            ):
                on_progress(frame_idx, total_frames, time.time() - t_start, False)
    finally:
        cap.release()
        writer.release()

    if frame_idx == 0 or not raw_out_video.exists():
        raise RuntimeError("영상 프레임 처리에 실패했습니다.")

    if on_progress:
        on_progress(frame_idx, total_frames or frame_idx, time.time() - t_start, True)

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

    return output_path, frame_idx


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

        with _inference_lock:
            src_face = get_primary_face(analyser.get(src_img))
            if src_face is None:
                raise HTTPException(
                    status_code=400,
                    detail="첨부한 인물 사진에서 얼굴을 감지하지 못했습니다.",
                )

            dst_faces = detect_faces_with_rotation_fallback(analyser, dst_img)
            result = dst_img.copy()
            for dst_face in dst_faces:
                bgr_fake, M = swapper.get(
                    result, dst_face, src_face, paste_back=False
                )
                result = paste_swapped_face_blended(result, bgr_fake, M, blend_strength=1.0)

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


@app.post("/swap-video/start")
def start_swap_video_job(req: SwapVideoRequest):
    _cleanup_old_jobs()
    job_id = f"gpu_{uuid.uuid4().hex[:12]}"
    tmp_dir = Path(tempfile.mkdtemp(prefix="kinomesh_gpu_"))

    job_state: dict[str, Any] = {
        "status": "in_progress",
        "processedFrames": 0,
        "totalFrames": 0,
        "percent": 5,
        "stageLabel": "로컬 GPU 얼굴 합성 모델 준비 중...",
        "provider": _active_provider,
        "outputPath": None,
        "tmpDir": str(tmp_dir),
        "error": None,
        "createdAt": time.time(),
    }
    with _jobs_lock:
        _video_jobs[job_id] = job_state

    def worker():
        try:
            def on_progress(done: int, total: int, elapsed: float, encoding: bool):
                fps_rate = done / elapsed if elapsed > 0.1 else 0.0
                if encoding:
                    pct = 95
                    label = f"로컬 GPU 합성 완료({done}프레임) · 최종 영상 인코딩 중..."
                elif total > 0:
                    pct = min(94, max(8, int((done / total) * 86) + 8))
                    label = f"로컬 GPU 얼굴 합성 중... ({done}/{total} 프레임 · {fps_rate:.1f} fps)"
                else:
                    pct = min(92, 10 + (done // 5))
                    label = f"로컬 GPU 얼굴 합성 중... ({done} 프레임 · {fps_rate:.1f} fps)"
                with _jobs_lock:
                    j = _video_jobs.get(job_id)
                    if j:
                        j["processedFrames"] = done
                        j["totalFrames"] = total
                        j["percent"] = pct
                        j["stageLabel"] = label
                        j["provider"] = _active_provider

            output_path, frame_count = _process_video_file(
                req.sourceFaceBase64,
                req.targetVideoBase64,
                req.targetVideoFileName or "source.mp4",
                tmp_dir,
                on_progress=on_progress,
            )
            with _jobs_lock:
                j = _video_jobs.get(job_id)
                if j:
                    j["status"] = "completed"
                    j["processedFrames"] = frame_count
                    j["totalFrames"] = frame_count
                    j["percent"] = 100
                    j["stageLabel"] = f"로컬 GPU 얼굴 합성 완료! ({frame_count}프레임)"
                    j["provider"] = _active_provider
                    j["outputPath"] = str(output_path)
        except Exception as exc:
            with _jobs_lock:
                j = _video_jobs.get(job_id)
                if j:
                    j["status"] = "failed"
                    j["error"] = str(exc)
            shutil.rmtree(tmp_dir, ignore_errors=True)

    threading.Thread(target=worker, daemon=True).start()
    return {"jobId": job_id, "provider": _active_provider}


@app.get("/swap-video/status/{job_id}")
def get_swap_video_status(job_id: str):
    with _jobs_lock:
        job = _video_jobs.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="작업을 찾을 수 없습니다.")
        return {
            "status": job["status"],
            "processedFrames": job["processedFrames"],
            "totalFrames": job["totalFrames"],
            "percent": job["percent"],
            "stageLabel": job["stageLabel"],
            "provider": job["provider"],
            "error": job["error"],
        }


@app.get("/swap-video/result/{job_id}")
def get_swap_video_result(job_id: str):
    with _jobs_lock:
        job = _video_jobs.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="작업을 찾을 수 없습니다.")
        if job["status"] != "completed" or not job.get("outputPath"):
            raise HTTPException(status_code=409, detail="아직 영상 생성이 완료되지 않았습니다.")
        out_path = Path(job["outputPath"])
        if not out_path.exists():
            raise HTTPException(status_code=410, detail="결과 영상 파일이 만료되었습니다.")
        data = out_path.read_bytes()
    return Response(content=data, media_type="video/mp4")


@app.post("/swap-video")
def swap_video(req: SwapVideoRequest):
    tmp_dir = Path(tempfile.mkdtemp(prefix="kinomesh_gpu_"))
    try:
        output_path, frame_idx = _process_video_file(
            req.sourceFaceBase64,
            req.targetVideoBase64,
            req.targetVideoFileName or "source.mp4",
            tmp_dir,
        )
        video_b64 = base64.b64encode(output_path.read_bytes()).decode("ascii")
        return {
            "videoBase64": video_b64,
            "mimeType": "video/mp4",
            "provider": _active_provider,
            "frames": frame_idx,
        }
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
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
