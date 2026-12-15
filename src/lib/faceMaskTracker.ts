import {
  FaceLandmarker,
  FilesetResolver,
  type NormalizedLandmark,
} from "@mediapipe/tasks-vision";
import { getFaceMaskPreset } from "../data/faceMaskPresets";
import type { CompositeProgress, FaceMaskSettings } from "../types/composite";

let imageFaceLandmarkerPromise: Promise<FaceLandmarker> | null = null;
let videoFaceLandmarkerPromise: Promise<FaceLandmarker> | null = null;

async function createFaceLandmarker(
  runningMode: "IMAGE" | "VIDEO",
  numFaces: number
): Promise<FaceLandmarker> {
  const vision = await FilesetResolver.forVisionTasks("/mediapipe/wasm");

  const common = {
    runningMode,
    numFaces,
    minFaceDetectionConfidence: 0.4,
    minFacePresenceConfidence: 0.4,
    minTrackingConfidence: 0.4,
    outputFaceBlendshapes: false,
    outputFacialTransformationMatrixes: false,
  } as const;

  try {
    return await FaceLandmarker.createFromOptions(vision, {
      baseOptions: {
        modelAssetPath: "/api/mediapipe/face_landmarker.task",
        delegate: "GPU",
      },
      ...common,
    });
  } catch {
    return await FaceLandmarker.createFromOptions(vision, {
      baseOptions: {
        modelAssetPath: "/api/mediapipe/face_landmarker.task",
        delegate: "CPU",
      },
      ...common,
    });
  }
}

function getImageFaceLandmarker(): Promise<FaceLandmarker> {
  if (!imageFaceLandmarkerPromise) {
    imageFaceLandmarkerPromise = createFaceLandmarker("IMAGE", 3).catch((err) => {
      imageFaceLandmarkerPromise = null;
      throw err;
    });
  }
  return imageFaceLandmarkerPromise;
}

function getVideoFaceLandmarker(): Promise<FaceLandmarker> {
  if (!videoFaceLandmarkerPromise) {
    videoFaceLandmarkerPromise = createFaceLandmarker("VIDEO", 3).catch((err) => {
      videoFaceLandmarkerPromise = null;
      throw err;
    });
  }
  return videoFaceLandmarkerPromise;
}

interface TrackedFaceBox {
  cx: number;
  cy: number;
  width: number;
  height: number;
  rollRad: number;
  yawScaleX: number;
}

function computeFaceBoxFromLandmarks(
  landmarks: NormalizedLandmark[],
  canvasW: number,
  canvasH: number,
  anchor: "face" | "eyes" | "forehead"
): TrackedFaceBox | null {
  if (!landmarks || landmarks.length < 455) return null;

  const leftEye = landmarks[33];
  const rightEye = landmarks[263];
  const forehead = landmarks[10];
  const chin = landmarks[152];
  const leftCheek = landmarks[234];
  const rightCheek = landmarks[454];
  const noseTip = landmarks[1];

  const lx = leftEye.x * canvasW;
  const ly = leftEye.y * canvasH;
  const rx = rightEye.x * canvasW;
  const ry = rightEye.y * canvasH;

  const rollRad = Math.atan2(ry - ly, rx - lx);

  const cheekDx = (rightCheek.x - leftCheek.x) * canvasW;
  const cheekDy = (rightCheek.y - leftCheek.y) * canvasH;
  const faceW = Math.hypot(cheekDx, cheekDy);

  const vertDx = (chin.x - forehead.x) * canvasW;
  const vertDy = (chin.y - forehead.y) * canvasH;
  const faceH = Math.hypot(vertDx, vertDy);

  if (faceW < 8 || faceH < 8) return null;

  // Estimate subtle horizontal foreshortening (yaw) from nose offset between cheeks
  const cheekMidX = ((leftCheek.x + rightCheek.x) / 2) * canvasW;
  const noseOffsetRatio = Math.min(
    0.55,
    Math.abs(noseTip.x * canvasW - cheekMidX) / Math.max(1, faceW * 0.5)
  );
  const yawScaleX = Math.max(0.76, 1 - noseOffsetRatio * 0.28);

  let cx = ((leftCheek.x + rightCheek.x) / 2) * canvasW;
  let cy = ((forehead.y + chin.y) / 2) * canvasH;

  if (anchor === "eyes") {
    cx = (lx + rx) / 2;
    cy = (ly + ry) / 2;
  } else if (anchor === "forehead") {
    cx = forehead.x * canvasW;
    cy = forehead.y * canvasH;
  }

  return {
    cx,
    cy,
    width: faceW,
    height: faceH,
    rollRad,
    yawScaleX,
  };
}

function smoothAngleRad(prev: number, next: number, alpha: number): number {
  let diff = next - prev;
  while (diff > Math.PI) diff -= Math.PI * 2;
  while (diff < -Math.PI) diff += Math.PI * 2;
  return prev + diff * alpha;
}

function smoothFaceBox(
  prev: TrackedFaceBox | undefined,
  next: TrackedFaceBox,
  smoothingPct: number
): TrackedFaceBox {
  if (!prev || smoothingPct <= 0) return next;
  const alpha = Math.max(0.12, Math.min(1, 1 - smoothingPct / 100));
  return {
    cx: prev.cx + (next.cx - prev.cx) * alpha,
    cy: prev.cy + (next.cy - prev.cy) * alpha,
    width: prev.width + (next.width - prev.width) * alpha,
    height: prev.height + (next.height - prev.height) * alpha,
    rollRad: smoothAngleRad(prev.rollRad, next.rollRad, alpha),
    yawScaleX: prev.yawScaleX + (next.yawScaleX - prev.yawScaleX) * alpha,
  };
}

function loadHtmlImage(src: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => resolve(img);
    img.onerror = () =>
      reject(new Error("마스크 이미지를 불러오지 못했습니다."));
    img.src = src;
  });
}

function drawPixelMosaicOverFace(
  outCtx: CanvasRenderingContext2D,
  source: HTMLVideoElement | HTMLImageElement,
  sourceW: number,
  sourceH: number,
  box: TrackedFaceBox,
  settings: FaceMaskSettings,
  scratchCanvas: HTMLCanvasElement,
  scratchCtx: CanvasRenderingContext2D
) {
  const scale = settings.scalePct / 100;
  const rx = (box.width * scale) / 2;
  const ry = (box.height * scale) / 2;
  const offsetY = (box.height * settings.offsetYPct) / 100;

  // Pixelate the whole frame briefly into a tiny scratch canvas, then clip to rotated face ellipse
  const pixelFactor = 18;
  const smallW = Math.max(12, Math.round(sourceW / pixelFactor));
  const smallH = Math.max(12, Math.round(sourceH / pixelFactor));
  if (scratchCanvas.width !== smallW || scratchCanvas.height !== smallH) {
    scratchCanvas.width = smallW;
    scratchCanvas.height = smallH;
  }
  scratchCtx.imageSmoothingEnabled = true;
  scratchCtx.drawImage(source, 0, 0, smallW, smallH);

  outCtx.save();
  outCtx.globalAlpha = Math.max(0.2, Math.min(1, settings.opacityPct / 100));
  outCtx.beginPath();
  outCtx.ellipse(
    box.cx - Math.sin(box.rollRad) * offsetY,
    box.cy + Math.cos(box.rollRad) * offsetY,
    Math.max(8, rx),
    Math.max(8, ry),
    box.rollRad,
    0,
    Math.PI * 2
  );
  outCtx.clip();
  outCtx.imageSmoothingEnabled = false;
  outCtx.drawImage(scratchCanvas, 0, 0, smallW, smallH, 0, 0, sourceW, sourceH);
  outCtx.restore();
}

function drawTrackedMaskOverFace(
  outCtx: CanvasRenderingContext2D,
  maskImg: HTMLImageElement,
  box: TrackedFaceBox,
  settings: FaceMaskSettings
) {
  const scale = settings.scalePct / 100;
  const drawW = box.width * scale * box.yawScaleX;
  const imgAspect = maskImg.naturalHeight / Math.max(1, maskImg.naturalWidth);
  const drawH = drawW * imgAspect;
  const offsetY = (box.height * settings.offsetYPct) / 100;

  outCtx.save();
  outCtx.globalAlpha = Math.max(0.2, Math.min(1, settings.opacityPct / 100));
  outCtx.translate(box.cx, box.cy);
  outCtx.rotate(box.rollRad);
  outCtx.translate(0, offsetY);
  outCtx.drawImage(maskImg, -drawW / 2, -drawH / 2, drawW, drawH);
  outCtx.restore();
}

export async function renderFaceMaskPreviewSnapshot(params: {
  canvas: HTMLCanvasElement;
  keyframeDataUrl: string;
  settings: FaceMaskSettings;
}): Promise<{ detectedFaces: number }> {
  const { canvas, keyframeDataUrl, settings } = params;
  const preset = getFaceMaskPreset(settings.presetId);

  const [keyframeImg, maskImg, landmarker] = await Promise.all([
    loadHtmlImage(keyframeDataUrl),
    loadHtmlImage(preset.svgDataUrl),
    getImageFaceLandmarker(),
  ]);

  const maxW = 720;
  const scale = Math.min(1, maxW / Math.max(1, keyframeImg.naturalWidth));
  const width = Math.max(2, Math.round(keyframeImg.naturalWidth * scale));
  const height = Math.max(2, Math.round(keyframeImg.naturalHeight * scale));

  canvas.width = width;
  canvas.height = height;
  const outCtx = canvas.getContext("2d");
  if (!outCtx) return { detectedFaces: 0 };

  outCtx.clearRect(0, 0, width, height);
  outCtx.drawImage(keyframeImg, 0, 0, width, height);

  const result = landmarker.detect(keyframeImg);
  const faces = (result.faceLandmarks ?? []).slice(0, settings.maxFaces);

  const scratchCanvas = document.createElement("canvas");
  const scratchCtx = scratchCanvas.getContext("2d")!;

  for (const lm of faces) {
    const box = computeFaceBoxFromLandmarks(lm, width, height, preset.anchor);
    if (!box) continue;
    if (settings.presetId === "pixel-mosaic") {
      drawPixelMosaicOverFace(
        outCtx,
        keyframeImg,
        width,
        height,
        box,
        settings,
        scratchCanvas,
        scratchCtx
      );
    } else {
      drawTrackedMaskOverFace(outCtx, maskImg, box, settings);
    }
  }

  return { detectedFaces: faces.length };
}

function pickSupportedRecorderMimeType(): {
  mimeType: string;
  fileExtension: "webm" | "mp4";
} {
  const candidates: Array<{ mimeType: string; fileExtension: "webm" | "mp4" }> = [
    { mimeType: "video/webm;codecs=vp9,opus", fileExtension: "webm" },
    { mimeType: "video/webm;codecs=vp8,opus", fileExtension: "webm" },
    { mimeType: "video/webm;codecs=vp9", fileExtension: "webm" },
    { mimeType: "video/webm", fileExtension: "webm" },
    { mimeType: "video/mp4", fileExtension: "mp4" },
  ];
  for (const c of candidates) {
    if (
      typeof MediaRecorder !== "undefined" &&
      MediaRecorder.isTypeSupported(c.mimeType)
    ) {
      return c;
    }
  }
  return { mimeType: "video/webm", fileExtension: "webm" };
}

export async function renderFaceMaskTrackedVideo(params: {
  sourceVideoUrl: string;
  settings: FaceMaskSettings;
  signal?: AbortSignal;
  onProgress?: (progress: CompositeProgress) => void;
}): Promise<{
  videoUrl: string;
  mimeType: string;
  fileExtension: "webm" | "mp4";
  width: number;
  height: number;
  durationSec: number;
  engineDetailLabel: string;
}> {
  const { sourceVideoUrl, settings, signal, onProgress } = params;
  const preset = getFaceMaskPreset(settings.presetId);

  const checkAbort = () => {
    if (signal?.aborted) {
      throw new DOMException("얼굴 추적 마스크 합성이 취소되었습니다.", "AbortError");
    }
  };
  checkAbort();

  onProgress?.({
    stageLabel:
      "1단계: MediaPipe AI 얼굴 랜드마크 추적 모델(468포인트) 초기화 중...",
    percent: 5,
  });

  const [maskImg, landmarker] = await Promise.all([
    loadHtmlImage(preset.svgDataUrl),
    getVideoFaceLandmarker(),
  ]);
  checkAbort();

  const video = document.createElement("video");
  video.src = sourceVideoUrl;
  video.playsInline = true;
  video.crossOrigin = "anonymous";
  video.preload = "auto";
  video.muted = false;

  await new Promise<void>((resolve, reject) => {
    const onLoaded = () => {
      video.removeEventListener("loadeddata", onLoaded);
      video.removeEventListener("error", onErr);
      resolve();
    };
    const onErr = () => {
      video.removeEventListener("loadeddata", onLoaded);
      video.removeEventListener("error", onErr);
      reject(new Error("원본 영상을 재생 스트림으로 로드하지 못했습니다."));
    };
    video.addEventListener("loadeddata", onLoaded);
    video.addEventListener("error", onErr);
  });
  checkAbort();

  const rawW = video.videoWidth || 1280;
  const rawH = video.videoHeight || 720;
  const maxDim = 1280;
  const scale = Math.min(1, maxDim / Math.max(rawW, rawH));
  const width = Math.max(2, Math.round((rawW * scale) / 2) * 2);
  const height = Math.max(2, Math.round((rawH * scale) / 2) * 2);
  const totalDuration =
    Number.isFinite(video.duration) && video.duration > 0
      ? Math.min(video.duration, 45)
      : 5;

  const outCanvas = document.createElement("canvas");
  outCanvas.width = width;
  outCanvas.height = height;
  const outCtx = outCanvas.getContext("2d");
  if (!outCtx) {
    throw new Error("합성 캔버스 컨텍스트를 생성할 수 없습니다.");
  }

  const scratchCanvas = document.createElement("canvas");
  const scratchCtx = scratchCanvas.getContext("2d")!;

  const canvasStream = outCanvas.captureStream(30);
  let audioCtx: AudioContext | null = null;
  const combinedTracks: MediaStreamTrack[] = [...canvasStream.getVideoTracks()];

  try {
    const AudioCtxCtor =
      window.AudioContext ||
      (window as unknown as { webkitAudioContext: typeof AudioContext })
        .webkitAudioContext;
    if (AudioCtxCtor) {
      audioCtx = new AudioCtxCtor();
      const sourceNode = audioCtx.createMediaElementSource(video);
      const destNode = audioCtx.createMediaStreamDestination();
      sourceNode.connect(destNode);
      for (const track of destNode.stream.getAudioTracks()) {
        combinedTracks.push(track);
      }
    }
  } catch {
    video.muted = true;
  }

  const mixedStream = new MediaStream(combinedTracks);
  const { mimeType, fileExtension } = pickSupportedRecorderMimeType();

  const chunks: Blob[] = [];
  const recorder = new MediaRecorder(mixedStream, {
    mimeType,
    videoBitsPerSecond: 5_000_000,
  });

  recorder.ondataavailable = (ev) => {
    if (ev.data && ev.data.size > 0) chunks.push(ev.data);
  };

  onProgress?.({
    stageLabel: `2단계: 프레임별 얼굴 위치·각도 추적 및 '${preset.nameKo}' 마스크 합성 중...`,
    percent: 12,
  });

  video.currentTime = 0;
  let lastTimestampMs = 0;
  let stopped = false;
  let prevBoxes: TrackedFaceBox[] = [];

  const recordingPromise = new Promise<Blob>((resolve, reject) => {
    recorder.onstop = () => {
      if (signal?.aborted) {
        reject(new DOMException("얼굴 추적 마스크 합성이 취소되었습니다.", "AbortError"));
        return;
      }
      const blob = new Blob(chunks, { type: mimeType });
      if (blob.size < 512) {
        reject(new Error("합성 영상 파일 생성에 실패했습니다."));
        return;
      }
      resolve(blob);
    };
    recorder.onerror = () => {
      reject(new Error("영상 인코딩(MediaRecorder) 중 오류가 발생했습니다."));
    };
  });

  const handleAbort = () => {
    stopped = true;
    video.pause();
    if (recorder.state !== "inactive") {
      try {
        recorder.stop();
      } catch {
        // ignore
      }
    }
  };
  signal?.addEventListener("abort", handleAbort, { once: true });

  recorder.start(200);

  try {
    await video.play();
  } catch {
    video.muted = true;
    await video.play();
  }

  await new Promise<void>((resolve) => {
    const finish = () => {
      if (stopped) return;
      stopped = true;
      video.pause();
      if (recorder.state !== "inactive") {
        recorder.stop();
      }
      resolve();
    };

    video.onended = finish;

    const processFrame = () => {
      if (stopped || signal?.aborted) {
        finish();
        return;
      }
      if (video.ended || video.currentTime >= totalDuration) {
        finish();
        return;
      }

      if (video.readyState >= 2) {
        outCtx.clearRect(0, 0, width, height);
        outCtx.drawImage(video, 0, 0, width, height);

        const nowMs = Math.max(
          lastTimestampMs + 1,
          Math.round(performance.now())
        );
        lastTimestampMs = nowMs;

        try {
          const detected = landmarker.detectForVideo(video, nowMs);
          const rawFaces = (detected.faceLandmarks ?? []).slice(
            0,
            settings.maxFaces
          );

          // Sort left-to-right by x so multi-face smoothing indices stay stable
          const computed = rawFaces
            .map((lm) =>
              computeFaceBoxFromLandmarks(lm, width, height, preset.anchor)
            )
            .filter((b): b is TrackedFaceBox => b !== null)
            .sort((a, b) => a.cx - b.cx);

          const smoothed = computed.map((box, idx) =>
            smoothFaceBox(prevBoxes[idx], box, settings.smoothingPct)
          );
          prevBoxes = smoothed;

          for (const box of smoothed) {
            if (settings.presetId === "pixel-mosaic") {
              drawPixelMosaicOverFace(
                outCtx,
                video,
                width,
                height,
                box,
                settings,
                scratchCanvas,
                scratchCtx
              );
            } else {
              drawTrackedMaskOverFace(outCtx, maskImg, box, settings);
            }
          }
        } catch {
          // Skip transient frame landmark error gracefully
        }

        const pct = Math.min(
          98,
          Math.max(12, Math.round(12 + (video.currentTime / totalDuration) * 86))
        );
        onProgress?.({
          stageLabel: `2단계: '${preset.nameKo}' 얼굴 추적 합성 중 (${video.currentTime.toFixed(1)}초 / ${totalDuration.toFixed(1)}초)`,
          percent: pct,
        });
      }

      if (typeof video.requestVideoFrameCallback === "function") {
        video.requestVideoFrameCallback(() => processFrame());
      } else {
        window.requestAnimationFrame(processFrame);
      }
    };

    if (typeof video.requestVideoFrameCallback === "function") {
      video.requestVideoFrameCallback(() => processFrame());
    } else {
      window.requestAnimationFrame(processFrame);
    }
  });

  signal?.removeEventListener("abort", handleAbort);
  const blob = await recordingPromise;

  for (const t of combinedTracks) t.stop();
  if (audioCtx) {
    void audioCtx.close().catch(() => {});
  }

  onProgress?.({
    stageLabel: "얼굴 추적 마스크 합성 완료! 비교 플레이어 준비 중...",
    percent: 100,
  });

  return {
    videoUrl: URL.createObjectURL(blob),
    mimeType,
    fileExtension,
    width,
    height,
    durationSec: Number(totalDuration.toFixed(1)),
    engineDetailLabel: `MediaPipe AI 얼굴 랜드마크 추적 · ${preset.nameKo}`,
  };
}
