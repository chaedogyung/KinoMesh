import {
  FilesetResolver,
  ImageSegmenter,
  type ImageSegmenterResult,
} from "@mediapipe/tasks-vision";
import type {
  BackgroundReplaceSettings,
  CompositeProgress,
  ImageOverlaySettings,
} from "../types/composite";

let imageModeSegmenterPromise: Promise<ImageSegmenter> | null = null;
let videoModeSegmenterPromise: Promise<ImageSegmenter> | null = null;

async function createSegmenter(
  runningMode: "IMAGE" | "VIDEO"
): Promise<ImageSegmenter> {
  const vision = await FilesetResolver.forVisionTasks("/mediapipe/wasm");

  const commonOptions = {
    runningMode,
    outputCategoryMask: false,
    outputConfidenceMasks: true,
  } as const;

  try {
    return await ImageSegmenter.createFromOptions(vision, {
      baseOptions: {
        modelAssetPath: "/api/mediapipe/selfie_segmenter.tflite",
        delegate: "GPU",
      },
      ...commonOptions,
    });
  } catch {
    return await ImageSegmenter.createFromOptions(vision, {
      baseOptions: {
        modelAssetPath: "/api/mediapipe/selfie_segmenter.tflite",
        delegate: "CPU",
      },
      ...commonOptions,
    });
  }
}

export function getImageModeSegmenter(): Promise<ImageSegmenter> {
  if (!imageModeSegmenterPromise) {
    imageModeSegmenterPromise = createSegmenter("IMAGE").catch((err) => {
      imageModeSegmenterPromise = null;
      throw err;
    });
  }
  return imageModeSegmenterPromise;
}

export function getVideoModeSegmenter(): Promise<ImageSegmenter> {
  if (!videoModeSegmenterPromise) {
    videoModeSegmenterPromise = createSegmenter("VIDEO").catch((err) => {
      videoModeSegmenterPromise = null;
      throw err;
    });
  }
  return videoModeSegmenterPromise;
}

function loadHtmlImage(src: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => resolve(img);
    img.onerror = () =>
      reject(new Error("합성 이미지를 불러오지 못했습니다."));
    img.src = src;
  });
}

function computeAverageRgb(img: HTMLImageElement): { r: number; g: number; b: number } {
  const c = document.createElement("canvas");
  c.width = 24;
  c.height = 24;
  const ctx = c.getContext("2d");
  if (!ctx) return { r: 128, g: 128, b: 128 };
  ctx.drawImage(img, 0, 0, 24, 24);
  const data = ctx.getImageData(0, 0, 24, 24).data;
  let r = 0;
  let g = 0;
  let b = 0;
  const count = data.length / 4;
  for (let i = 0; i < data.length; i += 4) {
    r += data[i];
    g += data[i + 1];
    b += data[i + 2];
  }
  return {
    r: Math.round(r / count),
    g: Math.round(g / count),
    b: Math.round(b / count),
  };
}

function drawFittedImage(
  ctx: CanvasRenderingContext2D,
  img: HTMLImageElement,
  canvasW: number,
  canvasH: number,
  fitMode: "cover" | "contain"
) {
  const imgRatio = img.naturalWidth / Math.max(1, img.naturalHeight);
  const canvasRatio = canvasW / Math.max(1, canvasH);

  let drawW = canvasW;
  let drawH = canvasH;
  let offsetX = 0;
  let offsetY = 0;

  if (fitMode === "cover") {
    if (imgRatio > canvasRatio) {
      drawH = canvasH;
      drawW = canvasH * imgRatio;
      offsetX = (canvasW - drawW) / 2;
    } else {
      drawW = canvasW;
      drawH = canvasW / imgRatio;
      offsetY = (canvasH - drawH) / 2;
    }
  } else {
    if (imgRatio > canvasRatio) {
      drawW = canvasW;
      drawH = canvasW / imgRatio;
      offsetY = (canvasH - drawH) / 2;
    } else {
      drawH = canvasH;
      drawW = canvasH * imgRatio;
      offsetX = (canvasW - drawW) / 2;
    }
  }

  ctx.drawImage(img, offsetX, offsetY, drawW, drawH);
}

function drawOverlayImage(
  ctx: CanvasRenderingContext2D,
  img: HTMLImageElement,
  canvasW: number,
  canvasH: number,
  settings: ImageOverlaySettings
) {
  const maxBase = Math.min(canvasW, canvasH);
  const targetW = (maxBase * settings.scalePct) / 100;
  const aspect = img.naturalHeight / Math.max(1, img.naturalWidth);
  const targetH = targetW * aspect;

  const cx = (canvasW * settings.xPct) / 100;
  const cy = (canvasH * settings.yPct) / 100;

  ctx.save();
  ctx.globalAlpha = Math.max(0.05, Math.min(1, settings.opacityPct / 100));
  ctx.globalCompositeOperation = settings.blendMode;
  ctx.translate(cx, cy);
  ctx.rotate((settings.rotationDeg * Math.PI) / 180);
  ctx.drawImage(img, -targetW / 2, -targetH / 2, targetW, targetH);
  ctx.restore();
}

function writePersonAlphaMask(
  result: ImageSegmenterResult,
  maskCanvas: HTMLCanvasElement,
  maskCtx: CanvasRenderingContext2D,
  threshold: number
): boolean {
  const masks = result.confidenceMasks;
  if (!masks || masks.length === 0) return false;

  // Selfie segmenter outputs [background, person] when length >= 2, or [person] when length === 1
  const personMask = masks.length >= 2 ? masks[1] : masks[0];
  const mw = personMask.width;
  const mh = personMask.height;
  if (mw <= 0 || mh <= 0) return false;

  if (maskCanvas.width !== mw || maskCanvas.height !== mh) {
    maskCanvas.width = mw;
    maskCanvas.height = mh;
  }

  const floatData = personMask.getAsFloat32Array();
  const imgData = maskCtx.createImageData(mw, mh);
  const pixels = imgData.data;

  const low = Math.max(0.05, threshold - 0.14);
  const high = Math.min(0.95, threshold + 0.14);
  const range = Math.max(0.02, high - low);

  for (let i = 0, p = 0; i < floatData.length; i++, p += 4) {
    const conf = floatData[i];
    let alpha = 0;
    if (conf >= high) {
      alpha = 255;
    } else if (conf > low) {
      const t = (conf - low) / range;
      // Smoothstep curve for natural soft hair/shoulder boundaries
      const smooth = t * t * (3 - 2 * t);
      alpha = Math.round(smooth * 255);
    }
    pixels[p] = 255;
    pixels[p + 1] = 255;
    pixels[p + 2] = 255;
    pixels[p + 3] = alpha;
  }

  maskCtx.putImageData(imgData, 0, 0);
  return true;
}

interface CompositorScratchBuffers {
  maskCanvas: HTMLCanvasElement;
  maskCtx: CanvasRenderingContext2D;
  fgCanvas: HTMLCanvasElement;
  fgCtx: CanvasRenderingContext2D;
}

function createScratchBuffers(width: number, height: number): CompositorScratchBuffers {
  const maskCanvas = document.createElement("canvas");
  maskCanvas.width = 256;
  maskCanvas.height = 256;
  const maskCtx = maskCanvas.getContext("2d")!;

  const fgCanvas = document.createElement("canvas");
  fgCanvas.width = width;
  fgCanvas.height = height;
  const fgCtx = fgCanvas.getContext("2d")!;

  return { maskCanvas, maskCtx, fgCanvas, fgCtx };
}

function compositeFrame(params: {
  outCtx: CanvasRenderingContext2D;
  width: number;
  height: number;
  source: HTMLVideoElement | HTMLImageElement;
  compositeImg: HTMLImageElement;
  mode: "background-replace" | "image-overlay";
  bgSettings: BackgroundReplaceSettings;
  overlaySettings: ImageOverlaySettings;
  ambientRgb: { r: number; g: number; b: number };
  currentSec: number;
  segResult: ImageSegmenterResult | null;
  buffers: CompositorScratchBuffers;
}) {
  const {
    outCtx,
    width,
    height,
    source,
    compositeImg,
    mode,
    bgSettings,
    overlaySettings,
    ambientRgb,
    currentSec,
    segResult,
    buffers,
  } = params;

  outCtx.save();
  outCtx.clearRect(0, 0, width, height);

  if (mode === "background-replace") {
    // 1. Draw replacement background with optional depth blur
    outCtx.fillStyle = "#09090B";
    outCtx.fillRect(0, 0, width, height);
    outCtx.save();
    if (bgSettings.backgroundBlurPx > 0) {
      outCtx.filter = `blur(${bgSettings.backgroundBlurPx}px)`;
    }
    drawFittedImage(outCtx, compositeImg, width, height, bgSettings.fitMode);
    outCtx.restore();

    // 2. Extract moving person/subject using MediaPipe confidence mask
    const hasMask =
      segResult !== null &&
      writePersonAlphaMask(
        segResult,
        buffers.maskCanvas,
        buffers.maskCtx,
        bgSettings.maskThreshold
      );

    if (hasMask) {
      const { fgCtx, fgCanvas, maskCanvas } = buffers;
      fgCtx.save();
      fgCtx.clearRect(0, 0, width, height);
      fgCtx.globalCompositeOperation = "source-over";
      fgCtx.drawImage(source, 0, 0, width, height);

      // Subtle ambient color harmonization so foreground blends into new background lighting
      if (bgSettings.colorMatchPct > 0) {
        fgCtx.globalCompositeOperation = "soft-light";
        fgCtx.fillStyle = `rgba(${ambientRgb.r}, ${ambientRgb.g}, ${ambientRgb.b}, ${(
          (bgSettings.colorMatchPct / 100) *
          0.32
        ).toFixed(3)})`;
        fgCtx.fillRect(0, 0, width, height);
      }

      // Apply feathered AI person mask
      fgCtx.globalCompositeOperation = "destination-in";
      if (bgSettings.edgeFeatherPx > 0) {
        fgCtx.filter = `blur(${bgSettings.edgeFeatherPx}px)`;
      }
      fgCtx.drawImage(maskCanvas, 0, 0, width, height);
      fgCtx.restore();

      outCtx.drawImage(fgCanvas, 0, 0, width, height);
    } else {
      // Fallback if frame mask unavailable
      outCtx.drawImage(source, 0, 0, width, height);
    }
  } else {
    // Image Overlay Mode
    const isVisibleAtTime =
      currentSec >= overlaySettings.startSec - 0.05 &&
      currentSec <= overlaySettings.endSec + 0.05;

    // 1. Always draw original source video frame
    outCtx.drawImage(source, 0, 0, width, height);

    if (isVisibleAtTime) {
      if (overlaySettings.layerOrder === "behind-subject") {
        // Draw overlay first, then paste AI-segmented moving person back on top!
        drawOverlayImage(outCtx, compositeImg, width, height, overlaySettings);

        const hasMask =
          segResult !== null &&
          writePersonAlphaMask(
            segResult,
            buffers.maskCanvas,
            buffers.maskCtx,
            0.45
          );

        if (hasMask) {
          const { fgCtx, fgCanvas, maskCanvas } = buffers;
          fgCtx.save();
          fgCtx.clearRect(0, 0, width, height);
          fgCtx.globalCompositeOperation = "source-over";
          fgCtx.drawImage(source, 0, 0, width, height);
          fgCtx.globalCompositeOperation = "destination-in";
          if (overlaySettings.edgeFeatherPx > 0) {
            fgCtx.filter = `blur(${overlaySettings.edgeFeatherPx}px)`;
          }
          fgCtx.drawImage(maskCanvas, 0, 0, width, height);
          fgCtx.restore();

          outCtx.drawImage(fgCanvas, 0, 0, width, height);
        }
      } else {
        // Direct foreground overlay on top of source video
        drawOverlayImage(outCtx, compositeImg, width, height, overlaySettings);
      }
    }
  }

  outCtx.restore();
}

export async function renderCompositePreviewSnapshot(params: {
  canvas: HTMLCanvasElement;
  keyframeDataUrl: string;
  compositeImageUrl: string;
  mode: "background-replace" | "image-overlay";
  bgSettings: BackgroundReplaceSettings;
  overlaySettings: ImageOverlaySettings;
}): Promise<void> {
  const {
    canvas,
    keyframeDataUrl,
    compositeImageUrl,
    mode,
    bgSettings,
    overlaySettings,
  } = params;

  const [keyframeImg, compositeImg] = await Promise.all([
    loadHtmlImage(keyframeDataUrl),
    loadHtmlImage(compositeImageUrl),
  ]);

  const maxW = 720;
  const scale = Math.min(1, maxW / Math.max(1, keyframeImg.naturalWidth));
  const width = Math.max(2, Math.round(keyframeImg.naturalWidth * scale));
  const height = Math.max(2, Math.round(keyframeImg.naturalHeight * scale));

  canvas.width = width;
  canvas.height = height;
  const outCtx = canvas.getContext("2d");
  if (!outCtx) return;

  const needsAiMask =
    mode === "background-replace" ||
    (mode === "image-overlay" && overlaySettings.layerOrder === "behind-subject");

  let segResult: ImageSegmenterResult | null = null;
  if (needsAiMask) {
    const segmenter = await getImageModeSegmenter();
    segResult = segmenter.segment(keyframeImg);
  }

  try {
    const buffers = createScratchBuffers(width, height);
    const ambientRgb = computeAverageRgb(compositeImg);
    compositeFrame({
      outCtx,
      width,
      height,
      source: keyframeImg,
      compositeImg,
      mode,
      bgSettings,
      overlaySettings,
      ambientRgb,
      currentSec: Math.max(overlaySettings.startSec, 0.25),
      segResult,
      buffers,
    });
  } finally {
    segResult?.close();
  }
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

export async function renderCompositeVideoWithAiMatting(params: {
  sourceVideoUrl: string;
  compositeImageUrl: string;
  mode: "background-replace" | "image-overlay";
  bgSettings: BackgroundReplaceSettings;
  overlaySettings: ImageOverlaySettings;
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
  const {
    sourceVideoUrl,
    compositeImageUrl,
    mode,
    bgSettings,
    overlaySettings,
    signal,
    onProgress,
  } = params;

  const checkAbort = () => {
    if (signal?.aborted) {
      throw new DOMException("AI 영상 합성이 취소되었습니다.", "AbortError");
    }
  };

  checkAbort();

  const needsAiMask =
    mode === "background-replace" ||
    (mode === "image-overlay" && overlaySettings.layerOrder === "behind-subject");

  onProgress?.({
    stageLabel: needsAiMask
      ? "1단계: MediaPipe AI 인물 분리 신경망 모델 초기화 중..."
      : "1단계: 원본 영상 및 오버레이 이미지 레이어 준비 중...",
    percent: 4,
  });

  const [compositeImg, segmenter] = await Promise.all([
    loadHtmlImage(compositeImageUrl),
    needsAiMask ? getVideoModeSegmenter() : Promise.resolve(null),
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

  const buffers = createScratchBuffers(width, height);
  const ambientRgb = computeAverageRgb(compositeImg);

  // Build MediaStream with optional silent original-audio capture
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
      // Do NOT connect to audioCtx.destination so rendering runs silently
      for (const track of destNode.stream.getAudioTracks()) {
        combinedTracks.push(track);
      }
    }
  } catch {
    // Fallback to muted video-only recording if browser restricts audio routing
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
    if (ev.data && ev.data.size > 0) {
      chunks.push(ev.data);
    }
  };

  onProgress?.({
    stageLabel: needsAiMask
      ? "2단계: 프레임별 AI 인물 매팅 및 배경/레이어 실시간 합성 중..."
      : "2단계: 원본 영상 위에 이미지 오버레이 합성 인코딩 중...",
    percent: 10,
  });

  video.currentTime = 0;
  let lastTimestampMs = 0;
  let stopped = false;

  const recordingPromise = new Promise<Blob>((resolve, reject) => {
    recorder.onstop = () => {
      if (signal?.aborted) {
        reject(new DOMException("AI 영상 합성이 취소되었습니다.", "AbortError"));
        return;
      }
      const blob = new Blob(chunks, { type: mimeType });
      if (blob.size < 512) {
        reject(new Error("합성된 영상 파일 생성에 실패했습니다."));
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
    // Retry muted if autoplay policy blocks unmuted play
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

    const processNextFrame = () => {
      if (stopped || signal?.aborted) {
        finish();
        return;
      }
      if (video.ended || video.currentTime >= totalDuration) {
        finish();
        return;
      }

      if (video.readyState >= 2) {
        let segResult: ImageSegmenterResult | null = null;
        if (segmenter) {
          const nowMs = Math.max(
            lastTimestampMs + 1,
            Math.round(performance.now())
          );
          lastTimestampMs = nowMs;
          try {
            segResult = segmenter.segmentForVideo(video, nowMs);
          } catch {
            segResult = null;
          }
        }

        try {
          compositeFrame({
            outCtx,
            width,
            height,
            source: video,
            compositeImg,
            mode,
            bgSettings,
            overlaySettings,
            ambientRgb,
            currentSec: video.currentTime,
            segResult,
            buffers,
          });
        } finally {
          segResult?.close();
        }

        const pct = Math.min(
          98,
          Math.max(10, Math.round(10 + (video.currentTime / totalDuration) * 88))
        );
        onProgress?.({
          stageLabel: needsAiMask
            ? `2단계: AI 매팅 프레임 합성 중 (${video.currentTime.toFixed(1)}초 / ${totalDuration.toFixed(1)}초)`
            : `2단계: 이미지 오버레이 프레임 인코딩 중 (${video.currentTime.toFixed(1)}초 / ${totalDuration.toFixed(1)}초)`,
          percent: pct,
        });
      }

      if (typeof video.requestVideoFrameCallback === "function") {
        video.requestVideoFrameCallback(() => processNextFrame());
      } else {
        window.requestAnimationFrame(processNextFrame);
      }
    };

    if (typeof video.requestVideoFrameCallback === "function") {
      video.requestVideoFrameCallback(() => processNextFrame());
    } else {
      window.requestAnimationFrame(processNextFrame);
    }
  });

  signal?.removeEventListener("abort", handleAbort);

  const blob = await recordingPromise;

  // Cleanup audio context and tracks
  for (const t of combinedTracks) t.stop();
  if (audioCtx) {
    void audioCtx.close().catch(() => {});
  }

  onProgress?.({
    stageLabel: "합성 완료! 비교 플레이어 준비 중...",
    percent: 100,
  });

  const videoUrl = URL.createObjectURL(blob);
  return {
    videoUrl,
    mimeType,
    fileExtension,
    width,
    height,
    durationSec: Number(totalDuration.toFixed(1)),
    engineDetailLabel: needsAiMask
      ? "MediaPipe AI 신경망 매팅 · 온디바이스 실시간 합성"
      : "온디바이스 레이어 오버레이 합성",
  };
}
