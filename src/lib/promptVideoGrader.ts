import type { CompositeProgress, PromptVisualRecipe } from "../types/composite";

export function isPromptRecipeNonNeutral(
  recipe: PromptVisualRecipe | null | undefined
): boolean {
  if (!recipe) return false;
  return (
    Math.abs(recipe.brightness - 1) > 0.01 ||
    Math.abs(recipe.contrast - 1) > 0.01 ||
    Math.abs(recipe.saturate - 1) > 0.01 ||
    recipe.sepia > 0.01 ||
    Math.abs(recipe.hueRotateDeg) > 0.5 ||
    Boolean(recipe.tintColor) ||
    recipe.vignetteStrength > 0.01 ||
    recipe.softGlowStrength > 0.01
  );
}

export function buildCssFilterFromRecipe(recipe: PromptVisualRecipe): string {
  const parts: string[] = [];
  if (Math.abs(recipe.brightness - 1) > 0.005) {
    parts.push(`brightness(${recipe.brightness.toFixed(3)})`);
  }
  if (Math.abs(recipe.contrast - 1) > 0.005) {
    parts.push(`contrast(${recipe.contrast.toFixed(3)})`);
  }
  if (Math.abs(recipe.saturate - 1) > 0.005) {
    parts.push(`saturate(${recipe.saturate.toFixed(3)})`);
  }
  if (recipe.sepia > 0.005) {
    parts.push(`sepia(${recipe.sepia.toFixed(3)})`);
  }
  if (Math.abs(recipe.hueRotateDeg) > 0.5) {
    parts.push(`hue-rotate(${Math.round(recipe.hueRotateDeg)}deg)`);
  }
  return parts.length > 0 ? parts.join(" ") : "none";
}

export function applyPromptGradeToCanvas(
  ctx: CanvasRenderingContext2D,
  source: HTMLCanvasElement | HTMLImageElement | HTMLVideoElement,
  width: number,
  height: number,
  recipe: PromptVisualRecipe
) {
  ctx.save();
  ctx.filter = buildCssFilterFromRecipe(recipe);
  ctx.drawImage(source, 0, 0, width, height);
  ctx.restore();

  // Optional dreamy / beauty soft-glow bloom pass
  if (recipe.softGlowStrength > 0.01) {
    ctx.save();
    ctx.globalAlpha = Math.min(0.4, recipe.softGlowStrength);
    ctx.globalCompositeOperation = "screen";
    ctx.filter = "blur(10px) brightness(1.08)";
    ctx.drawImage(source, 0, 0, width, height);
    ctx.restore();
  }

  // Optional atmospheric color tint (visible color cast + subtle overlay)
  if (recipe.tintColor) {
    ctx.save();
    ctx.globalCompositeOperation = "source-over";
    ctx.fillStyle = recipe.tintColor;
    ctx.fillRect(0, 0, width, height);
    ctx.globalCompositeOperation = "overlay";
    ctx.fillStyle = recipe.tintColor;
    ctx.fillRect(0, 0, width, height);
    ctx.restore();
  }

  // Optional cinematic radial vignette
  if (recipe.vignetteStrength > 0.01) {
    ctx.save();
    const cx = width / 2;
    const cy = height / 2;
    const innerR = Math.min(width, height) * 0.34;
    const outerR = Math.hypot(cx, cy) * 1.04;
    const grad = ctx.createRadialGradient(cx, cy, innerR, cx, cy, outerR);
    grad.addColorStop(0, "rgba(0,0,0,0)");
    grad.addColorStop(
      1,
      `rgba(0,0,0,${Math.min(0.65, recipe.vignetteStrength).toFixed(3)})`
    );
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, width, height);
    ctx.restore();
  }
}

export async function applyPromptGradeToImageDataUrl(
  imageDataUrl: string,
  recipe: PromptVisualRecipe | null | undefined
): Promise<string> {
  if (!recipe || !isPromptRecipeNonNeutral(recipe)) {
    return imageDataUrl;
  }

  const img = await new Promise<HTMLImageElement>((resolve, reject) => {
    const el = new Image();
    el.crossOrigin = "anonymous";
    el.onload = () => resolve(el);
    el.onerror = () => reject(new Error("미리보기 이미지 로드 실패"));
    el.src = imageDataUrl;
  });

  const canvas = document.createElement("canvas");
  canvas.width = img.naturalWidth || 720;
  canvas.height = img.naturalHeight || 720;
  const ctx = canvas.getContext("2d");
  if (!ctx) return imageDataUrl;

  applyPromptGradeToCanvas(ctx, img, canvas.width, canvas.height, recipe);
  return canvas.toDataURL("image/jpeg", 0.92);
}

function pickRecorderMimeType(): {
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

export async function applyPromptGradeToVideo(params: {
  videoUrl: string;
  recipe: PromptVisualRecipe;
  signal?: AbortSignal;
  onProgress?: (progress: CompositeProgress) => void;
}): Promise<{
  videoUrl: string;
  mimeType: string;
  fileExtension: "webm" | "mp4";
}> {
  const { videoUrl, recipe, signal, onProgress } = params;

  const video = document.createElement("video");
  video.src = videoUrl;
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
      reject(new Error("프롬프트 색보정용 영상을 불러오지 못했습니다."));
    };
    video.addEventListener("loadeddata", onLoaded);
    video.addEventListener("error", onErr);
  });

  const width = Math.max(2, Math.round((video.videoWidth || 1280) / 2) * 2);
  const height = Math.max(2, Math.round((video.videoHeight || 720) / 2) * 2);
  const totalDuration =
    Number.isFinite(video.duration) && video.duration > 0 ? video.duration : 5;

  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d");
  if (!ctx) {
    throw new Error("프롬프트 보정 캔버스를 생성할 수 없습니다.");
  }

  const canvasStream = canvas.captureStream(30);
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
  const { mimeType, fileExtension } = pickRecorderMimeType();
  const chunks: Blob[] = [];
  const recorder = new MediaRecorder(mixedStream, {
    mimeType,
    videoBitsPerSecond: 5_000_000,
  });
  recorder.ondataavailable = (ev) => {
    if (ev.data && ev.data.size > 0) chunks.push(ev.data);
  };

  let stopped = false;
  const recordingPromise = new Promise<Blob>((resolve, reject) => {
    recorder.onstop = () => {
      if (signal?.aborted) {
        reject(new DOMException("프롬프트 보정이 취소되었습니다.", "AbortError"));
        return;
      }
      const blob = new Blob(chunks, { type: mimeType });
      if (blob.size < 512) {
        reject(new Error("프롬프트 보정 영상 생성에 실패했습니다."));
        return;
      }
      resolve(blob);
    };
    recorder.onerror = () => reject(new Error("영상 인코딩 오류가 발생했습니다."));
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

  video.currentTime = 0;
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
      if (recorder.state !== "inactive") recorder.stop();
      resolve();
    };
    video.onended = finish;

    const tick = () => {
      if (stopped || signal?.aborted || video.ended || video.currentTime >= totalDuration) {
        finish();
        return;
      }
      if (video.readyState >= 2) {
        ctx.clearRect(0, 0, width, height);
        applyPromptGradeToCanvas(ctx, video, width, height, recipe);
        const pct = Math.min(
          99,
          Math.max(88, Math.round(88 + (video.currentTime / totalDuration) * 11))
        );
        onProgress?.({
          stageLabel: `3단계: 프롬프트 스타일(${recipe.summaryKo}) 영상 반영 중 (${video.currentTime.toFixed(1)}초 / ${totalDuration.toFixed(1)}초)`,
          percent: pct,
        });
      }
      if (typeof video.requestVideoFrameCallback === "function") {
        video.requestVideoFrameCallback(() => tick());
      } else {
        window.requestAnimationFrame(tick);
      }
    };

    if (typeof video.requestVideoFrameCallback === "function") {
      video.requestVideoFrameCallback(() => tick());
    } else {
      window.requestAnimationFrame(tick);
    }
  });

  signal?.removeEventListener("abort", handleAbort);
  const blob = await recordingPromise;
  for (const t of combinedTracks) t.stop();
  if (audioCtx) void audioCtx.close().catch(() => {});

  return {
    videoUrl: URL.createObjectURL(blob),
    mimeType,
    fileExtension,
  };
}
