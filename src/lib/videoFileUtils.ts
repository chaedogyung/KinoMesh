import type { UploadedSourceVideo } from "../types/composite";

export const MAX_SOURCE_VIDEO_BYTES = 60 * 1024 * 1024; // 60MB

export async function processUploadedVideoFile(
  file: File
): Promise<UploadedSourceVideo> {
  if (!file.type.startsWith("video/")) {
    throw new Error("영상 파일(MP4, WebM, MOV 등)만 업로드할 수 있습니다.");
  }
  if (file.size > MAX_SOURCE_VIDEO_BYTES) {
    throw new Error(
      "원본 영상 용량이 60MB를 초과합니다. 60MB 이하의 클립을 업로드해 주세요."
    );
  }

  const previewUrl = URL.createObjectURL(file);

  try {
    const meta = await extractVideoMetadataAndKeyframe(previewUrl);
    return {
      id: `vid-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
      file,
      fileName: file.name,
      mimeType: file.type || "video/mp4",
      sizeBytes: file.size,
      previewUrl,
      durationSec: meta.durationSec,
      width: meta.width,
      height: meta.height,
      keyframeDataUrl: meta.keyframeDataUrl,
      keyframeBase64: meta.keyframeBase64,
      keyframeMimeType: "image/jpeg",
    };
  } catch (err) {
    URL.revokeObjectURL(previewUrl);
    throw err;
  }
}

function extractVideoMetadataAndKeyframe(videoUrl: string): Promise<{
  durationSec: number;
  width: number;
  height: number;
  keyframeDataUrl: string;
  keyframeBase64: string;
}> {
  return new Promise((resolve, reject) => {
    const video = document.createElement("video");
    video.muted = true;
    video.playsInline = true;
    video.preload = "auto";
    video.src = videoUrl;

    let settled = false;
    const timeout = window.setTimeout(() => {
      if (!settled) {
        settled = true;
        reject(new Error("영상 메타데이터를 읽는 데 시간이 초과되었습니다."));
      }
    }, 15000);

    const cleanup = () => {
      window.clearTimeout(timeout);
      video.onloadeddata = null;
      video.onseeked = null;
      video.onerror = null;
    };

    const captureFrame = () => {
      if (settled) return;
      settled = true;
      cleanup();

      const width = video.videoWidth || 1280;
      const height = video.videoHeight || 720;
      const durationSec =
        Number.isFinite(video.duration) && video.duration > 0
          ? Number(video.duration.toFixed(2))
          : 4;

      const maxDim = 960;
      const scale = Math.min(1, maxDim / Math.max(width, height));
      const cw = Math.max(2, Math.round(width * scale));
      const ch = Math.max(2, Math.round(height * scale));

      const canvas = document.createElement("canvas");
      canvas.width = cw;
      canvas.height = ch;
      const ctx = canvas.getContext("2d");
      if (ctx) {
        ctx.drawImage(video, 0, 0, cw, ch);
      }
      const keyframeDataUrl = canvas.toDataURL("image/jpeg", 0.88);
      const keyframeBase64 = keyframeDataUrl.split(",")[1] || "";

      resolve({
        durationSec,
        width,
        height,
        keyframeDataUrl,
        keyframeBase64,
      });
    };

    video.onloadeddata = () => {
      const seekTarget =
        Number.isFinite(video.duration) && video.duration > 0.5 ? 0.25 : 0;
      if (seekTarget > 0) {
        video.onseeked = captureFrame;
        try {
          video.currentTime = seekTarget;
        } catch {
          captureFrame();
        }
      } else {
        captureFrame();
      }
    };

    video.onerror = () => {
      if (!settled) {
        settled = true;
        cleanup();
        reject(
          new Error(
            "브라우저에서 재생할 수 없는 영상 형식입니다. MP4(H.264) 또는 WebM 파일을 사용해 주세요."
          )
        );
      }
    };
  });
}

export function fileToBase64(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => {
      const result = typeof reader.result === "string" ? reader.result : "";
      const commaIdx = result.indexOf(",");
      resolve(commaIdx >= 0 ? result.slice(commaIdx + 1) : result);
    };
    reader.onerror = () =>
      reject(new Error("원본 영상 파일을 인코딩하는 중 오류가 발생했습니다."));
    reader.readAsDataURL(file);
  });
}

export function formatDurationKo(sec: number): string {
  if (!Number.isFinite(sec) || sec <= 0) return "0.0초";
  if (sec < 60) return `${sec.toFixed(1)}초`;
  const m = Math.floor(sec / 60);
  const s = Math.floor(sec % 60);
  return `${m}분 ${String(s).padStart(2, "0")}초`;
}
