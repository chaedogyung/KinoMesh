import express from "express";
import path from "path";
import { fileURLToPath } from "url";
import dotenv from "dotenv";
import { GoogleGenAI } from "@google/genai";
import { Client } from "@gradio/client";

dotenv.config();

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = Number(process.env.PORT) || 3000;
const isProd = process.env.NODE_ENV === "production";

interface VideoCacheEntry {
  buffer: Buffer;
  mimeType: string;
  createdAt: number;
}

const videoBufferCache = new Map<string, VideoCacheEntry>();
const VIDEO_CACHE_TTL_MS = 1000 * 60 * 30; // 30 minutes
const MAX_CACHED_VIDEOS = 12;

let cachedMediaPipeModel: Buffer | null = null;
const MEDIAPIPE_SELFIE_MODEL_URL =
  "https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_segmenter/float16/latest/selfie_segmenter.tflite";

let cachedFaceLandmarkerModel: Buffer | null = null;
const MEDIAPIPE_FACE_LANDMARKER_URL =
  "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task";

interface VideoErrorDiagnostics {
  executedEngine: string;
  providerTarget: string;
  authMode: string;
  isZeroGpuQuota?: boolean;
  rawDetail: string;
}

interface FreeVideoJobState {
  status: "in_progress" | "completed" | "failed";
  stageLabel: string;
  progressPercent?: number;
  optimizedPrompt: string;
  videoUrl?: string;
  mimeType?: string;
  usedSpaceId?: string;
  error?: string;
  diagnostics?: VideoErrorDiagnostics;
  createdAt: number;
}

const freeVideoJobs = new Map<string, FreeVideoJobState>();

function getRawHfToken(): string | undefined {
  const token = (
    process.env.HF_TOKEN ||
    process.env.HUGGINGFACE_TOKEN ||
    ""
  ).trim();
  return token.length > 0 ? token : undefined;
}

function getConfiguredHfToken(): string | undefined {
  const raw = getRawHfToken();
  return raw && raw.startsWith("hf_") ? raw : undefined;
}

function sanitizeErrorText(text: string): string {
  // Never leak tokens or keys if an upstream SDK echoes headers
  return text
    .replace(/hf_[A-Za-z0-9_-]{8,}/g, "hf_***")
    .replace(/AIza[A-Za-z0-9_-]{12,}/g, "AIza***")
    .trim();
}

function extractErrorText(err: unknown): string {
  if (!err) return "알 수 없는 오류";
  if (typeof err === "string") return sanitizeErrorText(err);
  if (err instanceof Error) {
    return sanitizeErrorText(err.message || err.name || "오류");
  }
  if (typeof err === "object") {
    const obj = err as Record<string, unknown>;
    const parts: string[] = [];
    for (const key of ["message", "title", "detail", "error", "stage"]) {
      const val = obj[key];
      if (typeof val === "string" && val.trim()) {
        parts.push(val.trim());
      } else if (val && typeof val === "object") {
        const nested = val as Record<string, unknown>;
        if (typeof nested.message === "string" && nested.message.trim()) {
          parts.push(nested.message.trim());
        }
      }
    }
    if (parts.length > 0) {
      return sanitizeErrorText(Array.from(new Set(parts)).join(" | "));
    }
    try {
      const json = JSON.stringify(err);
      if (json && json !== "{}") return sanitizeErrorText(json.slice(0, 500));
    } catch {
      // ignore circular JSON
    }
  }
  return sanitizeErrorText(String(err));
}

function isLocalLoopbackHost(hostname: string): boolean {
  const h = hostname.toLowerCase();
  return (
    h === "localhost" ||
    h === "127.0.0.1" ||
    h === "::1" ||
    h === "[::1]" ||
    h === "0.0.0.0" ||
    h.endsWith(".local")
  );
}

function isRemoteCloudServer(req?: express.Request): boolean {
  if (process.env.K_SERVICE || process.env.CLOUD_RUN_JOB) return true;
  const host = (req?.get("host") || "").toLowerCase();
  if (
    !host ||
    host.startsWith("localhost:") ||
    host === "localhost" ||
    host.startsWith("127.0.0.1:") ||
    host === "127.0.0.1" ||
    host.startsWith("[::1]")
  ) {
    return false;
  }
  return true;
}

function cacheVideoBuffer(id: string, buffer: Buffer, mimeType: string) {
  const now = Date.now();
  for (const [key, entry] of videoBufferCache.entries()) {
    if (now - entry.createdAt > VIDEO_CACHE_TTL_MS) {
      videoBufferCache.delete(key);
    }
  }
  while (videoBufferCache.size >= MAX_CACHED_VIDEOS) {
    const oldestKey = videoBufferCache.keys().next().value;
    if (!oldestKey) break;
    videoBufferCache.delete(oldestKey);
  }
  videoBufferCache.set(id, { buffer, mimeType, createdAt: now });
}

function cleanupOldFreeJobs() {
  const now = Date.now();
  for (const [key, job] of freeVideoJobs.entries()) {
    if (now - job.createdAt > VIDEO_CACHE_TTL_MS) {
      freeVideoJobs.delete(key);
    }
  }
}

function getGeminiClient(overrideApiKey?: string): GoogleGenAI | null {
  const apiKey = (overrideApiKey?.trim() || process.env.GEMINI_API_KEY?.trim() || "");
  if (!apiKey) return null;
  return new GoogleGenAI({
    apiKey,
    httpOptions: {
      headers: {
        "User-Agent": "aistudio-build",
      },
    },
  });
}

interface UploadedImagePayload {
  mimeType: string;
  base64Data: string;
  fileName?: string;
}

function formatGeminiErrorKorean(err: unknown): {
  status: number;
  message: string;
  rawDetail: string;
} {
  const raw = extractErrorText(err);
  const lower = raw.toLowerCase();

  if (
    lower.includes("permission_denied") ||
    lower.includes("api_key_invalid") ||
    lower.includes("api key not valid") ||
    lower.includes("unauthenticated") ||
    lower.includes("403")
  ) {
    return {
      status: 403,
      message:
        "Gemini Omni 1.2 Flash 유료 영상 모델을 실행할 권한이 없거나 유료 API 키가 설정되지 않았습니다. Settings > Secrets에 결제가 활성화된 GEMINI_API_KEY를 등록하거나 다른 영상 엔진을 선택해 주세요.",
      rawDetail: raw,
    };
  }

  if (
    lower.includes("resource_exhausted") ||
    lower.includes("quota") ||
    lower.includes("429") ||
    lower.includes("billing")
  ) {
    return {
      status: 429,
      message:
        "현재 등록된 GEMINI_API_KEY의 티어 제한 또는 할당량 초과로 Gemini Omni 1.2 Flash 영상 모델을 실행할 수 없습니다. 유료 결제 프로젝트 키를 사용하거나 외부 AI 영상 API를 선택해 주세요.",
      rawDetail: raw,
    };
  }

  if (
    lower.includes("safety") ||
    lower.includes("blocked") ||
    lower.includes("prohibited") ||
    lower.includes("policy")
  ) {
    return {
      status: 400,
      message:
        "AI 안전 정책 필터에 의해 해당 이미지 또는 프롬프트 조합의 영상 생성이 차단되었습니다. 표현을 조금 더 중립적인 동작 묘사로 수정해 다시 시도해 주세요.",
      rawDetail: raw,
    };
  }

  if (lower.includes("not_found") || lower.includes("404")) {
    return {
      status: 404,
      message:
        "요청한 Gemini 영상 생성 모델 또는 작업 ID를 찾을 수 없습니다.",
      rawDetail: raw,
    };
  }

  return {
    status: 500,
    message: raw
      ? `Gemini Omni 영상 생성 서버 오류: ${raw.slice(0, 260)}`
      : "Gemini Omni 영상 생성 중 알 수 없는 서버 오류가 발생했습니다.",
    rawDetail: raw || "알 수 없는 오류",
  };
}

async function optimizeKoreanPromptForVideo(
  ai: GoogleGenAI | null,
  images: UploadedImagePayload[],
  koreanPrompt: string,
  mode: "sequence" | "reference",
  durationSec: number
): Promise<string> {
  if (!ai) return koreanPrompt;
  try {
    const imageParts = images.map((img) => ({
      inlineData: {
        mimeType: img.mimeType || "image/jpeg",
        data: img.base64Data,
      },
    }));

    const multiImageContext =
      images.length === 1
        ? "There is 1 starting reference image. Preserve the exact subject identity, clothing, hair, lighting, and environment from the image, and animate the subject smoothly performing every physical motion described in the user's request."
        : mode === "sequence"
        ? `There are ${images.length} ordered images (start to end frames). Smoothly animate the transition from the first image to the last image while performing the requested motions.`
        : `There are ${images.length} reference images. Combine the visual elements, subject, and environment coherently into one cinematic shot performing the requested motions.`;

    const instruction = [
      "You are an expert AI video prompt director for image-to-video diffusion models (such as LTX-Video and Wan).",
      multiImageContext,
      `Target clip duration: ${durationSec} seconds.`,
      `User's prompt (Korean or English): "${koreanPrompt}"`,
      "Task: Rewrite the user's request into ONE single-paragraph, concrete, present-tense English visual description (3-4 sentences, 60-110 words).",
      "Rules:",
      "- Start by briefly anchoring the exact subject (appearance, clothing, posture) and setting already visible in the starting image.",
      "- Describe EVERY physical action, body movement, facial expression, and motion sequence requested by the user in clear chronological order using concrete present-tense verbs.",
      "- Explicitly specify the camera behavior (e.g., 'The camera remains steady at eye level' or 'The camera slowly pans...').",
      "- Keep lighting, anatomy, and environment consistent with the starting image.",
      "- Output ONLY pure English prose. No Korean characters, no quotes, no markdown, no bullet points, no meta-commentary.",
    ].join("\n");

    const res = await ai.models.generateContent({
      model: "gemini-3.5-flash-lite",
      contents: {
        parts: [...imageParts, { text: instruction }],
      },
    });

    const optimized = (res.text ?? "").trim().replace(/^["']|["']$/g, "");
    if (optimized.length >= 12) {
      console.log("[optimizeKoreanPromptForVideo] optimized:", optimized.slice(0, 220));
      return optimized;
    }
    return koreanPrompt;
  } catch (err) {
    console.warn(
      "[optimizeKoreanPromptForVideo] fallback to raw prompt:",
      err instanceof Error ? err.message : err
    );
    return koreanPrompt;
  }
}

async function optimizeCompositePromptForV2V(
  ai: GoogleGenAI | null,
  sourceKeyframe: UploadedImagePayload | null,
  referenceImage: UploadedImagePayload | null,
  koreanPrompt: string,
  durationSec: number
): Promise<string> {
  if (!ai) return koreanPrompt;
  try {
    const parts: Array<
      | { inlineData: { mimeType: string; data: string } }
      | { text: string }
    > = [];

    if (sourceKeyframe?.base64Data) {
      parts.push({
        inlineData: {
          mimeType: sourceKeyframe.mimeType || "image/jpeg",
          data: sourceKeyframe.base64Data,
        },
      });
    }
    if (referenceImage?.base64Data) {
      parts.push({
        inlineData: {
          mimeType: referenceImage.mimeType || "image/jpeg",
          data: referenceImage.base64Data,
        },
      });
    }

    const instruction = [
      "You are an expert AI video compositing and video-to-video director.",
      sourceKeyframe && referenceImage
        ? "Image 1 is a keyframe from the user's source video. Image 2 is the user's uploaded reference image (background, visual style, lighting, or overlay motif)."
        : referenceImage
        ? "The attached image is the user's uploaded visual reference."
        : "Transform the source video based on the user's request.",
      `Target clip duration: ${durationSec} seconds.`,
      `User's compositing instruction (Korean or English): "${koreanPrompt}"`,
      "Task: Write ONE concise, vivid English video-to-video compositing prompt (2-3 sentences).",
      "Rules:",
      "- Preserve the main subject's motion and composition from the source video while clearly describing how the reference image's environment, lighting, textures, or artistic style blends seamlessly into the video.",
      "- Keep motion smooth, realistic, and temporally consistent across frames.",
      "- Output ONLY the final English prompt text without quotes, bullet points, or markdown.",
    ].join("\n");

    parts.push({ text: instruction });

    const res = await ai.models.generateContent({
      model: "gemini-3.5-flash-lite",
      contents: { parts },
    });

    const optimized = (res.text ?? "").trim().replace(/^["']|["']$/g, "");
    return optimized.length >= 12 ? optimized : koreanPrompt;
  } catch (err) {
    console.warn(
      "[optimizeCompositePromptForV2V] fallback to raw prompt:",
      err instanceof Error ? err.message : err
    );
    return koreanPrompt;
  }
}

async function runFreeHfCompositeV2VJob(params: {
  jobId: string;
  sourceVideoBase64: string;
  sourceVideoMimeType: string;
  sourceKeyframe: UploadedImagePayload | null;
  referenceImage: UploadedImagePayload | null;
  optimizedPrompt: string;
  aspectRatio: "16:9" | "9:16";
  durationSec: number;
  fusionStrength: number;
}) {
  const {
    jobId,
    sourceVideoBase64,
    sourceVideoMimeType,
    sourceKeyframe,
    referenceImage,
    optimizedPrompt,
    aspectRatio,
    durationSec,
    fusionStrength,
  } = params;

  const hfToken = getConfiguredHfToken();
  const clientOptions = hfToken
    ? ({ token: hfToken as `hf_${string}` } as Parameters<
        typeof Client.connect
      >[1])
    : undefined;

  const errors: string[] = [];

  // Attempt 1: Lightricks/ltx-video-distilled (/video_to_video)
  try {
    const job = freeVideoJobs.get(jobId);
    if (!job) return;
    job.stageLabel =
      "2단계: LTX-Video 무료 GPU 서버(/video_to_video)에서 원본 영상과 참조 스타일을 AI 재합성 중입니다 (약 30초~2분 소요)...";

    const client = await Client.connect(
      "Lightricks/ltx-video-distilled",
      clientOptions
    );

    const videoBuf = Buffer.from(sourceVideoBase64, "base64");
    const ext = sourceVideoMimeType.includes("webm")
      ? "webm"
      : sourceVideoMimeType.includes("quicktime")
      ? "mov"
      : "mp4";
    const videoFile = new File([videoBuf], `source.${ext}`, {
      type: sourceVideoMimeType || "video/mp4",
    });

    const heightUi = aspectRatio === "9:16" ? 704 : 512;
    const widthUi = aspectRatio === "9:16" ? 512 : 704;
    const safeDuration = Math.max(2, Math.min(6, Number(durationSec) || 4));
    // Higher fusionStrength (0.2~0.9) => fewer rigid input frames so style/scene transforms more visibly
    const framesToUse = Math.max(
      9,
      Math.min(49, Math.round(9 + (1 - Math.max(0.2, Math.min(0.9, fusionStrength))) * 32))
    );

    const result = (await client.predict("/video_to_video", {
      prompt: optimizedPrompt,
      negative_prompt:
        "worst quality, flickering, inconsistent motion, blurry, jittery, distorted, artifact, watermark",
      input_image_filepath: null,
      input_video_filepath: { video: videoFile, subtitles: null },
      height_ui: heightUi,
      width_ui: widthUi,
      mode: "video-to-video",
      duration_ui: safeDuration,
      ui_frames_to_use: framesToUse,
      seed_ui: 42,
      randomize_seed: true,
      ui_guidance_scale: 1,
      improve_texture_flag: true,
    })) as { data?: unknown };

    const videoUrl = extractVideoUrlFromGradioPayload(result?.data);
    if (!videoUrl) {
      throw new Error("LTX-Video V2V 응답에서 생성된 영상 주소를 찾지 못했습니다.");
    }

    const headers: Record<string, string> = {};
    if (hfToken) headers.Authorization = `Bearer ${hfToken}`;
    const videoRes = await fetch(videoUrl, { headers });
    if (!videoRes.ok) {
      throw new Error(`합성된 MP4 다운로드 실패 (HTTP ${videoRes.status})`);
    }
    const arrayBuf = await videoRes.arrayBuffer();
    if (arrayBuf.byteLength < 1024) {
      throw new Error("생성된 영상 파일 크기가 비정상적으로 작습니다.");
    }
    const mimeType =
      videoRes.headers.get("content-type")?.split(";")[0] || "video/mp4";

    cacheVideoBuffer(
      jobId,
      Buffer.from(arrayBuf),
      mimeType.startsWith("video/") ? mimeType : "video/mp4"
    );

    const doneJob = freeVideoJobs.get(jobId);
    if (doneJob) {
      doneJob.status = "completed";
      doneJob.stageLabel = "AI 스타일 · 장면 재합성 완료";
      doneJob.videoUrl = `/api/video/gemini/media/${encodeURIComponent(jobId)}`;
      doneJob.mimeType = mimeType.startsWith("video/") ? mimeType : "video/mp4";
      doneJob.usedSpaceId = "Lightricks/ltx-video-distilled";
    }
    return;
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    console.warn("[free-hf-composite-v2v] LTX-Video failed:", msg);
    errors.push(`LTX-Video V2V: ${msg}`);
  }

  // Attempt 2: Fallback to Wan 2.2 keyframe + reference image synthesis if keyframe is available
  const fallbackImages: UploadedImagePayload[] = [];
  if (sourceKeyframe?.base64Data) fallbackImages.push(sourceKeyframe);
  if (referenceImage?.base64Data) fallbackImages.push(referenceImage);

  if (fallbackImages.length > 0) {
    try {
      const job = freeVideoJobs.get(jobId);
      if (!job) return;
      job.stageLabel =
        "LTX-Video 서버가 혼잡하여 백업 무료 서버(Wan 2.2 14B)로 키프레임·참조 이미지 기반 AI 합성을 진행 중입니다...";

      const generated = await callSingleFreeHfSpace({
        spaceId: "Upsampler/wan-2-2-14b-image-to-video",
        images: fallbackImages,
        prompt: optimizedPrompt,
        aspectRatio,
        durationSec,
        hfToken,
      });

      cacheVideoBuffer(jobId, generated.buffer, generated.mimeType);
      const doneJob = freeVideoJobs.get(jobId);
      if (doneJob) {
        doneJob.status = "completed";
        doneJob.stageLabel = "백업 무료 AI 서버 재합성 완료";
        doneJob.videoUrl = `/api/video/gemini/media/${encodeURIComponent(jobId)}`;
        doneJob.mimeType = generated.mimeType;
        doneJob.usedSpaceId = "Upsampler/wan-2-2-14b-image-to-video";
      }
      return;
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      console.warn("[free-hf-composite-v2v] Wan 2.2 fallback failed:", msg);
      errors.push(`Wan 2.2 백업: ${msg}`);
    }
  }

  const failedJob = freeVideoJobs.get(jobId);
  if (!failedJob) return;
  const combined = errors.join(" / ");
  const isQuotaError = /quota|zerogpu|limit|exceeded|too many|429|sign in/i.test(
    combined
  );
  failedJob.status = "failed";
  failedJob.error = isQuotaError
    ? "무료 공개 GPU(Hugging Face ZeroGPU)의 일일 할당량이 일시 소진되었습니다. 즉시 실행되는 'AI 배경 교체' 또는 '이미지 오버레이' 모드를 사용하거나 잠시 후 다시 시도해 주세요."
    : `무료 AI 스타일 재합성 서버 연결에 실패했습니다. (${combined.slice(0, 260)})`;
}

function extractVideoUrlFromGradioPayload(payload: unknown): string | null {
  if (!payload) return null;
  if (typeof payload === "string") {
    if (
      payload.startsWith("http://") ||
      payload.startsWith("https://")
    ) {
      return payload;
    }
    return null;
  }
  if (Array.isArray(payload)) {
    for (const item of payload) {
      const found = extractVideoUrlFromGradioPayload(item);
      if (found) return found;
    }
    return null;
  }
  if (typeof payload === "object") {
    const obj = payload as Record<string, unknown>;
    if (obj.video) {
      const found = extractVideoUrlFromGradioPayload(obj.video);
      if (found) return found;
    }
    if (typeof obj.url === "string" && obj.url.startsWith("http")) {
      return obj.url;
    }
    for (const val of Object.values(obj)) {
      const found = extractVideoUrlFromGradioPayload(val);
      if (found) return found;
    }
  }
  return null;
}

async function callSingleFreeHfSpace(params: {
  spaceId: "Upsampler/wan-2-2-14b-image-to-video" | "Lightricks/ltx-video-distilled";
  images: UploadedImagePayload[];
  prompt: string;
  aspectRatio: "16:9" | "9:16";
  durationSec: number;
  hfToken?: string;
}): Promise<{ buffer: Buffer; mimeType: string }> {
  const { spaceId, images, prompt, aspectRatio, durationSec, hfToken } = params;

  const clientOptions = hfToken
    ? ({ token: hfToken as `hf_${string}` } as Parameters<typeof Client.connect>[1])
    : undefined;

  const client = await Client.connect(spaceId, clientOptions);

  const firstBuf = Buffer.from(images[0].base64Data, "base64");
  const firstBlob = new Blob([firstBuf], {
    type: images[0].mimeType || "image/jpeg",
  });

  let endBlob: Blob | null = null;
  if (images.length >= 2) {
    const lastImg = images[images.length - 1];
    endBlob = new Blob([Buffer.from(lastImg.base64Data, "base64")], {
      type: lastImg.mimeType || "image/jpeg",
    });
  }

  let result: { data?: unknown };

  if (spaceId === "Upsampler/wan-2-2-14b-image-to-video") {
    const safeDuration = Math.max(3, Math.min(5, Number(durationSec) || 4));
    result = await client.predict("/generate_video", {
      input_image: firstBlob,
      prompt,
      steps: 6,
      negative_prompt:
        "blurry, distorted, deformed limbs, bad anatomy, extra fingers, low quality, static image, frozen frame, watermark, text",
      duration_seconds: safeDuration,
      guidance_scale: 1,
      guidance_scale_2: 1,
      seed: 42,
      randomize_seed: true,
      end_image: endBlob,
    });
  } else {
    // Lightricks/ltx-video-distilled
    const heightUi = aspectRatio === "9:16" ? 704 : 512;
    const widthUi = aspectRatio === "9:16" ? 512 : 704;
    const safeDuration = Math.max(2, Math.min(5, Number(durationSec) || 4));
    result = await client.predict("/image_to_video", {
      prompt,
      negative_prompt:
        "worst quality, inconsistent motion, blurry, jittery, distorted, static",
      input_image_filepath: firstBlob,
      input_video_filepath: null,
      height_ui: heightUi,
      width_ui: widthUi,
      mode: "image-to-video",
      duration_ui: safeDuration,
      ui_frames_to_use: 9,
      seed_ui: 42,
      randomize_seed: true,
      ui_guidance_scale: 1,
      improve_texture_flag: true,
    });
  }

  const videoUrl = extractVideoUrlFromGradioPayload(result?.data);
  if (!videoUrl) {
    throw new Error(`${spaceId} 응답에서 생성된 영상 파일 주소를 찾지 못했습니다.`);
  }

  const headers: Record<string, string> = {};
  if (hfToken) {
    headers.Authorization = `Bearer ${hfToken}`;
  }

  const videoRes = await fetch(videoUrl, { headers });
  if (!videoRes.ok) {
    throw new Error(`생성된 MP4 영상 다운로드 실패 (HTTP ${videoRes.status})`);
  }

  const arrayBuf = await videoRes.arrayBuffer();
  if (arrayBuf.byteLength < 1024) {
    throw new Error("생성된 영상 파일 크기가 비정상적으로 작습니다.");
  }

  const mimeType =
    videoRes.headers.get("content-type")?.split(";")[0] || "video/mp4";

  return {
    buffer: Buffer.from(arrayBuf),
    mimeType: mimeType.startsWith("video/") ? mimeType : "video/mp4",
  };
}

async function runFreeHfVideoJob(params: {
  jobId: string;
  pluginId: string;
  pluginName?: string;
  images: UploadedImagePayload[];
  optimizedPrompt: string;
  aspectRatio: "16:9" | "9:16";
  durationSec: number;
}) {
  const {
    jobId,
    pluginId,
    pluginName,
    images,
    optimizedPrompt,
    aspectRatio,
    durationSec,
  } = params;
  const rawHfToken = getRawHfToken();
  const hfToken = getConfiguredHfToken();
  const authMode = hfToken
    ? "HF_TOKEN 인증 적용됨"
    : rawHfToken
    ? "HF_TOKEN 형식 오류 (hf_로 시작하지 않아 익명 공용 모드로 실행)"
    : "익명 공용 IP (HF_TOKEN 미등록)";

  // Strictly execute ONLY the engine selected by the user (no silent cross-Space fallback masking errors)
  const spaceId:
    | "Upsampler/wan-2-2-14b-image-to-video"
    | "Lightricks/ltx-video-distilled" =
    pluginId === "ltx-hf-free"
      ? "Lightricks/ltx-video-distilled"
      : "Upsampler/wan-2-2-14b-image-to-video";

  const friendlySpace =
    spaceId === "Lightricks/ltx-video-distilled"
      ? "LTX-Video Fast 무료 GPU"
      : "Wan 2.2 14B 무료 GPU";
  const executedEngine = pluginName?.trim() || friendlySpace;

  const job = freeVideoJobs.get(jobId);
  if (!job) return;

  job.stageLabel = `2단계: ${executedEngine} (${spaceId}) 서버에 연결해 실제 AI 영상을 생성 중입니다 (약 30초~2분 소요)...`;

  try {
    const generated = await callSingleFreeHfSpace({
      spaceId,
      images,
      prompt: optimizedPrompt,
      aspectRatio,
      durationSec,
      hfToken,
    });

    cacheVideoBuffer(jobId, generated.buffer, generated.mimeType);
    const doneJob = freeVideoJobs.get(jobId);
    if (doneJob) {
      doneJob.status = "completed";
      doneJob.stageLabel = `${executedEngine} 실제 AI 영상 생성 완료`;
      doneJob.videoUrl = `/api/video/gemini/media/${encodeURIComponent(jobId)}`;
      doneJob.mimeType = generated.mimeType;
      doneJob.usedSpaceId = spaceId;
    }
    return;
  } catch (err) {
    const rawDetail = extractErrorText(err);
    console.warn(`[free-hf-video] ${spaceId} failed:`, rawDetail);

    const failedJob = freeVideoJobs.get(jobId);
    if (!failedJob) return;

    const isQuotaError =
      /quota|zerogpu|limit|exceeded|too many|429|sign in|gpu duration|daily/i.test(
        rawDetail
      );

    failedJob.status = "failed";
    failedJob.usedSpaceId = spaceId;
    failedJob.error = isQuotaError
      ? `${executedEngine} 실행 중 Hugging Face ZeroGPU 일일 무료 할당량이 초과되었습니다. Wan 2.1과 LTX-Video는 동일한 ZeroGPU 할당량을 공유하므로, 상단 엔진 선택기에서 독립 엔진(Gemini Omni 1.2 Flash 또는 외부 AI 영상 API)으로 전환해 사용해 주세요.`
      : `${executedEngine} (${spaceId}) 실행에 실패했습니다. 아래 원문 오류 사유를 확인하거나 다른 독립 엔진으로 전환해 주세요.`;
    failedJob.diagnostics = {
      executedEngine,
      providerTarget: spaceId,
      authMode,
      isZeroGpuQuota: isQuotaError,
      rawDetail,
    };
  }
}

async function extractVideoBufferFromOutput(
  outputVideo: { data?: string; uri?: string; mime_type?: string } | null | undefined,
  apiKey: string
): Promise<{ buffer: Buffer; mimeType: string } | null> {
  if (!outputVideo) return null;
  const mimeType = outputVideo.mime_type || "video/mp4";

  if (outputVideo.data) {
    return {
      buffer: Buffer.from(outputVideo.data, "base64"),
      mimeType,
    };
  }

  if (outputVideo.uri) {
    const res = await fetch(outputVideo.uri, {
      headers: {
        "x-goog-api-key": apiKey,
      },
    });
    if (!res.ok) {
      throw new Error(`생성된 영상 파일 다운로드 실패 (HTTP ${res.status})`);
    }
    const arrayBuf = await res.arrayBuffer();
    return {
      buffer: Buffer.from(arrayBuf),
      mimeType: res.headers.get("content-type")?.split(";")[0] || mimeType,
    };
  }

  return null;
}

async function createServer() {
  const app = express();
  app.use(express.json({ limit: "80mb" }));

  // Serve MediaPipe Tasks Vision WASM runtime locally (same-origin, zero CDN failures)
  const mediaPipeWasmDir = path.resolve(
    __dirname,
    "node_modules/@mediapipe/tasks-vision/wasm"
  );
  app.use("/mediapipe/wasm", express.static(mediaPipeWasmDir));

  // Same-origin cached proxy for official MediaPipe Selfie Segmenter TFLite model (~250KB)
  app.get("/api/mediapipe/selfie_segmenter.tflite", async (_req, res) => {
    try {
      if (!cachedMediaPipeModel) {
        const modelRes = await fetch(MEDIAPIPE_SELFIE_MODEL_URL);
        if (!modelRes.ok) {
          return res.status(502).json({
            error: `AI 매팅 모델 다운로드 실패 (HTTP ${modelRes.status})`,
          });
        }
        cachedMediaPipeModel = Buffer.from(await modelRes.arrayBuffer());
      }
      res.setHeader("Content-Type", "application/octet-stream");
      res.setHeader("Cache-Control", "public, max-age=86400");
      res.setHeader("Content-Length", String(cachedMediaPipeModel.length));
      return res.end(cachedMediaPipeModel);
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      return res.status(502).json({ error: `AI 매팅 모델 로드 오류: ${msg}` });
    }
  });

  // Same-origin cached proxy for official MediaPipe FaceLandmarker model (~3.7MB)
  app.get("/api/mediapipe/face_landmarker.task", async (_req, res) => {
    try {
      if (!cachedFaceLandmarkerModel) {
        const modelRes = await fetch(MEDIAPIPE_FACE_LANDMARKER_URL);
        if (!modelRes.ok) {
          return res.status(502).json({
            error: `얼굴 추적 모델 다운로드 실패 (HTTP ${modelRes.status})`,
          });
        }
        cachedFaceLandmarkerModel = Buffer.from(await modelRes.arrayBuffer());
      }
      res.setHeader("Content-Type", "application/octet-stream");
      res.setHeader("Cache-Control", "public, max-age=86400");
      res.setHeader("Content-Length", String(cachedFaceLandmarkerModel.length));
      return res.end(cachedFaceLandmarkerModel);
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      return res.status(502).json({ error: `얼굴 추적 모델 로드 오류: ${msg}` });
    }
  });

  const getLocalGpuBaseUrl = () =>
    (process.env.LOCAL_GPU_FACESWAP_URL || "http://127.0.0.1:8765").replace(
      /\/$/,
      ""
    );

  const probeLocalGpuHealth = async (timeoutMs = 5000) => {
    const base = getLocalGpuBaseUrl();
    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), timeoutMs);
    try {
      const r = await fetch(`${base}/health`, { signal: ctrl.signal });
      clearTimeout(timer);
      if (!r.ok) {
        return {
          reachable: false,
          baseUrl: base,
          gpuName: null as string | null,
          cudaAvailable: false,
          vramTotalMb: null as number | null,
          i2vAvailable: false,
          i2vModelLoaded: false,
          i2vModelId: null as string | null,
        };
      }
      const d = (await r.json().catch(() => ({}))) as {
        gpuName?: string | null;
        cudaAvailable?: boolean;
        vramTotalMb?: number | null;
        i2vAvailable?: boolean;
        i2vModelLoaded?: boolean;
        i2vModelId?: string | null;
      };
      return {
        reachable: true,
        baseUrl: base,
        gpuName: d.gpuName ?? null,
        cudaAvailable: Boolean(d.cudaAvailable),
        vramTotalMb: typeof d.vramTotalMb === "number" ? d.vramTotalMb : null,
        i2vAvailable: Boolean(d.i2vAvailable),
        i2vModelLoaded: Boolean(d.i2vModelLoaded),
        i2vModelId: d.i2vModelId ?? null,
      };
    } catch {
      clearTimeout(timer);
      return {
        reachable: false,
        baseUrl: base,
        gpuName: null as string | null,
        cudaAvailable: false,
        vramTotalMb: null as number | null,
        i2vAvailable: false,
        i2vModelLoaded: false,
        i2vModelId: null as string | null,
      };
    }
  };

  app.get("/api/health", async (req, res) => {
    const rawHfToken = getRawHfToken();
    const isLocal = !isRemoteCloudServer(req);
    const localGpu = isLocal
      ? await probeLocalGpuHealth()
      : {
          reachable: false,
          baseUrl: getLocalGpuBaseUrl(),
          gpuName: null,
          cudaAvailable: false,
          vramTotalMb: null,
          i2vAvailable: false,
          i2vModelLoaded: false,
          i2vModelId: null,
        };
    res.json({
      ok: true,
      hasGeminiKey: Boolean(process.env.GEMINI_API_KEY?.trim()),
      hasHfToken: Boolean(rawHfToken),
      hfTokenValidPrefix: Boolean(rawHfToken && rawHfToken.startsWith("hf_")),
      isLocalRuntime: isLocal,
      localGpu,
    });
  });

  // 0.0. Local PC NVIDIA RTX GPU Image-to-Video (via local-gpu/local_faceswap_server.py on 127.0.0.1:8765)
  app.post("/api/video/local-gpu/start", async (req, res) => {
    try {
      cleanupOldFreeJobs();

      if (isRemoteCloudServer(req)) {
        return res.status(400).json({
          error:
            "내 PC 그래픽카드(로컬 GPU) 엔진은 로컬 PC 실행 환경(localhost:3000)에서만 사용할 수 있습니다.",
          diagnostics: {
            executedEngine: "내 PC 그래픽카드 (로컬 RTX GPU)",
            providerTarget: getLocalGpuBaseUrl(),
            authMode: "로컬 실행 환경 필요",
            rawDetail: "Remote cloud runtime cannot access 127.0.0.1:8765.",
          },
        });
      }

      const {
        images,
        prompt,
        mode = "sequence",
        aspectRatio = "16:9",
        durationSec = 4,
        resolution = "720p",
      }: {
        images?: UploadedImagePayload[];
        prompt?: string;
        mode?: "sequence" | "reference";
        aspectRatio?: "16:9" | "9:16";
        durationSec?: number;
        resolution?: "720p" | "1080p";
      } = req.body ?? {};

      if (!Array.isArray(images) || images.length === 0 || images.length > 6) {
        return res.status(400).json({
          error: "이미지는 1장 이상 최대 6장까지 업로드해 주세요.",
        });
      }

      const trimmedPrompt = typeof prompt === "string" ? prompt.trim() : "";
      if (!trimmedPrompt) {
        return res.status(400).json({ error: "프롬프트를 입력해 주세요." });
      }

      const localGpuBase = getLocalGpuBaseUrl();
      const gpuHealth = await probeLocalGpuHealth(15000);
      if (!gpuHealth.reachable) {
        return res.status(503).json({
          error:
            "로컬 RTX GPU 서버(127.0.0.1:8765)가 실행되고 있지 않습니다. PowerShell에서 'local-gpu\\start_rtx_server.ps1'을 실행한 뒤 다시 시도해 주세요.",
          diagnostics: {
            executedEngine: "내 PC 그래픽카드 (로컬 RTX GPU)",
            providerTarget: `${localGpuBase}/image-to-video/start`,
            authMode: "로컬 GPU 서버 미실행",
            rawDetail: `Cannot reach ${localGpuBase}/health. Start local-gpu\\start_rtx_server.ps1 first.`,
          },
        });
      }

      if (!gpuHealth.i2vAvailable) {
        return res.status(503).json({
          error:
            "로컬 GPU 서버는 연결되었지만 CUDA PyTorch 또는 diffusers 영상 생성 패키지가 아직 준비되지 않았습니다. 'local-gpu\\start_rtx_server.ps1'을 다시 실행해 패키지를 설치해 주세요.",
          diagnostics: {
            executedEngine: "내 PC 그래픽카드 (로컬 RTX GPU)",
            providerTarget: `${localGpuBase}/image-to-video/start`,
            authMode: gpuHealth.cudaAvailable
              ? "diffusers 패키지 미설치"
              : "PyTorch CUDA 미감지",
            rawDetail: JSON.stringify(gpuHealth),
          },
        });
      }

      const safeAspect = aspectRatio === "9:16" ? "9:16" : "16:9";
      const safeDuration = Math.max(
        3,
        Math.min(10, Math.round(Number(durationSec) || 4))
      );
      const safeResolution = resolution === "1080p" ? "1080p" : "720p";

      // Optimize Korean prompt into English if GEMINI_API_KEY is available
      const ai = getGeminiClient();
      const optimizedPrompt = await optimizeKoreanPromptForVideo(
        ai,
        images,
        trimmedPrompt,
        mode,
        safeDuration
      );

      const jobId = `localgpu-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`;
      const gpuDisplay = gpuHealth.gpuName
        ? `${gpuHealth.gpuName}${gpuHealth.vramTotalMb ? ` (${gpuHealth.vramTotalMb}MB)` : ""}`
        : "Local RTX GPU";

      const job: FreeVideoJobState = {
        status: "in_progress",
        progressPercent: 5,
        stageLabel: `1단계: ${gpuDisplay} 서버로 이미지와 프롬프트를 전송 중...`,
        optimizedPrompt,
        usedSpaceId: gpuDisplay,
        createdAt: Date.now(),
      };
      freeVideoJobs.set(jobId, job);

      void (async () => {
        try {
          const startRes = await fetch(`${localGpuBase}/image-to-video/start`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              images,
              prompt: optimizedPrompt,
              aspectRatio: safeAspect,
              durationSec: safeDuration,
              resolution: safeResolution,
              mode,
            }),
          });

          if (!startRes.ok) {
            const errBody = await startRes.text().catch(() => "");
            throw new Error(
              `로컬 GPU 서버 작업 시작 실패 (HTTP ${startRes.status})${
                errBody ? `: ${errBody.slice(0, 260)}` : ""
              }`
            );
          }

          const startData = (await startRes.json()) as {
            jobId?: string;
            provider?: string;
            modelId?: string;
          };
          if (!startData.jobId) {
            throw new Error("로컬 GPU 서버에서 작업 ID를 반환하지 않았습니다.");
          }

          const gpuJobId = startData.jobId;
          let activeGpuLabel = startData.provider || gpuDisplay;
          const maxPolls = 1200; // up to 30 min (first-time model download + inference)

          for (let p = 0; p < maxPolls; p++) {
            await new Promise((r) => setTimeout(r, 1500));
            const stRes = await fetch(
              `${localGpuBase}/image-to-video/status/${encodeURIComponent(gpuJobId)}`
            );
            if (!stRes.ok) {
              throw new Error(`로컬 GPU 상태 조회 실패 (HTTP ${stRes.status})`);
            }
            const stData = (await stRes.json()) as {
              status?: string;
              percent?: number;
              stageLabel?: string;
              provider?: string;
              error?: string;
            };

            if (stData.provider) activeGpuLabel = stData.provider;
            if (stData.stageLabel) job.stageLabel = stData.stageLabel;
            if (typeof stData.percent === "number") {
              job.progressPercent = stData.percent;
            }

            if (stData.status === "completed") {
              const binRes = await fetch(
                `${localGpuBase}/image-to-video/result/${encodeURIComponent(gpuJobId)}`
              );
              if (!binRes.ok) {
                throw new Error(
                  `로컬 GPU 결과 영상 다운로드 실패 (HTTP ${binRes.status})`
                );
              }
              const outBuf = Buffer.from(await binRes.arrayBuffer());
              const outMime = "video/mp4";
              cacheVideoBuffer(jobId, outBuf, outMime);
              job.status = "completed";
              job.progressPercent = 100;
              job.stageLabel = `${activeGpuLabel} AI 영상 생성 완료!`;
              job.videoUrl = `/api/video/gemini/media/${encodeURIComponent(jobId)}`;
              job.mimeType = outMime;
              job.usedSpaceId = activeGpuLabel;
              return;
            }

            if (stData.status === "failed") {
              job.status = "failed";
              job.error =
                stData.error || "로컬 GPU 영상 생성 중 오류가 발생했습니다.";
              job.diagnostics = {
                executedEngine: "내 PC 그래픽카드 (로컬 RTX GPU)",
                providerTarget: `${localGpuBase}/image-to-video/start (${startData.modelId || "LTX-Video"})`,
                authMode: activeGpuLabel,
                rawDetail: stData.error || "Unknown local GPU error",
              };
              return;
            }
          }

          job.status = "failed";
          job.error =
            "로컬 GPU 영상 생성 대기 시간(30분)을 초과했습니다. 더 짧은 길이(4초)나 720p 해상도로 시도해 주세요.";
        } catch (err) {
          const rawDetail = extractErrorText(err);
          job.status = "failed";
          job.error = `로컬 RTX GPU 영상 생성 오류: ${rawDetail.slice(0, 260)}`;
          job.diagnostics = {
            executedEngine: "내 PC 그래픽카드 (로컬 RTX GPU)",
            providerTarget: `${localGpuBase}/image-to-video/start`,
            authMode: gpuDisplay,
            rawDetail,
          };
        }
      })();

      return res.json({
        jobId,
        status: "in_progress",
        optimizedPrompt,
        gpuName: gpuDisplay,
        modelId: gpuHealth.i2vModelId || "Lightricks/LTX-Video",
      });
    } catch (err) {
      const rawDetail = extractErrorText(err);
      return res.status(500).json({
        error: rawDetail || "로컬 GPU 영상 생성 요청을 시작하지 못했습니다.",
        diagnostics: {
          executedEngine: "내 PC 그래픽카드 (로컬 RTX GPU)",
          providerTarget: getLocalGpuBaseUrl(),
          authMode: "로컬 RTX GPU",
          rawDetail,
        },
      });
    }
  });

  app.get("/api/video/local-gpu/status/:jobId", (req, res) => {
    const jobId = req.params.jobId?.trim();
    const job = jobId ? freeVideoJobs.get(jobId) : undefined;
    if (!job) {
      return res.status(404).json({
        error: "진행 중인 로컬 GPU 영상 생성 작업을 찾을 수 없습니다.",
      });
    }
    return res.json({
      status: job.status,
      stageLabel: job.stageLabel,
      progressPercent: job.progressPercent,
      optimizedPrompt: job.optimizedPrompt,
      videoUrl: job.videoUrl,
      mimeType: job.mimeType,
      usedSpaceId: job.usedSpaceId,
      error: job.error,
      diagnostics: job.diagnostics,
    });
  });

  // 0. Free Auto-Connected Open-Source AI Video Generation (Wan 2.2 / LTX-Video via HF Spaces)
  app.post("/api/video/free/start", async (req, res) => {
    try {
      cleanupOldFreeJobs();

      const {
        pluginId = "wan21-hf-free",
        pluginName,
        images,
        prompt,
        mode = "sequence",
        aspectRatio = "16:9",
        durationSec = 4,
      }: {
        pluginId?: string;
        pluginName?: string;
        images?: UploadedImagePayload[];
        prompt?: string;
        mode?: "sequence" | "reference";
        aspectRatio?: "16:9" | "9:16";
        durationSec?: number;
      } = req.body ?? {};

      if (!Array.isArray(images) || images.length === 0 || images.length > 6) {
        return res.status(400).json({
          error: "이미지는 1장 이상 최대 6장까지 업로드해 주세요.",
        });
      }

      const trimmedPrompt = typeof prompt === "string" ? prompt.trim() : "";
      if (!trimmedPrompt) {
        return res.status(400).json({ error: "프롬프트를 입력해 주세요." });
      }

      const safeAspect = aspectRatio === "9:16" ? "9:16" : "16:9";
      const safeDuration = Math.max(3, Math.min(10, Math.round(Number(durationSec) || 4)));

      // Step 1: Optimize Korean motion prompt into vivid English using free-tier gemini-4-hydrogen (if key present)
      const ai = getGeminiClient();
      const optimizedPrompt = await optimizeKoreanPromptForVideo(
        ai,
        images,
        trimmedPrompt,
        mode,
        safeDuration
      );

      const jobId = `free-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`;
      const spaceId =
        pluginId === "ltx-hf-free"
          ? "Lightricks/ltx-video-distilled"
          : "Upsampler/wan-2-2-14b-image-to-video";
      freeVideoJobs.set(jobId, {
        status: "in_progress",
        stageLabel: `${pluginName || spaceId} GPU 서버 연결을 준비 중입니다...`,
        optimizedPrompt,
        usedSpaceId: spaceId,
        createdAt: Date.now(),
      });

      // Kick off background worker without blocking HTTP response
      void runFreeHfVideoJob({
        jobId,
        pluginId,
        pluginName,
        images,
        optimizedPrompt,
        aspectRatio: safeAspect,
        durationSec: safeDuration,
      });

      return res.json({
        jobId,
        status: "in_progress",
        optimizedPrompt,
        usedSpaceId: spaceId,
      });
    } catch (err) {
      const rawDetail = extractErrorText(err);
      return res.status(500).json({
        error: rawDetail || "무료 AI 영상 생성 요청을 시작하지 못했습니다.",
        diagnostics: {
          executedEngine: "Hugging Face ZeroGPU",
          providerTarget: "free/start",
          authMode: getConfiguredHfToken() ? "HF_TOKEN 적용" : "익명 공용 IP",
          rawDetail,
        },
      });
    }
  });

  app.get("/api/video/free/status/:jobId", (req, res) => {
    const jobId = req.params.jobId?.trim();
    const job = jobId ? freeVideoJobs.get(jobId) : undefined;
    if (!job) {
      return res.status(404).json({
        error: "진행 중인 무료 영상 생성 작업을 찾을 수 없습니다.",
      });
    }
    return res.json({
      status: job.status,
      stageLabel: job.stageLabel,
      optimizedPrompt: job.optimizedPrompt,
      videoUrl: job.videoUrl,
      mimeType: job.mimeType,
      usedSpaceId: job.usedSpaceId,
      error: job.error,
      diagnostics: job.diagnostics,
    });
  });

  // 0.5. Free Open-Source AI Video Compositing (Video-to-Video Style/Scene Fusion via LTX-Video ZeroGPU)
  app.post("/api/video/composite/free/start", async (req, res) => {
    try {
      cleanupOldFreeJobs();

      const {
        sourceVideoBase64,
        sourceVideoMimeType = "video/mp4",
        sourceKeyframe,
        referenceImage,
        prompt,
        aspectRatio = "16:9",
        durationSec = 4,
        fusionStrength = 0.65,
      }: {
        sourceVideoBase64?: string;
        sourceVideoMimeType?: string;
        sourceKeyframe?: UploadedImagePayload | null;
        referenceImage?: UploadedImagePayload | null;
        prompt?: string;
        aspectRatio?: "16:9" | "9:16";
        durationSec?: number;
        fusionStrength?: number;
      } = req.body ?? {};

      if (!sourceVideoBase64 || typeof sourceVideoBase64 !== "string") {
        return res.status(400).json({
          error: "원본 영상 파일 데이터가 필요합니다.",
        });
      }

      const trimmedPrompt = typeof prompt === "string" ? prompt.trim() : "";
      if (!trimmedPrompt) {
        return res.status(400).json({
          error: "합성 스타일 또는 장면 연출 프롬프트를 입력해 주세요.",
        });
      }

      const safeAspect = aspectRatio === "9:16" ? "9:16" : "16:9";
      const safeDuration = Math.max(2, Math.min(6, Math.round(Number(durationSec) || 4)));

      const ai = getGeminiClient();
      const optimizedPrompt = await optimizeCompositePromptForV2V(
        ai,
        sourceKeyframe ?? null,
        referenceImage ?? null,
        trimmedPrompt,
        safeDuration
      );

      const jobId = `comp-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`;
      freeVideoJobs.set(jobId, {
        status: "in_progress",
        stageLabel: "무료 AI 영상 합성 GPU 서버 연결을 준비 중입니다...",
        optimizedPrompt,
        createdAt: Date.now(),
      });

      void runFreeHfCompositeV2VJob({
        jobId,
        sourceVideoBase64,
        sourceVideoMimeType,
        sourceKeyframe: sourceKeyframe ?? null,
        referenceImage: referenceImage ?? null,
        optimizedPrompt,
        aspectRatio: safeAspect,
        durationSec: safeDuration,
        fusionStrength: Number(fusionStrength) || 0.65,
      });

      return res.json({
        jobId,
        status: "in_progress",
        optimizedPrompt,
      });
    } catch (err) {
      const message =
        err instanceof Error
          ? err.message
          : "무료 AI 영상 합성 요청을 시작하지 못했습니다.";
      return res.status(500).json({ error: message });
    }
  });

  app.get("/api/video/composite/free/status/:jobId", (req, res) => {
    const jobId = req.params.jobId?.trim();
    const job = jobId ? freeVideoJobs.get(jobId) : undefined;
    if (!job) {
      return res.status(404).json({
        error: "진행 중인 AI 영상 합성 작업을 찾을 수 없습니다.",
      });
    }
    return res.json({
      status: job.status,
      stageLabel: job.stageLabel,
      optimizedPrompt: job.optimizedPrompt,
      videoUrl: job.videoUrl,
      mimeType: job.mimeType,
      usedSpaceId: job.usedSpaceId,
      error: job.error,
    });
  });

  // 0.54. AI Prompt Interpreter for Face Swap Styling & Grading (Gemini 3.5 Flash-Lite + Fallback)
  app.post("/api/video/faceswap/interpret-prompt", async (req, res) => {
    const rawPrompt =
      typeof (req.body as { prompt?: unknown })?.prompt === "string"
        ? ((req.body as { prompt: string }).prompt || "").trim()
        : "";

    const fallbackInterpret = (text: string) => {
      const lower = text.toLowerCase();
      let brightness = 1;
      let contrast = 1;
      let saturate = 1;
      let sepia = 0;
      let hueRotateDeg = 0;
      let tintColor: string | null = null;
      let vignetteStrength = 0;
      let softGlowStrength = 0;
      let enableFaceEnhancer = true;
      const tags: string[] = [];

      if (/흑백|모노|느와르|black\s*and\s*white|mono|noir/i.test(lower)) {
        saturate = 0;
        contrast = 1.18;
        vignetteStrength = 0.32;
        tags.push("흑백 필름 톤");
      } else if (/사이버|네온|블루|차가|쿨|cyber|neon|cool|blue/i.test(lower)) {
        contrast = 1.12;
        saturate = 1.22;
        hueRotateDeg = -8;
        tintColor = "rgba(45, 130, 255, 0.14)";
        vignetteStrength = 0.24;
        tags.push("쿨 네온 톤");
      } else if (/골든|석양|따뜻|노을|웜|golden|sunset|warm/i.test(lower)) {
        brightness = 1.04;
        contrast = 1.08;
        saturate = 1.16;
        sepia = 0.16;
        tintColor = "rgba(255, 165, 80, 0.14)";
        vignetteStrength = 0.18;
        tags.push("따뜻한 골든아워 조명");
      } else if (/파스텔|화사|뷰티|뽀얗|밝게|pastel|bright|beauty|glow/i.test(lower)) {
        brightness = 1.1;
        contrast = 0.96;
        saturate = 1.06;
        softGlowStrength = 0.22;
        tintColor = "rgba(255, 220, 230, 0.1)";
        tags.push("화사한 뷰티 소프트 글로우");
      } else if (/빈티지|레트로|필름|아날로그|vintage|retro|film/i.test(lower)) {
        contrast = 1.06;
        saturate = 0.85;
        sepia = 0.28;
        vignetteStrength = 0.3;
        tags.push("빈티지 필름 감성");
      } else if (/시네마|영화|드라마틱|어둡|무드|cinematic|moody|dark/i.test(lower)) {
        brightness = 0.94;
        contrast = 1.18;
        saturate = 1.08;
        vignetteStrength = 0.32;
        tintColor = "rgba(20, 55, 90, 0.12)";
        tags.push("시네마틱 무드 조명");
      }

      if (/선명|고화질|스튜디오|또렷|sharp|studio|hd/i.test(lower)) {
        contrast = Math.max(contrast, 1.1);
        brightness = Math.max(brightness, 1.04);
        enableFaceEnhancer = true;
        tags.push("HD 선명 보정");
      }
      if (/부드럽|몽환|소프트|soft|dreamy/i.test(lower)) {
        softGlowStrength = Math.max(softGlowStrength, 0.2);
        tags.push("소프트 글로우");
      }

      return {
        summaryKo: tags.length > 0 ? tags.join(" · ") : "프롬프트 기반 자연 보정",
        enableFaceEnhancer,
        brightness,
        contrast,
        saturate,
        sepia,
        hueRotateDeg,
        tintColor,
        vignetteStrength,
        softGlowStrength,
      };
    };

    if (!rawPrompt) {
      return res.json({
        recipe: {
          summaryKo: "기본 자연 보정",
          enableFaceEnhancer: true,
          brightness: 1,
          contrast: 1,
          saturate: 1,
          sepia: 0,
          hueRotateDeg: 0,
          tintColor: null,
          vignetteStrength: 0,
          softGlowStrength: 0,
        },
        source: "default",
      });
    }

    const ai = getGeminiClient();
    if (!ai) {
      return res.json({ recipe: fallbackInterpret(rawPrompt), source: "fallback" });
    }

    try {
      const resp = await ai.models.generateContent({
        model: "gemini-3.5-flash-lite",
        contents: [
          `You are a professional film colorist and face-swap finishing director.`,
          `Convert the user's Korean/English face-swap styling prompt into a JSON color-grading & finishing recipe.`,
          `User prompt: "${rawPrompt}"`,
          `Return ONLY valid JSON with these exact keys:`,
          `- summaryKo: concise Korean summary (<= 36 chars) describing the applied look`,
          `- enableFaceEnhancer: boolean (true for sharp/clean/HD/beauty/studio, false only if user wants raw/lo-fi)`,
          `- brightness: number between 0.78 and 1.25 (1.0 = neutral)`,
          `- contrast: number between 0.82 and 1.32 (1.0 = neutral)`,
          `- saturate: number between 0.0 and 1.5 (1.0 = neutral, 0.0 = black & white)`,
          `- sepia: number between 0.0 and 0.6 (0.0 = none)`,
          `- hueRotateDeg: number between -25 and 25 (0 = neutral)`,
          `- tintColor: CSS rgba string with alpha 0.06..0.22 (e.g. "rgba(255, 165, 85, 0.14)") or null`,
          `- vignetteStrength: number between 0.0 and 0.48 (0.0 = none)`,
          `- softGlowStrength: number between 0.0 and 0.30 (0.0 = none)`,
        ].join("\n"),
        config: {
          responseMimeType: "application/json",
          temperature: 0.2,
        },
      });

      const parsed = JSON.parse(resp.text || "{}") as Record<string, unknown>;
      const clamp = (v: unknown, min: number, max: number, def: number) => {
        const n = Number(v);
        return Number.isFinite(n) ? Math.max(min, Math.min(max, n)) : def;
      };
      const tint =
        typeof parsed.tintColor === "string" &&
        /^rgba\(\s*\d+\s*,\s*\d+\s*,\s*\d+\s*,\s*0?\.\d+\s*\)$/i.test(
          parsed.tintColor.trim()
        )
          ? parsed.tintColor.trim()
          : null;

      return res.json({
        recipe: {
          summaryKo:
            typeof parsed.summaryKo === "string" && parsed.summaryKo.trim()
              ? parsed.summaryKo.trim().slice(0, 60)
              : fallbackInterpret(rawPrompt).summaryKo,
          enableFaceEnhancer:
            typeof parsed.enableFaceEnhancer === "boolean"
              ? parsed.enableFaceEnhancer
              : true,
          brightness: clamp(parsed.brightness, 0.78, 1.25, 1),
          contrast: clamp(parsed.contrast, 0.82, 1.32, 1),
          saturate: clamp(parsed.saturate, 0, 1.5, 1),
          sepia: clamp(parsed.sepia, 0, 0.6, 0),
          hueRotateDeg: clamp(parsed.hueRotateDeg, -25, 25, 0),
          tintColor: tint,
          vignetteStrength: clamp(parsed.vignetteStrength, 0, 0.48, 0),
          softGlowStrength: clamp(parsed.softGlowStrength, 0, 0.3, 0),
        },
        source: "gemini",
      });
    } catch (err) {
      console.warn(
        "[/api/video/faceswap/interpret-prompt] fallback:",
        extractErrorText(err)
      );
      return res.json({ recipe: fallbackInterpret(rawPrompt), source: "fallback" });
    }
  });

  // 0.55. Deep-Learning GPU Face Swap Preview (InsightFace InSwapper via tonyassi/face-swap)
  app.post("/api/video/faceswap/preview", async (req, res) => {
    try {
      const {
        sourceFaceBase64,
        sourceFaceMimeType = "image/jpeg",
        targetFrameBase64,
        targetFrameMimeType = "image/jpeg",
      }: {
        sourceFaceBase64?: string;
        sourceFaceMimeType?: string;
        targetFrameBase64?: string;
        targetFrameMimeType?: string;
      } = req.body ?? {};

      if (!sourceFaceBase64 || !targetFrameBase64) {
        return res.status(400).json({
          error: "인물 사진과 원본 영상 프레임 데이터가 모두 필요합니다.",
        });
      }

      // 1) Prefer Local RTX GPU Face-Swap Server if running on http://127.0.0.1:8765
      const localGpuBase = (
        process.env.LOCAL_GPU_FACESWAP_URL || "http://127.0.0.1:8765"
      ).replace(/\/$/, "");
      try {
        const probeCtrl = new AbortController();
        const probeTimer = setTimeout(() => probeCtrl.abort(), 600);
        const healthRes = await fetch(`${localGpuBase}/health`, {
          signal: probeCtrl.signal,
        });
        clearTimeout(probeTimer);
        if (healthRes.ok) {
          const localRes = await fetch(`${localGpuBase}/preview`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ sourceFaceBase64, targetFrameBase64 }),
          });
          if (localRes.ok) {
            const localData = (await localRes.json()) as {
              previewDataUrl?: string;
              provider?: string;
            };
            if (localData.previewDataUrl) {
              return res.json({
                previewDataUrl: localData.previewDataUrl,
                usedSpaceId: `로컬 RTX GPU (${localData.provider || "GPU"})`,
              });
            }
          }
        }
      } catch {
        // Local GPU server not running; fall through to Hugging Face free GPU
      }

      const hfToken = getConfiguredHfToken();
      const clientOptions = hfToken
        ? ({ token: hfToken as `hf_${string}` } as Parameters<typeof Client.connect>[1])
        : undefined;

      const client = await Client.connect("tonyassi/face-swap", clientOptions);

      const srcBlob = new Blob([Buffer.from(sourceFaceBase64, "base64")], {
        type: sourceFaceMimeType || "image/jpeg",
      });
      const dstBlob = new Blob([Buffer.from(targetFrameBase64, "base64")], {
        type: targetFrameMimeType || "image/jpeg",
      });

      const result = (await client.predict("/swap_faces", {
        src_img: srcBlob,
        dest_img: dstBlob,
      })) as { data?: unknown[] };

      const first = Array.isArray(result?.data) ? result.data[0] : null;
      const outUrl =
        typeof first === "string"
          ? first
          : first && typeof first === "object"
            ? String((first as { url?: string; path?: string }).url || "")
            : "";

      if (!outUrl || !outUrl.startsWith("http")) {
        return res.status(502).json({
          error: "딥러닝 얼굴 합성 미리보기 이미지를 반환받지 못했습니다.",
        });
      }

      const dlRes = await fetch(outUrl, {
        headers: hfToken ? { Authorization: `Bearer ${hfToken}` } : undefined,
      });
      if (!dlRes.ok) {
        return res.status(502).json({
          error: `미리보기 이미지 다운로드 실패 (HTTP ${dlRes.status})`,
        });
      }
      const outBuf = Buffer.from(await dlRes.arrayBuffer());
      const outMime = dlRes.headers.get("content-type") || "image/png";
      return res.json({
        previewDataUrl: `data:${outMime};base64,${outBuf.toString("base64")}`,
        usedSpaceId: "tonyassi/face-swap",
      });
    } catch (err) {
      const detail = extractErrorText(err);
      console.error("[/api/video/faceswap/preview] error:", detail);
      return res.status(502).json({
        error: `딥러닝 미리보기 생성 실패: ${detail.slice(0, 220)}`,
      });
    }
  });

  // 0.56. Deep-Learning GPU Video Face Swap (Sarvesh213/video-face-swap A10G + GFPGAN, fallback MarkoVidrih/video-face-swap)
  app.post("/api/video/faceswap/start", async (req, res) => {
    try {
      const {
        sourceFaceBase64,
        sourceFaceMimeType = "image/jpeg",
        sourceFaceFileName = "face.jpg",
        targetVideoBase64,
        targetVideoMimeType = "video/mp4",
        targetVideoFileName = "source.mp4",
        enableFaceEnhancer = true,
      }: {
        sourceFaceBase64?: string;
        sourceFaceMimeType?: string;
        sourceFaceFileName?: string;
        targetVideoBase64?: string;
        targetVideoMimeType?: string;
        targetVideoFileName?: string;
        enableFaceEnhancer?: boolean;
      } = req.body ?? {};

      if (!sourceFaceBase64 || !targetVideoBase64) {
        return res.status(400).json({
          error: "원본 영상과 합성할 인물 사진이 모두 필요합니다.",
        });
      }

      const jobId = `faceswap-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
      const job: FreeVideoJobState = {
        status: "in_progress",
        stageLabel: "1단계: 딥러닝 GPU 얼굴 합성 서버(NVIDIA A10G + GFPGAN)에 연결 중...",
        optimizedPrompt: enableFaceEnhancer
          ? "InsightFace + GFPGAN HD Face Restoration"
          : "InsightFace Neural Face Swap",
        createdAt: Date.now(),
      };
      freeVideoJobs.set(jobId, job);

      const hfToken = getConfiguredHfToken();
      const clientOptions = hfToken
        ? ({ token: hfToken as `hf_${string}` } as Parameters<typeof Client.connect>[1])
        : undefined;

      const faceBuffer = Buffer.from(sourceFaceBase64, "base64");
      const videoBuffer = Buffer.from(targetVideoBase64, "base64");
      const localGpuBase = (
        process.env.LOCAL_GPU_FACESWAP_URL || "http://127.0.0.1:8765"
      ).replace(/\/$/, "");

      void (async () => {
        // 0) Try Local GPU Server first if running (async job + live frame progress, no 5-min fetch timeout)
        let localGpuAccepted = false;
        try {
          const probeCtrl = new AbortController();
          const probeTimer = setTimeout(() => probeCtrl.abort(), 1500);
          const healthRes = await fetch(`${localGpuBase}/health`, {
            signal: probeCtrl.signal,
          });
          clearTimeout(probeTimer);
          if (healthRes.ok) {
            job.stageLabel =
              "2단계: 로컬 GPU 서버(127.0.0.1:8765)로 영상 전송 및 얼굴 합성 시작 중...";
            job.progressPercent = 10;
            const startRes = await fetch(`${localGpuBase}/swap-video/start`, {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({
                sourceFaceBase64,
                targetVideoBase64,
                targetVideoFileName,
              }),
            });
            if (startRes.ok) {
              const startData = (await startRes.json()) as {
                jobId?: string;
                provider?: string;
              };
              if (startData.jobId) {
                localGpuAccepted = true;
                const gpuJobId = startData.jobId;
                let gpuProvider = startData.provider || "GPU";

                // Poll local GPU server until completed or failed (up to 30 minutes)
                const maxLocalPolls = 1200; // 1200 * 1.5s = 30 min
                for (let p = 0; p < maxLocalPolls; p++) {
                  await new Promise((r) => setTimeout(r, 1500));
                  const stRes = await fetch(
                    `${localGpuBase}/swap-video/status/${encodeURIComponent(gpuJobId)}`
                  );
                  if (!stRes.ok) {
                    throw new Error(
                      `로컬 GPU 서버 상태 조회 실패 (HTTP ${stRes.status})`
                    );
                  }
                  const stData = (await stRes.json()) as {
                    status?: string;
                    percent?: number;
                    stageLabel?: string;
                    provider?: string;
                    error?: string;
                  };
                  if (stData.provider) gpuProvider = stData.provider;
                  if (stData.stageLabel) {
                    job.stageLabel = `2단계: ${stData.stageLabel}`;
                  }
                  if (typeof stData.percent === "number") {
                    job.progressPercent = stData.percent;
                  }

                  if (stData.status === "completed") {
                    const binRes = await fetch(
                      `${localGpuBase}/swap-video/result/${encodeURIComponent(gpuJobId)}`
                    );
                    if (!binRes.ok) {
                      throw new Error(
                        `로컬 GPU 결과 영상 다운로드 실패 (HTTP ${binRes.status})`
                      );
                    }
                    const outBuf = Buffer.from(await binRes.arrayBuffer());
                    const outMime = "video/mp4";
                    cacheVideoBuffer(jobId, outBuf, outMime);
                    job.status = "completed";
                    job.progressPercent = 100;
                    job.stageLabel = "로컬 GPU 얼굴 합성 완료!";
                    job.videoUrl = `/api/video/gemini/media/${encodeURIComponent(jobId)}`;
                    job.mimeType = outMime;
                    job.usedSpaceId = `로컬 GPU (${gpuProvider})`;
                    return;
                  }

                  if (stData.status === "failed") {
                    job.status = "failed";
                    job.error =
                      stData.error || "로컬 GPU 얼굴 합성 처리 중 오류가 발생했습니다.";
                    return;
                  }
                }

                job.status = "failed";
                job.error =
                  "로컬 GPU 얼굴 합성 대기 시간(30분)을 초과했습니다. 더 짧은 영상 클립으로 시도해 주세요.";
                return;
              }
            }
          }
        } catch (localErr) {
          if (localGpuAccepted) {
            job.status = "failed";
            job.error = `로컬 GPU 얼굴 합성 오류: ${extractErrorText(localErr)}`;
            return;
          }
          console.warn(
            "[faceswap] local GPU server not reachable, using HF cloud:",
            extractErrorText(localErr)
          );
        }
        const extractGradioFileUrl = (data: unknown): string => {
          const item = Array.isArray(data) ? data[0] : data;
          if (!item) return "";
          if (typeof item === "string" && item.startsWith("http")) return item;
          if (typeof item === "object") {
            const obj = item as {
              url?: string;
              video?: { url?: string };
              path?: string;
            };
            if (obj.url && obj.url.startsWith("http")) return obj.url;
            if (obj.video?.url && obj.video.url.startsWith("http")) return obj.video.url;
          }
          return "";
        };

        const spaces: Array<{
          id: string;
          label: string;
          run: (client: Awaited<ReturnType<typeof Client.connect>>) => Promise<{ data?: unknown[] }>;
        }> = [
          {
            id: "Sarvesh213/video-face-swap",
            label: "NVIDIA A10G GPU · InsightFace + GFPGAN",
            run: async (client) => {
              const faceFile = new File([faceBuffer], sourceFaceFileName, {
                type: sourceFaceMimeType || "image/jpeg",
              });
              const videoFile = new File([videoBuffer], targetVideoFileName, {
                type: targetVideoMimeType || "video/mp4",
              });
              return (await client.predict("/predict", {
                source_file: faceFile,
                target_file: videoFile,
                do_face_enhancer: Boolean(enableFaceEnhancer),
              })) as { data?: unknown[] };
            },
          },
          {
            id: "MarkoVidrih/video-face-swap",
            label: "InsightFace Video Face Swap (백업 서버)",
            run: async (client) => {
              const faceBlob = new Blob([faceBuffer], {
                type: sourceFaceMimeType || "image/jpeg",
              });
              const videoBlob = new Blob([videoBuffer], {
                type: targetVideoMimeType || "video/mp4",
              });
              return (await client.predict("/predict", [
                faceBlob,
                videoBlob,
              ])) as { data?: unknown[] };
            },
          },
        ];

        const errors: string[] = [];

        for (const sp of spaces) {
          try {
            job.stageLabel = `2단계: ${sp.id} (${sp.label})에서 프레임별 딥러닝 얼굴 합성 중... (영상 길이에 따라 30초~3분 소요)`;
            const client = await Client.connect(sp.id, clientOptions);
            const result = await sp.run(client);
            const outUrl = extractGradioFileUrl(result?.data);
            if (!outUrl) {
              throw new Error("합성 결과 영상 URL을 반환받지 못했습니다.");
            }

            job.stageLabel = "3단계: 합성 완료된 고화질 영상 다운로드 및 스트리밍 준비 중...";
            const dlRes = await fetch(outUrl, {
              headers: hfToken ? { Authorization: `Bearer ${hfToken}` } : undefined,
            });
            if (!dlRes.ok) {
              throw new Error(`결과 영상 다운로드 실패 (HTTP ${dlRes.status})`);
            }
            const outBuf = Buffer.from(await dlRes.arrayBuffer());
            if (outBuf.length < 1024) {
              throw new Error("다운로드된 영상 파일이 비어 있습니다.");
            }
            const outMime = dlRes.headers.get("content-type")?.includes("webm")
              ? "video/webm"
              : "video/mp4";

            cacheVideoBuffer(jobId, outBuf, outMime);
            job.status = "completed";
            job.stageLabel = "딥러닝 AI 얼굴 합성 완료!";
            job.videoUrl = `/api/video/gemini/media/${encodeURIComponent(jobId)}`;
            job.mimeType = outMime;
            job.usedSpaceId = sp.id;
            return;
          } catch (spErr) {
            const detail = extractErrorText(spErr);
            console.warn(`[faceswap] ${sp.id} failed:`, detail);
            errors.push(`${sp.id}: ${detail.slice(0, 140)}`);
          }
        }

        job.status = "failed";
        job.error = `딥러닝 GPU 얼굴 합성 서버 호출에 실패했습니다. (${errors.join(" / ")})`;
      })();

      return res.json({ jobId, status: job.status });
    } catch (err) {
      const detail = extractErrorText(err);
      return res.status(500).json({ error: detail || "얼굴 합성 작업을 시작하지 못했습니다." });
    }
  });

  app.get("/api/video/faceswap/status/:jobId", (req, res) => {
    const jobId = req.params.jobId?.trim();
    const job = jobId ? freeVideoJobs.get(jobId) : undefined;
    if (!job) {
      return res.status(404).json({
        error: "진행 중인 딥러닝 얼굴 합성 작업을 찾을 수 없습니다.",
      });
    }
    return res.json({
      status: job.status,
      stageLabel: job.stageLabel,
      progressPercent: job.progressPercent,
      videoUrl: job.videoUrl,
      mimeType: job.mimeType,
      usedSpaceId: job.usedSpaceId,
      error: job.error,
    });
  });

  // 0.6. External AI Video Composite API Proxy (ComfyUI / Custom GPU Webhook)
  app.post("/api/video/composite/external", async (req, res) => {
    try {
      const {
        endpointUrl,
        pluginName,
        compositeMode,
        sourceVideoBase64,
        sourceVideoMimeType = "video/mp4",
        sourceKeyframe,
        referenceImage,
        prompt = "",
        blendSettings,
      }: {
        endpointUrl?: string;
        pluginName?: string;
        compositeMode?: string;
        sourceVideoBase64?: string;
        sourceVideoMimeType?: string;
        sourceKeyframe?: UploadedImagePayload | null;
        referenceImage?: UploadedImagePayload | null;
        prompt?: string;
        blendSettings?: Record<string, unknown>;
      } = req.body ?? {};

      if (!endpointUrl || !endpointUrl.trim()) {
        return res.status(400).json({
          error: "외부 AI 영상 합성 API 엔드포인트 URL이 설정되어 있지 않습니다.",
        });
      }
      if (!sourceVideoBase64) {
        return res.status(400).json({ error: "원본 영상 파일 데이터가 필요합니다." });
      }

      let parsedUrl: URL;
      try {
        parsedUrl = new URL(endpointUrl.trim());
        if (parsedUrl.protocol !== "http:" && parsedUrl.protocol !== "https:") {
          return res.status(400).json({ error: "http 또는 https URL만 지원합니다." });
        }
      } catch {
        return res.status(400).json({ error: "유효한 엔드포인트 URL 형식이 아닙니다." });
      }

      const trimmedPrompt = typeof prompt === "string" ? prompt.trim() : "";
      const ai = getGeminiClient();
      const optimizedPrompt = trimmedPrompt
        ? await optimizeCompositePromptForV2V(
            ai,
            sourceKeyframe ?? null,
            referenceImage ?? null,
            trimmedPrompt,
            4
          )
        : "";

      const controller = new AbortController();
      const timer = setTimeout(() => controller.abort(), 120000);

      try {
        const upstream = await fetch(parsedUrl.toString(), {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            task: "video-composite",
            pluginName,
            compositeMode,
            prompt: optimizedPrompt || trimmedPrompt,
            originalPrompt: trimmedPrompt,
            sourceVideo: {
              mimeType: sourceVideoMimeType,
              data: sourceVideoBase64,
            },
            referenceImage: referenceImage
              ? {
                  mimeType: referenceImage.mimeType,
                  data: referenceImage.base64Data,
                  fileName: referenceImage.fileName,
                }
              : null,
            blendSettings: blendSettings ?? {},
          }),
          signal: controller.signal,
        });

        clearTimeout(timer);

        if (!upstream.ok) {
          const errText = await upstream.text().catch(() => "");
          return res.status(502).json({
            error: `${pluginName || "외부 합성 API"} 응답 오류 (HTTP ${upstream.status})${
              errText ? `: ${errText.slice(0, 180)}` : ""
            }`,
          });
        }

        const contentType = upstream.headers.get("content-type") || "";
        if (contentType.startsWith("video/")) {
          const buf = Buffer.from(await upstream.arrayBuffer());
          const mimeType = contentType.split(";")[0];
          const mediaId = `extc-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`;
          cacheVideoBuffer(mediaId, buf, mimeType);
          return res.json({
            videoUrl: `/api/video/gemini/media/${encodeURIComponent(mediaId)}`,
            mimeType,
            fileExtension: mimeType.includes("webm") ? "webm" : "mp4",
            optimizedPrompt,
          });
        }

        const data = (await upstream.json()) as {
          videoBase64?: string;
          videoUrl?: string;
          mimeType?: string;
        };

        if (data.videoBase64) {
          const mimeType = data.mimeType || "video/mp4";
          const buf = Buffer.from(data.videoBase64, "base64");
          const mediaId = `extc-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`;
          cacheVideoBuffer(mediaId, buf, mimeType);
          return res.json({
            videoUrl: `/api/video/gemini/media/${encodeURIComponent(mediaId)}`,
            mimeType,
            fileExtension: mimeType.includes("webm") ? "webm" : "mp4",
            optimizedPrompt,
          });
        }

        if (data.videoUrl) {
          return res.json({
            videoUrl: data.videoUrl,
            mimeType: data.mimeType || "video/mp4",
            fileExtension: (data.mimeType || "").includes("webm") ? "webm" : "mp4",
            optimizedPrompt,
          });
        }

        return res.status(502).json({
          error:
            "외부 합성 API 응답에 재생 가능한 영상 데이터(video/*, videoBase64 또는 videoUrl)가 없습니다.",
        });
      } catch (fetchErr) {
        clearTimeout(timer);
        const detail =
          fetchErr instanceof Error && fetchErr.name === "AbortError"
            ? "응답 시간 초과(120초)"
            : "외부 서버에 연결할 수 없습니다";
        return res.status(502).json({
          error: `${pluginName || "외부 합성 API"} (${parsedUrl.host}): ${detail}`,
        });
      }
    } catch (err) {
      const message =
        err instanceof Error
          ? err.message
          : "외부 합성 플러그인 요청 중 오류가 발생했습니다.";
      return res.status(500).json({ error: message });
    }
  });

  // 1. Start Real Gemini Omni 1.2 Flash Image-to-Video Generation (Async Background Job)
  app.post("/api/video/gemini/start", async (req, res) => {
    try {
      const {
        images,
        prompt,
        mode = "sequence",
        aspectRatio = "16:9",
        durationSec = 6,
        resolution = "720p",
        apiKey: bodyApiKey,
      }: {
        images?: UploadedImagePayload[];
        prompt?: string;
        mode?: "sequence" | "reference";
        aspectRatio?: "16:9" | "9:16";
        durationSec?: number;
        resolution?: "720p" | "1080p";
        apiKey?: string;
      } = req.body ?? {};

      if (!Array.isArray(images) || images.length === 0 || images.length > 6) {
        return res.status(400).json({
          error: "이미지는 1장 이상 최대 6장까지 업로드해 주세요.",
        });
      }

      const trimmedPrompt = typeof prompt === "string" ? prompt.trim() : "";
      if (!trimmedPrompt) {
        return res.status(400).json({ error: "프롬프트를 입력해 주세요." });
      }

      const headerApiKey =
        typeof req.headers["x-gemini-api-key"] === "string"
          ? req.headers["x-gemini-api-key"].trim()
          : "";
      const apiKey =
        (typeof bodyApiKey === "string" ? bodyApiKey.trim() : "") ||
        headerApiKey ||
        process.env.GEMINI_API_KEY?.trim() ||
        "";
      const ai = getGeminiClient(apiKey);
      if (!ai || !apiKey) {
        return res.status(400).json({
          error:
            "GEMINI_API_KEY가 설정되어 있지 않습니다. 화면에서 API 키를 입력하거나 .env 파일에 GEMINI_API_KEY를 등록해 주세요.",
          diagnostics: {
            executedEngine: "Gemini Omni 1.2 Flash",
            providerTarget: "gemini-omni-1.2-flash",
            authMode: "GEMINI_API_KEY 미등록",
            rawDetail: "Environment variable GEMINI_API_KEY is empty.",
          },
        });
      }

      const safeDuration = Math.max(3, Math.min(10, Math.round(Number(durationSec) || 6)));
      const safeAspect = aspectRatio === "9:16" ? "9:16" : "16:9";
      const safeResolution = resolution === "1080p" ? "1080p" : "720p";

      const optimizedPrompt = await optimizeKoreanPromptForVideo(
        ai,
        images,
        trimmedPrompt,
        mode,
        safeDuration
      );

      const inputParts: Array<
        | { type: "image"; mime_type: string; data: string }
        | { type: "text"; text: string }
      > = [
        ...images.map((img) => ({
          type: "image" as const,
          mime_type: img.mimeType || "image/jpeg",
          data: img.base64Data,
        })),
        {
          type: "text" as const,
          text: optimizedPrompt,
        },
      ];

      interface VideoInteractionResponse {
        id: string;
        status?: string;
        output_video?: { data?: string; uri?: string; mime_type?: string } | null;
      }

      const interaction = (await ai.interactions.create(
        {
          model: "gemini-omni-flash-preview",
          input: inputParts,
          background: true,
          store: true,
          stream: false,
          response_format: {
            type: "video",
            aspect_ratio: safeAspect,
            duration: `${safeDuration}s`,
            resolution: safeResolution,
          },
        } as Parameters<typeof ai.interactions.create>[0],
        { timeout: 120000 }
      )) as unknown as VideoInteractionResponse;

      const interactionId = interaction.id;
      const status = String(interaction.status || "in_progress");

      if (status === "completed") {
        const extracted = await extractVideoBufferFromOutput(
          interaction.output_video ?? null,
          apiKey
        );
        if (extracted) {
          cacheVideoBuffer(interactionId, extracted.buffer, extracted.mimeType);
          return res.json({
            interactionId,
            status: "completed",
            optimizedPrompt,
            videoUrl: `/api/video/gemini/media/${encodeURIComponent(interactionId)}`,
            mimeType: extracted.mimeType,
          });
        }
      }

      return res.json({
        interactionId,
        status,
        optimizedPrompt,
      });
    } catch (err) {
      const formatted = formatGeminiErrorKorean(err);
      console.error("[/api/video/gemini/start] error:", formatted.rawDetail);
      return res.status(formatted.status).json({
        error: formatted.message,
        diagnostics: {
          executedEngine: "Gemini Omni 1.2 Flash",
          providerTarget: "gemini-omni-1.2-flash (Google GenAI Interactions API)",
          authMode: "GEMINI_API_KEY 적용",
          rawDetail: formatted.rawDetail,
        },
      });
    }
  });

  // 2. Poll Real Gemini Omni 1.2 Flash Job Status
  app.get("/api/video/gemini/status/:interactionId", async (req, res) => {
    try {
      const interactionId = req.params.interactionId?.trim();
      if (!interactionId) {
        return res.status(400).json({ error: "유효한 작업 ID가 필요합니다." });
      }

      const existing = videoBufferCache.get(interactionId);
      if (existing) {
        return res.json({
          status: "completed",
          videoUrl: `/api/video/gemini/media/${encodeURIComponent(interactionId)}`,
          mimeType: existing.mimeType,
        });
      }

      const headerApiKey =
        typeof req.headers["x-gemini-api-key"] === "string"
          ? req.headers["x-gemini-api-key"].trim()
          : "";
      const apiKey = headerApiKey || process.env.GEMINI_API_KEY?.trim() || "";
      const ai = getGeminiClient(apiKey);
      if (!ai || !apiKey) {
        return res.status(400).json({ error: "GEMINI_API_KEY가 설정되어 있지 않습니다." });
      }

      const interaction = await ai.interactions.get(interactionId);
      const status = String(interaction.status || "in_progress");

      if (status === "completed") {
        const extracted = await extractVideoBufferFromOutput(
          interaction.output_video as { data?: string; uri?: string; mime_type?: string } | null,
          apiKey
        );
        if (!extracted) {
          const textFallback =
            typeof interaction.output_text === "string" && interaction.output_text.trim()
              ? interaction.output_text.trim()
              : "";
          return res.json({
            status: "failed",
            error: textFallback
              ? `영상 대신 텍스트 응답이 반환되었습니다: ${textFallback}`
              : "모델이 영상 데이터를 반환하지 않았습니다. 안전 정책 필터 또는 프롬프트를 확인해 주세요.",
          });
        }

        cacheVideoBuffer(interactionId, extracted.buffer, extracted.mimeType);
        return res.json({
          status: "completed",
          videoUrl: `/api/video/gemini/media/${encodeURIComponent(interactionId)}`,
          mimeType: extracted.mimeType,
        });
      }

      if (status === "failed" || status === "cancelled") {
        const errObj = (interaction as unknown as { error?: { message?: string } }).error;
        const formatted = formatGeminiErrorKorean(
          errObj?.message || "영상 생성 작업이 실패했습니다."
        );
        return res.json({
          status: "failed",
          error: formatted.message,
          diagnostics: {
            executedEngine: "Gemini Omni 1.2 Flash",
            providerTarget: "gemini-omni-1.2-flash (Google GenAI Interactions API)",
            authMode: "GEMINI_API_KEY 적용",
            rawDetail: formatted.rawDetail,
          },
        });
      }

      return res.json({ status: "in_progress" });
    } catch (err) {
      const formatted = formatGeminiErrorKorean(err);
      console.error("[/api/video/gemini/status] error:", formatted.rawDetail);
      return res.status(formatted.status).json({
        error: formatted.message,
        diagnostics: {
          executedEngine: "Gemini Omni 1.2 Flash",
          providerTarget: "gemini-omni-1.2-flash (Google GenAI Interactions API)",
          authMode: "GEMINI_API_KEY 적용",
          rawDetail: formatted.rawDetail,
        },
      });
    }
  });

  // 3. Stream Cached Real MP4 Video with Byte-Range Support
  app.get("/api/video/gemini/media/:mediaId", (req, res) => {
    const mediaId = req.params.mediaId?.trim();
    const cached = mediaId ? videoBufferCache.get(mediaId) : undefined;
    if (!cached) {
      return res.status(404).json({ error: "생성된 영상 캐시가 만료되었거나 존재하지 않습니다." });
    }

    const total = cached.buffer.length;
    const range = req.headers.range;

    res.setHeader("Content-Type", cached.mimeType);
    res.setHeader("Accept-Ranges", "bytes");
    res.setHeader("Cache-Control", "private, max-age=1800");

    if (range) {
      const parts = range.replace(/bytes=/, "").split("-");
      const start = parseInt(parts[0], 10);
      const end = parts[1] ? parseInt(parts[1], 10) : total - 1;
      if (isNaN(start) || start >= total || end >= total || start > end) {
        res.status(416).setHeader("Content-Range", `bytes */${total}`).end();
        return;
      }
      const chunkSize = end - start + 1;
      res.status(206);
      res.setHeader("Content-Range", `bytes ${start}-${end}/${total}`);
      res.setHeader("Content-Length", String(chunkSize));
      res.end(cached.buffer.subarray(start, end + 1));
      return;
    }

    res.setHeader("Content-Length", String(total));
    res.end(cached.buffer);
  });

  // 3.5. External Endpoint Connectivity Probe
  app.post("/api/video/external-plugin/test", async (req, res) => {
    const { endpointUrl } = (req.body ?? {}) as { endpointUrl?: string };
    const trimmed = typeof endpointUrl === "string" ? endpointUrl.trim() : "";
    if (!trimmed) {
      return res.status(400).json({
        ok: false,
        message: "엔드포인트 URL을 먼저 입력해 주세요.",
      });
    }

    let parsedUrl: URL;
    try {
      parsedUrl = new URL(trimmed);
      if (parsedUrl.protocol !== "http:" && parsedUrl.protocol !== "https:") {
        return res.status(400).json({
          ok: false,
          message: "http:// 또는 https:// 형식의 URL만 지원합니다.",
        });
      }
    } catch {
      return res.status(400).json({
        ok: false,
        message: "올바른 URL 형식이 아닙니다.",
      });
    }

    if (isLocalLoopbackHost(parsedUrl.hostname) && isRemoteCloudServer(req)) {
      return res.status(400).json({
        ok: false,
        isLocalOnly: true,
        message: `클라우드 환경에서는 로컬 주소(${parsedUrl.host})에 접속할 수 없습니다. PC에서 소스를 직접 실행(localhost:3000)하거나 Cloudflare Tunnel·ngrok 공개 HTTPS 주소를 입력해 주세요.`,
      });
    }

    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 8000);
    try {
      const probe = await fetch(parsedUrl.toString(), {
        method: "OPTIONS",
        signal: controller.signal,
      }).catch(() =>
        fetch(parsedUrl.toString(), {
          method: "HEAD",
          signal: controller.signal,
        })
      );
      clearTimeout(timer);
      return res.json({
        ok: true,
        status: probe.status,
        host: parsedUrl.host,
        message: `${parsedUrl.host} 서버 응답 확인됨 (HTTP ${probe.status})`,
      });
    } catch (err) {
      clearTimeout(timer);
      const raw = extractErrorText(err);
      return res.status(502).json({
        ok: false,
        host: parsedUrl.host,
        message: `${parsedUrl.host} 서버에 연결하지 못했습니다. (${raw.slice(0, 160)})`,
      });
    }
  });

  // 4. External AI Video API / Webhook Proxy (with Automatic Korean->English Prompt Optimization)
  app.post("/api/video/external-plugin", async (req, res) => {
    try {
      const {
        endpointUrl,
        pluginName,
        prompt,
        images,
        aspectRatio = "16:9",
        durationSec = 6,
        resolution = "720p",
        mode = "sequence",
      }: {
        endpointUrl?: string;
        pluginName?: string;
        prompt?: string;
        images?: UploadedImagePayload[];
        aspectRatio?: string;
        durationSec?: number;
        resolution?: string;
        mode?: "sequence" | "reference";
      } = req.body ?? {};

      const engineLabel = pluginName?.trim() || "외부 AI 영상 API";

      if (!endpointUrl || typeof endpointUrl !== "string" || !endpointUrl.trim()) {
        return res.status(400).json({
          error: "외부 AI 영상 API 엔드포인트 URL이 설정되어 있지 않습니다.",
          diagnostics: {
            executedEngine: engineLabel,
            providerTarget: "미설정",
            authMode: "외부 엔드포인트 URL 필요",
            rawDetail: "endpointUrl is empty.",
          },
        });
      }

      const trimmedPrompt = typeof prompt === "string" ? prompt.trim() : "";
      if (!trimmedPrompt) {
        return res.status(400).json({ error: "프롬프트를 입력해 주세요." });
      }

      if (!Array.isArray(images) || images.length === 0 || images.length > 6) {
        return res.status(400).json({
          error: "이미지는 1장 이상 최대 6장까지 업로드해 주세요.",
        });
      }

      let parsedUrl: URL;
      try {
        parsedUrl = new URL(endpointUrl.trim());
        if (parsedUrl.protocol !== "http:" && parsedUrl.protocol !== "https:") {
          return res.status(400).json({
            error: "http 또는 https URL만 지원합니다.",
            diagnostics: {
              executedEngine: engineLabel,
              providerTarget: endpointUrl.trim(),
              authMode: "외부 엔드포인트",
              rawDetail: `Unsupported protocol: ${parsedUrl.protocol}`,
            },
          });
        }
      } catch {
        return res.status(400).json({
          error: "유효한 엔드포인트 URL 형식이 아닙니다.",
          diagnostics: {
            executedEngine: engineLabel,
            providerTarget: endpointUrl.trim(),
            authMode: "외부 엔드포인트",
            rawDetail: "Invalid URL format.",
          },
        });
      }

      if (isLocalLoopbackHost(parsedUrl.hostname) && isRemoteCloudServer(req)) {
        return res.status(400).json({
          error: `${engineLabel}에 설정된 주소(${parsedUrl.host})는 내 PC 내부 로컬 주소이므로 클라우드 서버에서는 접속할 수 없습니다. 소스를 다운로드해 로컬 IDE에서 실행하거나 Cloudflare Tunnel·ngrok 공개 HTTPS 주소를 입력해 주세요.`,
          diagnostics: {
            executedEngine: engineLabel,
            providerTarget: parsedUrl.toString(),
            authMode: "로컬 루프백 주소 (클라우드 접근 불가)",
            rawDetail: `Loopback host "${parsedUrl.hostname}" is unreachable from the remote cloud server. Run locally via npm run dev to connect directly.`,
          },
        });
      }

      const ai = getGeminiClient();
      const optimizedPrompt = await optimizeKoreanPromptForVideo(
        ai,
        images,
        trimmedPrompt,
        mode,
        Number(durationSec) || 6
      );

      const controller = new AbortController();
      const timer = setTimeout(() => controller.abort(), 120000);

      try {
        const upstream = await fetch(parsedUrl.toString(), {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            pluginName: engineLabel,
            prompt: optimizedPrompt,
            originalPrompt: trimmedPrompt,
            mode,
            aspectRatio,
            durationSec,
            resolution,
            images: images.map((img) => ({
              mimeType: img.mimeType,
              data: img.base64Data,
              fileName: img.fileName,
            })),
          }),
          signal: controller.signal,
        });

        clearTimeout(timer);

        if (!upstream.ok) {
          const errText = sanitizeErrorText(
            await upstream.text().catch(() => "")
          );
          return res.status(502).json({
            error: `${engineLabel} (${parsedUrl.host}) 서버가 오류를 반환했습니다 (HTTP ${upstream.status}).`,
            diagnostics: {
              executedEngine: engineLabel,
              providerTarget: parsedUrl.toString(),
              authMode: "외부 엔드포인트 POST",
              rawDetail: errText
                ? `HTTP ${upstream.status}: ${errText.slice(0, 420)}`
                : `HTTP ${upstream.status} ${upstream.statusText}`,
            },
          });
        }

        const contentType = upstream.headers.get("content-type") || "";
        if (contentType.startsWith("video/")) {
          const buf = Buffer.from(await upstream.arrayBuffer());
          const mimeType = contentType.split(";")[0];
          const mediaId = `ext-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`;
          cacheVideoBuffer(mediaId, buf, mimeType);
          return res.json({
            videoUrl: `/api/video/gemini/media/${encodeURIComponent(mediaId)}`,
            mimeType,
            fileExtension: mimeType.includes("webm") ? "webm" : "mp4",
            optimizedPrompt,
          });
        }

        const data = (await upstream.json()) as {
          videoBase64?: string;
          videoUrl?: string;
          video_url?: string;
          video?: { url?: string };
          output?: string | string[];
          mimeType?: string;
        };

        if (data.videoBase64) {
          const mimeType = data.mimeType || "video/mp4";
          const buf = Buffer.from(data.videoBase64, "base64");
          const mediaId = `ext-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`;
          cacheVideoBuffer(mediaId, buf, mimeType);
          return res.json({
            videoUrl: `/api/video/gemini/media/${encodeURIComponent(mediaId)}`,
            mimeType,
            fileExtension: mimeType.includes("webm") ? "webm" : "mp4",
            optimizedPrompt,
          });
        }

        const resolvedVideoUrl =
          data.videoUrl ||
          data.video_url ||
          data.video?.url ||
          (typeof data.output === "string"
            ? data.output
            : Array.isArray(data.output) && typeof data.output[0] === "string"
            ? data.output[0]
            : undefined);

        if (resolvedVideoUrl) {
          return res.json({
            videoUrl: resolvedVideoUrl,
            mimeType: data.mimeType || "video/mp4",
            fileExtension: (data.mimeType || "").includes("webm") ? "webm" : "mp4",
            optimizedPrompt,
          });
        }

        return res.status(502).json({
          error:
            "외부 엔드포인트 응답에 재생 가능한 영상 데이터(video/*, videoBase64, videoUrl, video_url, video.url 또는 output)가 포함되어 있지 않습니다.",
          diagnostics: {
            executedEngine: engineLabel,
            providerTarget: parsedUrl.toString(),
            authMode: "외부 엔드포인트 POST",
            rawDetail: `Unexpected JSON keys: ${Object.keys(data).join(", ") || "(empty)"}`,
          },
        });
      } catch (fetchErr) {
        clearTimeout(timer);
        const rawDetail = extractErrorText(fetchErr);
        const detail =
          fetchErr instanceof Error && fetchErr.name === "AbortError"
            ? "응답 시간 초과(120초)"
            : "외부 서버에 연결할 수 없습니다";
        return res.status(502).json({
          error: `${engineLabel} (${parsedUrl.host}): ${detail}`,
          diagnostics: {
            executedEngine: engineLabel,
            providerTarget: parsedUrl.toString(),
            authMode: "외부 엔드포인트 POST",
            rawDetail,
          },
        });
      }
    } catch (err) {
      const rawDetail = extractErrorText(err);
      return res.status(500).json({
        error: rawDetail || "외부 플러그인 요청 중 오류가 발생했습니다.",
        diagnostics: {
          executedEngine: "외부 AI 영상 API",
          providerTarget: "external-plugin",
          authMode: "외부 엔드포인트",
          rawDetail,
        },
      });
    }
  });

  if (!isProd) {
    const { createServer: createViteServer } = await import("vite");
    const vite = await createViteServer({
      server: {
        middlewareMode: true,
        watch: {
          ignored: ["**/local-gpu/**", "**/.venv/**", "**/dist/**"],
        },
      },
      appType: "spa",
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(__dirname, "dist");
    app.use(express.static(distDir));
    app.get("*", (_req, res) => {
      res.sendFile(path.join(distDir, "index.html"));
    });
  }

  app.listen(PORT, "0.0.0.0", () => {
    console.log(`KinoMesh server listening on http://0.0.0.0:${PORT}`);
  });
}

createServer().catch((err) => {
  console.error("Failed to start server:", err);
  process.exit(1);
});
