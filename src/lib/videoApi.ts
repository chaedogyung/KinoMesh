import {
  NEUTRAL_PROMPT_RECIPE,
  type PromptVisualRecipe,
} from "../types/composite";
import type {
  ImageSequenceMode,
  ServerEngineHealth,
  UploadedSourceImage,
  VideoAspectRatio,
  VideoDurationSec,
  VideoErrorDiagnostics,
  VideoGenerationProgress,
  VideoResolution,
} from "../types/video";

export interface RealVideoOutput {
  videoUrl: string;
  mimeType: string;
  fileExtension: "mp4" | "webm";
  optimizedPrompt?: string;
  engineDetailLabel?: string;
}

export class VideoApiError extends Error {
  diagnostics?: VideoErrorDiagnostics;

  constructor(message: string, diagnostics?: VideoErrorDiagnostics) {
    super(message);
    this.name = "VideoApiError";
    this.diagnostics = diagnostics;
  }
}

export async function fetchServerHealth(): Promise<ServerEngineHealth> {
  const res = await fetch("/api/health");
  if (!res.ok) {
    return {
      ok: false,
      hasGeminiKey: false,
      hasHfToken: false,
      hfTokenValidPrefix: false,
    };
  }
  const data = (await res.json().catch(() => ({}))) as Partial<ServerEngineHealth>;
  return {
    ok: Boolean(data.ok),
    hasGeminiKey: Boolean(data.hasGeminiKey),
    hasHfToken: Boolean(data.hasHfToken),
    hfTokenValidPrefix: Boolean(data.hfTokenValidPrefix),
    isLocalRuntime: data.isLocalRuntime,
    localGpu: data.localGpu,
  };
}

export async function testExternalEndpoint(endpointUrl: string): Promise<{
  ok: boolean;
  message: string;
  status?: number;
  isLocalOnly?: boolean;
}> {
  const res = await fetch("/api/video/external-plugin/test", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ endpointUrl }),
  });
  const data = (await res.json().catch(() => ({}))) as {
    ok?: boolean;
    message?: string;
    status?: number;
    isLocalOnly?: boolean;
  };
  return {
    ok: Boolean(data.ok),
    message: data.message || `연결 테스트 응답 (HTTP ${res.status})`,
    status: data.status,
    isLocalOnly: data.isLocalOnly,
  };
}

function sleep(ms: number, signal?: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) {
      reject(new DOMException("영상 생성이 취소되었습니다.", "AbortError"));
      return;
    }
    const timer = window.setTimeout(() => {
      signal?.removeEventListener("abort", onAbort);
      resolve();
    }, ms);
    function onAbort() {
      window.clearTimeout(timer);
      reject(new DOMException("영상 생성이 취소되었습니다.", "AbortError"));
    }
    signal?.addEventListener("abort", onAbort, { once: true });
  });
}

export async function generateLocalGpuVideo(params: {
  pluginName: string;
  images: UploadedSourceImage[];
  prompt: string;
  mode: ImageSequenceMode;
  aspectRatio: VideoAspectRatio;
  durationSec: VideoDurationSec;
  resolution: VideoResolution;
  signal?: AbortSignal;
  onProgress?: (progress: VideoGenerationProgress) => void;
}): Promise<RealVideoOutput> {
  const {
    pluginName,
    images,
    prompt,
    mode,
    aspectRatio,
    durationSec,
    resolution,
    signal,
    onProgress,
  } = params;

  onProgress?.({
    stageLabel: `1단계: 내 PC 그래픽카드(로컬 RTX GPU) 서버로 이미지와 프롬프트를 전송 중...`,
    percent: 5,
  });

  const startRes = await fetch("/api/video/local-gpu/start", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    signal,
    body: JSON.stringify({
      images: images.map((img) => ({
        mimeType: img.aiMimeType,
        base64Data: img.aiBase64Data,
        fileName: img.fileName,
      })),
      prompt,
      mode,
      aspectRatio,
      durationSec,
      resolution,
    }),
  });

  const startData = (await startRes.json().catch(() => ({}))) as {
    jobId?: string;
    status?: string;
    optimizedPrompt?: string;
    gpuName?: string;
    modelId?: string;
    error?: string;
    diagnostics?: VideoErrorDiagnostics;
  };

  if (!startRes.ok || !startData.jobId) {
    throw new VideoApiError(
      startData.error ||
        `${pluginName} 로컬 GPU 요청 실패 (HTTP ${startRes.status})`,
      startData.diagnostics
    );
  }

  const jobId = startData.jobId;
  const optimizedPrompt = startData.optimizedPrompt;
  const gpuLabel = startData.gpuName || "로컬 RTX GPU";

  onProgress?.({
    stageLabel: `2단계: ${gpuLabel} (${startData.modelId || "LTX-Video"})에서 실제 AI 영상을 렌더링 중...`,
    percent: 12,
    optimizedPrompt,
  });

  const maxPollAttempts = 900; // up to ~30 min (first-run model download + GPU render)
  for (let attempt = 0; attempt < maxPollAttempts; attempt++) {
    await sleep(2000, signal);

    const statusRes = await fetch(
      `/api/video/local-gpu/status/${encodeURIComponent(jobId)}`,
      { signal }
    );
    const statusData = (await statusRes.json().catch(() => ({}))) as {
      status?: string;
      stageLabel?: string;
      progressPercent?: number;
      videoUrl?: string;
      mimeType?: string;
      usedSpaceId?: string;
      error?: string;
      diagnostics?: VideoErrorDiagnostics;
    };

    if (!statusRes.ok) {
      throw new VideoApiError(
        statusData.error ||
          `로컬 GPU 영상 생성 상태 조회 실패 (HTTP ${statusRes.status})`,
        statusData.diagnostics
      );
    }

    if (statusData.status === "completed" && statusData.videoUrl) {
      const mimeType = statusData.mimeType || "video/mp4";
      return {
        videoUrl: statusData.videoUrl,
        mimeType,
        fileExtension: mimeType.includes("webm") ? "webm" : "mp4",
        optimizedPrompt,
        engineDetailLabel: `내 PC GPU (${statusData.usedSpaceId || gpuLabel})`,
      };
    }

    if (statusData.status === "failed") {
      throw new VideoApiError(
        statusData.error || "로컬 GPU 영상 생성에 실패했습니다.",
        statusData.diagnostics
      );
    }

    onProgress?.({
      stageLabel:
        statusData.stageLabel ||
        `${gpuLabel}에서 AI 영상 프레임을 생성 중입니다...`,
      percent:
        typeof statusData.progressPercent === "number"
          ? statusData.progressPercent
          : undefined,
      optimizedPrompt,
    });
  }

  throw new VideoApiError(
    "로컬 GPU 영상 생성 대기 시간(30분)이 초과되었습니다. 영상 길이를 줄여 다시 시도해 주세요.",
    {
      executedEngine: pluginName,
      providerTarget: gpuLabel,
      authMode: "로컬 RTX GPU",
      rawDetail: "Client polling timeout after 1800 seconds.",
    }
  );
}

export async function generateFreeHfVideo(params: {
  pluginId: string;
  pluginName: string;
  images: UploadedSourceImage[];
  prompt: string;
  mode: ImageSequenceMode;
  aspectRatio: VideoAspectRatio;
  durationSec: VideoDurationSec;
  signal?: AbortSignal;
  onProgress?: (progress: VideoGenerationProgress) => void;
}): Promise<RealVideoOutput> {
  const {
    pluginId,
    pluginName,
    images,
    prompt,
    mode,
    aspectRatio,
    durationSec,
    signal,
    onProgress,
  } = params;

  onProgress?.({
    stageLabel: `1단계: 이미지 분석 및 한국어 동작 프롬프트 최적화 후 ${pluginName} 서버에 요청 중...`,
  });

  const startRes = await fetch("/api/video/free/start", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    signal,
    body: JSON.stringify({
      pluginId,
      pluginName,
      images: images.map((img) => ({
        mimeType: img.aiMimeType,
        base64Data: img.aiBase64Data,
        fileName: img.fileName,
      })),
      prompt,
      mode,
      aspectRatio,
      durationSec,
    }),
  });

  const startData = (await startRes.json().catch(() => ({}))) as {
    jobId?: string;
    status?: string;
    optimizedPrompt?: string;
    usedSpaceId?: string;
    error?: string;
    diagnostics?: VideoErrorDiagnostics;
  };

  if (!startRes.ok || !startData.jobId) {
    throw new VideoApiError(
      startData.error ||
        `${pluginName} 영상 생성 요청 실패 (HTTP ${startRes.status})`,
      startData.diagnostics
    );
  }

  const jobId = startData.jobId;
  const optimizedPrompt = startData.optimizedPrompt;

  onProgress?.({
    stageLabel: `2단계: ${pluginName} (${startData.usedSpaceId || "HF Space"})에서 실제 동작 영상을 생성 중입니다 (약 30초~2분 소요)...`,
    optimizedPrompt,
  });

  const maxPollAttempts = 120;
  for (let attempt = 0; attempt < maxPollAttempts; attempt++) {
    await sleep(3000, signal);

    const statusRes = await fetch(
      `/api/video/free/status/${encodeURIComponent(jobId)}`,
      { signal }
    );
    const statusData = (await statusRes.json().catch(() => ({}))) as {
      status?: string;
      stageLabel?: string;
      videoUrl?: string;
      mimeType?: string;
      usedSpaceId?: string;
      error?: string;
      diagnostics?: VideoErrorDiagnostics;
    };

    if (!statusRes.ok) {
      throw new VideoApiError(
        statusData.error ||
          `무료 영상 생성 상태 조회 실패 (HTTP ${statusRes.status})`,
        statusData.diagnostics
      );
    }

    if (statusData.status === "completed" && statusData.videoUrl) {
      const mimeType = statusData.mimeType || "video/mp4";
      const usedLabel =
        statusData.usedSpaceId === "Lightricks/ltx-video-distilled"
          ? "LTX-Video 무료 GPU (실제 AI 생성)"
          : "Wan 2.2 14B 무료 GPU (실제 AI 생성)";
      return {
        videoUrl: statusData.videoUrl,
        mimeType,
        fileExtension: mimeType.includes("webm") ? "webm" : "mp4",
        optimizedPrompt,
        engineDetailLabel: usedLabel,
      };
    }

    if (statusData.status === "failed") {
      throw new VideoApiError(
        statusData.error || `${pluginName} 영상 생성에 실패했습니다.`,
        statusData.diagnostics
      );
    }

    if (statusData.stageLabel) {
      onProgress?.({
        stageLabel: statusData.stageLabel,
        optimizedPrompt,
      });
    }
  }

  throw new VideoApiError(
    `${pluginName} GPU 대기 시간(6분)이 초과되었습니다. 잠시 후 다시 시도하거나 다른 엔진으로 전환해 주세요.`,
    {
      executedEngine: pluginName,
      providerTarget: startData.usedSpaceId || "HF Space",
      authMode: "Hugging Face ZeroGPU",
      rawDetail: "Client polling timeout after 360 seconds.",
    }
  );
}

export async function generateGeminiRealVideo(params: {
  images: UploadedSourceImage[];
  prompt: string;
  mode: ImageSequenceMode;
  aspectRatio: VideoAspectRatio;
  durationSec: VideoDurationSec;
  resolution: VideoResolution;
  apiKey?: string;
  signal?: AbortSignal;
  onProgress?: (progress: VideoGenerationProgress) => void;
}): Promise<RealVideoOutput> {
  const {
    images,
    prompt,
    mode,
    aspectRatio,
    durationSec,
    resolution,
    apiKey,
    signal,
    onProgress,
  } = params;

  const trimmedApiKey = apiKey?.trim() || "";
  const authHeaders: Record<string, string> = trimmedApiKey
    ? { "x-gemini-api-key": trimmedApiKey }
    : {};

  onProgress?.({
    stageLabel:
      "1단계: 이미지 분석 및 한국어 동작 프롬프트 영어 최적화 후 Gemini Omni 1.2 Flash에 요청 중...",
  });

  const startRes = await fetch("/api/video/gemini/start", {
    method: "POST",
    headers: { "Content-Type": "application/json", ...authHeaders },
    signal,
    body: JSON.stringify({
      images: images.map((img) => ({
        mimeType: img.aiMimeType,
        base64Data: img.aiBase64Data,
        fileName: img.fileName,
      })),
      prompt,
      mode,
      aspectRatio,
      durationSec,
      resolution,
      ...(trimmedApiKey ? { apiKey: trimmedApiKey } : {}),
    }),
  });

  const startData = (await startRes.json().catch(() => ({}))) as {
    interactionId?: string;
    status?: string;
    optimizedPrompt?: string;
    videoUrl?: string;
    mimeType?: string;
    error?: string;
    diagnostics?: VideoErrorDiagnostics;
  };

  if (!startRes.ok) {
    throw new VideoApiError(
      startData.error ||
        `Gemini 영상 생성 요청 실패 (HTTP ${startRes.status})`,
      startData.diagnostics
    );
  }

  const optimizedPrompt = startData.optimizedPrompt;

  if (startData.status === "completed" && startData.videoUrl) {
    const mimeType = startData.mimeType || "video/mp4";
    return {
      videoUrl: startData.videoUrl,
      mimeType,
      fileExtension: mimeType.includes("webm") ? "webm" : "mp4",
      optimizedPrompt,
      engineDetailLabel: "Gemini Omni 1.2 Flash (실제 AI 생성)",
    };
  }

  const interactionId = startData.interactionId;
  if (!interactionId) {
    throw new VideoApiError(
      "서버에서 Gemini 영상 생성 작업 ID를 반환하지 않았습니다.",
      startData.diagnostics
    );
  }

  onProgress?.({
    stageLabel:
      "2단계: Gemini Omni 1.2 Flash에서 실제 인물·장면 동작 AI 영상을 렌더링 중입니다 (약 30초~2분 소요)...",
    optimizedPrompt,
  });

  const maxPollAttempts = 90;
  for (let attempt = 0; attempt < maxPollAttempts; attempt++) {
    await sleep(4000, signal);

    const statusRes = await fetch(
      `/api/video/gemini/status/${encodeURIComponent(interactionId)}`,
      { signal, headers: authHeaders }
    );
    const statusData = (await statusRes.json().catch(() => ({}))) as {
      status?: string;
      videoUrl?: string;
      mimeType?: string;
      error?: string;
      diagnostics?: VideoErrorDiagnostics;
    };

    if (!statusRes.ok) {
      throw new VideoApiError(
        statusData.error ||
          `Gemini 영상 생성 상태 조회 실패 (HTTP ${statusRes.status})`,
        statusData.diagnostics
      );
    }

    if (statusData.status === "completed" && statusData.videoUrl) {
      const mimeType = statusData.mimeType || "video/mp4";
      return {
        videoUrl: statusData.videoUrl,
        mimeType,
        fileExtension: mimeType.includes("webm") ? "webm" : "mp4",
        optimizedPrompt,
        engineDetailLabel: "Gemini Omni 1.2 Flash (실제 AI 생성)",
      };
    }

    if (statusData.status === "failed") {
      throw new VideoApiError(
        statusData.error || "Gemini AI 영상 생성 작업이 실패했습니다.",
        statusData.diagnostics
      );
    }
  }

  throw new VideoApiError(
    "Gemini 영상 생성 대기 시간(6분)이 초과되었습니다. 잠시 후 다시 시도해 주세요.",
    {
      executedEngine: "Gemini Omni 1.2 Flash",
      providerTarget: "gemini-omni-1.2-flash",
      authMode: "GEMINI_API_KEY 적용",
      rawDetail: "Client polling timeout after 360 seconds.",
    }
  );
}

export async function generateExternalApiVideo(params: {
  endpointUrl: string;
  pluginName: string;
  images: UploadedSourceImage[];
  prompt: string;
  mode: ImageSequenceMode;
  aspectRatio: VideoAspectRatio;
  durationSec: VideoDurationSec;
  resolution: VideoResolution;
  signal?: AbortSignal;
  onProgress?: (progress: VideoGenerationProgress) => void;
}): Promise<RealVideoOutput> {
  params.onProgress?.({
    stageLabel: `${params.pluginName} 외부 AI 영상 API(${params.endpointUrl})로 이미지와 최적화 프롬프트를 전송 중...`,
  });

  const res = await fetch("/api/video/external-plugin", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    signal: params.signal,
    body: JSON.stringify({
      endpointUrl: params.endpointUrl,
      pluginName: params.pluginName,
      prompt: params.prompt,
      mode: params.mode,
      aspectRatio: params.aspectRatio,
      durationSec: params.durationSec,
      resolution: params.resolution,
      images: params.images.map((img) => ({
        mimeType: img.aiMimeType,
        base64Data: img.aiBase64Data,
        fileName: img.fileName,
      })),
    }),
  });

  const data = (await res.json().catch(() => ({}))) as {
    videoUrl?: string;
    mimeType?: string;
    fileExtension?: "mp4" | "webm";
    optimizedPrompt?: string;
    error?: string;
    diagnostics?: VideoErrorDiagnostics;
  };

  if (!res.ok) {
    throw new VideoApiError(
      data.error || `외부 API 호출 실패 (HTTP ${res.status})`,
      data.diagnostics
    );
  }

  if (!data.videoUrl) {
    throw new VideoApiError(
      "외부 API 응답에서 재생 가능한 영상 URL을 찾지 못했습니다.",
      data.diagnostics
    );
  }

  return {
    videoUrl: data.videoUrl,
    mimeType: data.mimeType || "video/mp4",
    fileExtension: data.fileExtension || "mp4",
    optimizedPrompt: data.optimizedPrompt,
    engineDetailLabel: `${params.pluginName} (외부 AI API)`,
  };
}

export async function generateFreeHfCompositeV2V(params: {
  sourceVideoBase64: string;
  sourceVideoMimeType: string;
  sourceKeyframe: { mimeType: string; base64Data: string; fileName?: string } | null;
  referenceImage: { mimeType: string; base64Data: string; fileName?: string } | null;
  prompt: string;
  aspectRatio: VideoAspectRatio;
  durationSec: number;
  fusionStrength: number;
  signal?: AbortSignal;
  onProgress?: (progress: {
    stageLabel: string;
    percent?: number;
    optimizedPrompt?: string;
  }) => void;
}): Promise<RealVideoOutput> {
  params.onProgress?.({
    stageLabel:
      "1단계: 원본 영상 키프레임과 참조 이미지를 분석해 AI 합성 프롬프트를 최적화 중...",
    percent: 12,
  });

  const startRes = await fetch("/api/video/composite/free/start", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    signal: params.signal,
    body: JSON.stringify({
      sourceVideoBase64: params.sourceVideoBase64,
      sourceVideoMimeType: params.sourceVideoMimeType,
      sourceKeyframe: params.sourceKeyframe,
      referenceImage: params.referenceImage,
      prompt: params.prompt,
      aspectRatio: params.aspectRatio,
      durationSec: params.durationSec,
      fusionStrength: params.fusionStrength,
    }),
  });

  const startData = (await startRes.json().catch(() => ({}))) as {
    jobId?: string;
    status?: string;
    optimizedPrompt?: string;
    error?: string;
  };

  if (!startRes.ok || !startData.jobId) {
    throw new Error(
      startData.error ||
        `무료 AI 영상 재합성 요청 실패 (HTTP ${startRes.status})`
    );
  }

  const jobId = startData.jobId;
  const optimizedPrompt = startData.optimizedPrompt;

  params.onProgress?.({
    stageLabel:
      "2단계: LTX-Video 무료 GPU 서버에서 원본 영상과 참조 이미지를 AI 재합성 중입니다 (약 30초~2분 소요)...",
    percent: 25,
    optimizedPrompt,
  });

  const maxPollAttempts = 120;
  for (let attempt = 0; attempt < maxPollAttempts; attempt++) {
    await sleep(3000, params.signal);

    const statusRes = await fetch(
      `/api/video/composite/free/status/${encodeURIComponent(jobId)}`,
      { signal: params.signal }
    );
    const statusData = (await statusRes.json().catch(() => ({}))) as {
      status?: string;
      stageLabel?: string;
      videoUrl?: string;
      mimeType?: string;
      usedSpaceId?: string;
      error?: string;
    };

    if (!statusRes.ok) {
      throw new Error(
        statusData.error ||
          `AI 영상 재합성 상태 조회 실패 (HTTP ${statusRes.status})`
      );
    }

    if (statusData.status === "completed" && statusData.videoUrl) {
      const mimeType = statusData.mimeType || "video/mp4";
      const usedLabel =
        statusData.usedSpaceId === "Upsampler/wan-2-2-14b-image-to-video"
          ? "Wan 2.2 14B 백업 무료 GPU (AI 재합성)"
          : "LTX-Video 무료 GPU Video-to-Video (실제 AI 재합성)";
      return {
        videoUrl: statusData.videoUrl,
        mimeType,
        fileExtension: mimeType.includes("webm") ? "webm" : "mp4",
        optimizedPrompt,
        engineDetailLabel: usedLabel,
      };
    }

    if (statusData.status === "failed") {
      throw new Error(
        statusData.error || "무료 AI 영상 재합성에 실패했습니다."
      );
    }

    const pseudoPct = Math.min(94, 28 + attempt * 2);
    params.onProgress?.({
      stageLabel:
        statusData.stageLabel ||
        "무료 AI 영상 GPU 서버에서 재합성 렌더링 중입니다...",
      percent: pseudoPct,
      optimizedPrompt,
    });
  }

  throw new Error(
    "무료 AI 스타일 재합성 대기 시간(6분)이 초과되었습니다. 잠시 후 다시 시도해 주세요."
  );
}

export async function generateExternalCompositeVideo(params: {
  endpointUrl: string;
  pluginName: string;
  compositeMode: string;
  sourceVideoBase64: string;
  sourceVideoMimeType: string;
  sourceKeyframe: { mimeType: string; base64Data: string; fileName?: string } | null;
  referenceImage: { mimeType: string; base64Data: string; fileName?: string } | null;
  prompt: string;
  blendSettings: Record<string, unknown>;
  signal?: AbortSignal;
  onProgress?: (progress: {
    stageLabel: string;
    percent?: number;
    optimizedPrompt?: string;
  }) => void;
}): Promise<RealVideoOutput> {
  params.onProgress?.({
    stageLabel: `${params.pluginName} 외부 AI 합성 API로 원본 영상과 합성 이미지를 전송 중...`,
    percent: 30,
  });

  const res = await fetch("/api/video/composite/external", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    signal: params.signal,
    body: JSON.stringify({
      endpointUrl: params.endpointUrl,
      pluginName: params.pluginName,
      compositeMode: params.compositeMode,
      sourceVideoBase64: params.sourceVideoBase64,
      sourceVideoMimeType: params.sourceVideoMimeType,
      sourceKeyframe: params.sourceKeyframe,
      referenceImage: params.referenceImage,
      prompt: params.prompt,
      blendSettings: params.blendSettings,
    }),
  });

  const data = (await res.json().catch(() => ({}))) as {
    videoUrl?: string;
    mimeType?: string;
    fileExtension?: "mp4" | "webm";
    optimizedPrompt?: string;
    error?: string;
  };

  if (!res.ok) {
    throw new Error(
      data.error || `외부 AI 합성 API 호출 실패 (HTTP ${res.status})`
    );
  }

  if (!data.videoUrl) {
    throw new Error(
      "외부 AI 합성 API 응답에서 재생 가능한 영상 URL을 찾지 못했습니다."
    );
  }

  return {
    videoUrl: data.videoUrl,
    mimeType: data.mimeType || "video/mp4",
    fileExtension: data.fileExtension || "mp4",
    optimizedPrompt: data.optimizedPrompt,
    engineDetailLabel: `${params.pluginName} 외부 AI 합성 API`,
  };
}

export async function generateDeepFaceSwapPreview(params: {
  sourceFaceBase64: string;
  sourceFaceMimeType: string;
  targetFrameBase64: string;
  targetFrameMimeType: string;
  signal?: AbortSignal;
}): Promise<{ previewDataUrl: string; usedSpaceId: string }> {
  const res = await fetch("/api/video/faceswap/preview", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    signal: params.signal,
    body: JSON.stringify({
      sourceFaceBase64: params.sourceFaceBase64,
      sourceFaceMimeType: params.sourceFaceMimeType,
      targetFrameBase64: params.targetFrameBase64,
      targetFrameMimeType: params.targetFrameMimeType,
    }),
  });

  const data = (await res.json().catch(() => ({}))) as {
    previewDataUrl?: string;
    usedSpaceId?: string;
    error?: string;
  };

  if (!res.ok || !data.previewDataUrl) {
    throw new Error(
      data.error || `딥러닝 얼굴 합성 미리보기 생성 실패 (HTTP ${res.status})`
    );
  }

  return {
    previewDataUrl: data.previewDataUrl,
    usedSpaceId: data.usedSpaceId || "tonyassi/face-swap",
  };
}

export async function generateDeepFaceSwapVideo(params: {
  sourceFaceBase64: string;
  sourceFaceMimeType: string;
  sourceFaceFileName: string;
  targetVideoBase64: string;
  targetVideoMimeType: string;
  targetVideoFileName: string;
  enableFaceEnhancer: boolean;
  signal?: AbortSignal;
  onProgress?: (progress: { stageLabel: string; percent?: number }) => void;
}): Promise<{
  videoUrl: string;
  mimeType: string;
  fileExtension: "mp4" | "webm";
  engineDetailLabel: string;
}> {
  params.onProgress?.({
    stageLabel:
      "1단계: 원본 영상과 인물 사진을 딥러닝 GPU 얼굴 합성 서버로 전송 중...",
    percent: 10,
  });

  const startRes = await fetch("/api/video/faceswap/start", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    signal: params.signal,
    body: JSON.stringify({
      sourceFaceBase64: params.sourceFaceBase64,
      sourceFaceMimeType: params.sourceFaceMimeType,
      sourceFaceFileName: params.sourceFaceFileName,
      targetVideoBase64: params.targetVideoBase64,
      targetVideoMimeType: params.targetVideoMimeType,
      targetVideoFileName: params.targetVideoFileName,
      enableFaceEnhancer: params.enableFaceEnhancer,
    }),
  });

  const startData = (await startRes.json().catch(() => ({}))) as {
    jobId?: string;
    error?: string;
  };

  if (!startRes.ok || !startData.jobId) {
    throw new Error(
      startData.error || `딥러닝 얼굴 합성 시작 실패 (HTTP ${startRes.status})`
    );
  }

  const jobId = startData.jobId;
  const maxPollAttempts = 900; // up to ~30 minutes (900 * 2s)

  for (let attempt = 0; attempt < maxPollAttempts; attempt++) {
    await sleep(2000, params.signal);

    const statusRes = await fetch(
      `/api/video/faceswap/status/${encodeURIComponent(jobId)}`,
      { signal: params.signal }
    );
    const statusData = (await statusRes.json().catch(() => ({}))) as {
      status?: string;
      stageLabel?: string;
      progressPercent?: number;
      videoUrl?: string;
      mimeType?: string;
      usedSpaceId?: string;
      error?: string;
    };

    if (!statusRes.ok) {
      throw new Error(
        statusData.error ||
          `딥러닝 얼굴 합성 상태 조회 실패 (HTTP ${statusRes.status})`
      );
    }

    if (statusData.status === "completed" && statusData.videoUrl) {
      const mimeType = statusData.mimeType || "video/mp4";
      return {
        videoUrl: statusData.videoUrl,
        mimeType,
        fileExtension: mimeType.includes("webm") ? "webm" : "mp4",
        engineDetailLabel: `딥러닝 GPU 얼굴 합성 (${statusData.usedSpaceId || "InsightFace + GFPGAN"})`,
      };
    }

    if (statusData.status === "failed") {
      throw new Error(
        statusData.error || "딥러닝 GPU 얼굴 합성 작업이 실패했습니다."
      );
    }

    const pct =
      typeof statusData.progressPercent === "number"
        ? Math.min(99, Math.max(5, Math.round(statusData.progressPercent)))
        : Math.min(94, 15 + Math.round(attempt * 1.2));
    params.onProgress?.({
      stageLabel:
        statusData.stageLabel ||
        "2단계: 딥러닝 GPU 서버에서 프레임별 얼굴 합성 및 복원 중...",
      percent: pct,
    });
  }

  throw new Error(
    "딥러닝 얼굴 합성 대기 시간(30분)이 초과되었습니다. 더 짧은 영상 클립으로 다시 시도해 주세요."
  );
}

export async function interpretFaceSwapPrompt(
  prompt: string,
  signal?: AbortSignal
): Promise<{ recipe: PromptVisualRecipe; source: string }> {
  const trimmed = prompt.trim();
  if (!trimmed) {
    return { recipe: NEUTRAL_PROMPT_RECIPE, source: "default" };
  }

  const res = await fetch("/api/video/faceswap/interpret-prompt", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    signal,
    body: JSON.stringify({ prompt: trimmed }),
  });

  if (!res.ok) {
    return { recipe: NEUTRAL_PROMPT_RECIPE, source: "fallback" };
  }

  const data = (await res.json().catch(() => ({}))) as {
    recipe?: PromptVisualRecipe;
    source?: string;
  };
  return {
    recipe: data.recipe ?? NEUTRAL_PROMPT_RECIPE,
    source: data.source ?? "fallback",
  };
}
