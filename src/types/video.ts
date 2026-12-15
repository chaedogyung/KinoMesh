export type VideoAspectRatio = "16:9" | "9:16";
export type VideoDurationSec = 4 | 6 | 10;
export type VideoResolution = "720p" | "1080p";
export type ImageSequenceMode = "sequence" | "reference";

export interface UploadedSourceImage {
  id: string;
  fileName: string;
  mimeType: string;
  sizeBytes: number;
  previewUrl: string;
  aiBase64Data: string;
  aiMimeType: string;
  width: number;
  height: number;
}

export interface GeneratedVideoClip {
  id: string;
  videoUrl: string;
  mimeType: string;
  fileExtension: "webm" | "mp4";
  prompt: string;
  optimizedPrompt?: string;
  pluginId: string;
  pluginName: string;
  engineSourceLabel: string;
  aspectRatio: VideoAspectRatio;
  durationSec: VideoDurationSec;
  resolution: VideoResolution;
  mode: ImageSequenceMode;
  imageCount: number;
  tokensSpent: number;
  createdAt: number;
}

export interface VideoGenerationProgress {
  stageLabel: string;
  optimizedPrompt?: string;
}

export interface VideoErrorDiagnostics {
  executedEngine: string;
  providerTarget: string;
  authMode: string;
  isZeroGpuQuota?: boolean;
  rawDetail: string;
}

export interface VideoGenerationError {
  summary: string;
  diagnostics?: VideoErrorDiagnostics;
}

export interface ServerEngineHealth {
  ok: boolean;
  hasGeminiKey: boolean;
  hasHfToken: boolean;
  hfTokenValidPrefix: boolean;
}

