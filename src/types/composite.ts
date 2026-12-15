import type { FaceMaskPresetId } from "../data/faceMaskPresets";

export type CompositeMode =
  | "background-replace"
  | "image-overlay"
  | "face-track-mask"
  | "ai-style-fusion";

export type BackgroundFitMode = "cover" | "contain";
export type OverlayLayerOrder = "behind-subject" | "in-front";
export type OverlayBlendMode =
  | "source-over"
  | "screen"
  | "multiply"
  | "overlay"
  | "soft-light";

export interface UploadedSourceVideo {
  id: string;
  file: File;
  fileName: string;
  mimeType: string;
  sizeBytes: number;
  previewUrl: string;
  durationSec: number;
  width: number;
  height: number;
  keyframeDataUrl: string;
  keyframeBase64: string;
  keyframeMimeType: string;
}

export interface BackgroundReplaceSettings {
  fitMode: BackgroundFitMode;
  edgeFeatherPx: number;
  backgroundBlurPx: number;
  colorMatchPct: number;
  maskThreshold: number;
}

export interface ImageOverlaySettings {
  layerOrder: OverlayLayerOrder;
  xPct: number;
  yPct: number;
  scalePct: number;
  rotationDeg: number;
  opacityPct: number;
  blendMode: OverlayBlendMode;
  startSec: number;
  endSec: number;
  edgeFeatherPx: number;
}

export interface StyleFusionSettings {
  prompt: string;
  durationSec: 2 | 4 | 6;
  fusionStrength: number;
}

export interface FaceMaskSettings {
  presetId: FaceMaskPresetId;
  scalePct: number;
  offsetYPct: number;
  opacityPct: number;
  smoothingPct: number;
  maxFaces: 1 | 3;
}

export interface CompositeProgress {
  stageLabel: string;
  percent?: number;
  optimizedPrompt?: string;
}

export interface CompositeVideoClip {
  id: string;
  sourceVideoUrl: string;
  resultVideoUrl: string;
  mimeType: string;
  fileExtension: "webm" | "mp4";
  mode: CompositeMode;
  modeLabel: string;
  pluginId: string;
  pluginName: string;
  engineSourceLabel: string;
  sourceFileName: string;
  imageFileName: string;
  durationSec: number;
  width: number;
  height: number;
  prompt?: string;
  optimizedPrompt?: string;
  tokensSpent: number;
  createdAt: number;
}

export const DEFAULT_BACKGROUND_SETTINGS: BackgroundReplaceSettings = {
  fitMode: "cover",
  edgeFeatherPx: 3,
  backgroundBlurPx: 2,
  colorMatchPct: 35,
  maskThreshold: 0.45,
};

export const DEFAULT_OVERLAY_SETTINGS: ImageOverlaySettings = {
  layerOrder: "in-front",
  xPct: 50,
  yPct: 50,
  scalePct: 42,
  rotationDeg: 0,
  opacityPct: 95,
  blendMode: "source-over",
  startSec: 0,
  endSec: 60,
  edgeFeatherPx: 3,
};

export const DEFAULT_STYLE_FUSION_SETTINGS: StyleFusionSettings = {
  prompt: "",
  durationSec: 4,
  fusionStrength: 0.6,
};

export const DEFAULT_FACE_MASK_SETTINGS: FaceMaskSettings = {
  presetId: "kitsune-fox",
  scalePct: 125,
  offsetYPct: -6,
  opacityPct: 95,
  smoothingPct: 50,
  maxFaces: 1,
};

export function getCompositeModeLabel(mode: CompositeMode): string {
  switch (mode) {
    case "background-replace":
      return "AI 배경 교체";
    case "image-overlay":
      return "이미지 오버레이 합성";
    case "face-track-mask":
      return "얼굴 추적 마스크";
    case "ai-style-fusion":
      return "AI 스타일 · 장면 재합성";
  }
}
