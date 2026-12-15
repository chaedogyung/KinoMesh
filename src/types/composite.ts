export type CompositeMode = "face-swap";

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

export type FaceSwapEngineMode = "deep-gpu" | "fast-local";

export interface PromptVisualRecipe {
  summaryKo: string;
  enableFaceEnhancer: boolean;
  brightness: number;
  contrast: number;
  saturate: number;
  sepia: number;
  hueRotateDeg: number;
  tintColor: string | null;
  vignetteStrength: number;
  softGlowStrength: number;
  blendOpacityPct?: number;
  colorMatchPct?: number;
  edgeFeatherPx?: number;
}

export const NEUTRAL_PROMPT_RECIPE: PromptVisualRecipe = {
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
};

export interface FaceSwapSettings {
  /** 합성 엔진 모드: 딥러닝 GPU(InsightFace+GFPGAN) vs 로컬 즉시 합성 */
  engineMode: FaceSwapEngineMode;
  /** 1) 조명·분위기·색감 스타일 프롬프트 (미리보기 & 최종 영상 즉시 반영) */
  prompt: string;
  /** 2) 옷·배경·장면 변경 프롬프트 (입력 시 AI V2V 재합성 후 RTX 얼굴 재고정 2단계 실행) */
  sceneEditPrompt: string;
  /** 딥러닝 모드: GFPGAN 고화질 얼굴 복원 및 피부 질감 보정 */
  enableFaceEnhancer: boolean;
  /** 로컬 모드: 합성 강도 / 불투명도 (50 ~ 100%) */
  blendOpacityPct: number;
  /** 로컬 모드: 얼굴 외곽 경계 부드러움 (2 ~ 24px) */
  edgeFeatherPx: number;
  /** 로컬 모드: 원본 영상 조명·피부톤 자동 맞춤 강도 (0 ~ 100%) */
  colorMatchPct: number;
  /** 로컬 모드: 프레임 간 얼굴 랜드마크 추적 안정화 (0 ~ 85%) */
  smoothingPct: number;
  /** 로컬 모드: 최대 합성 대상 얼굴 수 */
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

export const DEFAULT_FACE_SWAP_SETTINGS: FaceSwapSettings = {
  engineMode: "deep-gpu",
  prompt: "",
  sceneEditPrompt: "",
  enableFaceEnhancer: true,
  blendOpacityPct: 95,
  edgeFeatherPx: 12,
  colorMatchPct: 80,
  smoothingPct: 45,
  maxFaces: 1,
};

export function getCompositeModeLabel(_mode: CompositeMode = "face-swap"): string {
  return "AI 얼굴 합성";
}
