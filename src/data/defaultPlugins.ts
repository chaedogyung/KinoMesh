import type { AiPlugin, PluginRunLog, TestWorkloadPreset } from "../types/plugin";

export const DEFAULT_AI_PLUGINS: AiPlugin[] = [
  {
    id: "local-rtx-gpu",
    name: "내 PC 그래픽카드 (로컬 RTX GPU)",
    provider: "Local NVIDIA RTX GPU",
    description:
      "내 PC에 장착된 NVIDIA RTX 그래픽카드(CUDA + LTX-Video)로 외부 API 비용·할당량 제한 없이 이미지를 실제 AI 영상(MP4)으로 직접 변환합니다.",
    tier: "free",
    enabled: true,
    quotaLimit: 99999,
    usedTokens: 0,
    warningThresholdPct: 90,
    costPerRun: 10,
    endpointUrl: "",
    priority: 1,
  },
  {
    id: "gemini-omni",
    name: "Gemini Omni 1.2 Flash",
    provider: "Google Gemini",
    description:
      "Hugging Face ZeroGPU 할당량과 완전히 독립된 Google Gemini 영상 생성 엔진입니다. 최대 6장 참조 이미지와 한국어 동작 프롬프트로 MP4 영상을 생성합니다.",
    tier: "paid",
    enabled: true,
    quotaLimit: 3000,
    usedTokens: 0,
    warningThresholdPct: 80,
    costPerRun: 280,
    endpointUrl: "",
    priority: 2,
  },
  {
    id: "wan21-hf-free",
    name: "Wan 2.1 무료 AI 영상 (HF Space)",
    provider: "Hugging Face ZeroGPU",
    description:
      "공개 오픈소스 Wan 2.2 14B 모델로 이미지 속 인물·사물의 실제 동작 영상을 생성합니다. (LTX-Video와 HF ZeroGPU 일일 무료 할당량을 공유합니다.)",
    tier: "free",
    enabled: true,
    quotaLimit: 600,
    usedTokens: 0,
    warningThresholdPct: 80,
    costPerRun: 60,
    endpointUrl: "",
    priority: 3,
  },
  {
    id: "ltx-hf-free",
    name: "LTX-Video Fast 무료 AI 영상 (HF Space)",
    provider: "Hugging Face ZeroGPU",
    description:
      "빠른 이미지 → 영상 생성과 원본 영상 기반 AI 스타일 재합성(V2V)을 지원하는 Lightricks LTX-Video 오픈소스 엔진입니다. (Wan 2.1과 ZeroGPU 할당량을 공유합니다.)",
    tier: "free",
    enabled: true,
    quotaLimit: 800,
    usedTokens: 0,
    warningThresholdPct: 80,
    costPerRun: 50,
    endpointUrl: "",
    priority: 4,
  },
  {
    id: "mediapipe-ai-matte",
    name: "MediaPipe AI 매팅 · 영상 합성 (무료 온디바이스)",
    provider: "MediaPipe Vision AI",
    description:
      "할당량 대기 없이 브라우저 WebGL/WASM 신경망으로 AI 배경 교체, 인물 앞·뒤 오버레이, 468포인트 얼굴 추적 일러스트 마스크 합성을 즉시 수행합니다.",
    tier: "free",
    enabled: true,
    quotaLimit: 2000,
    usedTokens: 0,
    warningThresholdPct: 85,
    costPerRun: 30,
    endpointUrl: "",
    priority: 5,
  },
];

export const BUILTIN_FREE_API_PLUGIN_IDS = [
  "local-rtx-gpu",
  "gemini-omni",
  "wan21-hf-free",
  "ltx-hf-free",
  "mediapipe-ai-matte",
] as const;

export const TEST_WORKLOAD_PRESETS: TestWorkloadPreset[] = [
  { id: "draft", label: "초안 4초", detail: "기본 단가 × 1.0", multiplier: 1.0 },
  { id: "standard", label: "표준 6초", detail: "기본 단가 × 1.5", multiplier: 1.5 },
  { id: "hero", label: "고화질 10초", detail: "기본 단가 × 2.5", multiplier: 2.5 },
];

export const INITIAL_RUN_LOGS: PluginRunLog[] = [
  {
    id: "log-init-1",
    timestamp: Date.now() - 1000 * 60 * 18,
    pluginId: "wan21-hf-free",
    pluginName: "Wan 2.1 무료 AI 영상 (HF Space)",
    tier: "free",
    jobLabel: "초안 4초 테스트",
    tokensSpent: 60,
    status: "completed",
  },
  {
    id: "log-init-2",
    timestamp: Date.now() - 1000 * 60 * 42,
    pluginId: "gemini-omni",
    pluginName: "Gemini Omni 1.2 Flash",
    tier: "paid",
    jobLabel: "표준 6초 테스트",
    tokensSpent: 420,
    status: "switched",
    switchedFromPluginName: "Wan 2.1 무료 AI 영상 (HF Space)",
  },
];
