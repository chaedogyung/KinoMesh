import type { CompositeMode } from "../types/composite";
import type { AiPlugin } from "../types/plugin";

export type PluginConnectionKind =
  | "local-gpu"
  | "free-hf"
  | "free-local-ai"
  | "gemini-real"
  | "external-api"
  | "local-only"
  | "unconfigured";

export type PluginQuotaPool =
  | "local-gpu"
  | "hf-zerogpu"
  | "gemini"
  | "external"
  | "local-ai"
  | "none";

export interface PluginConnectionInfo {
  kind: PluginConnectionKind;
  quotaPool: PluginQuotaPool;
  isConnected: boolean;
  supportsImageToVideo: boolean;
  labelKo: string;
  shortTagKo: string;
  detailKo: string;
}

export function isBrowserLocalRuntime(): boolean {
  if (typeof window === "undefined") return false;
  const h = window.location.hostname.toLowerCase();
  return h === "localhost" || h === "127.0.0.1" || h === "::1" || h === "[::1]";
}

export function isLoopbackEndpointUrl(url?: string): boolean {
  const trimmed = (url ?? "").trim();
  if (!trimmed) return false;
  try {
    const parsed = new URL(trimmed);
    const h = parsed.hostname.toLowerCase();
    return (
      h === "localhost" ||
      h === "127.0.0.1" ||
      h === "::1" ||
      h === "[::1]" ||
      h === "0.0.0.0" ||
      h.endsWith(".local")
    );
  } catch {
    return /(^|\/\/)(localhost|127\.0\.0\.1|0\.0\.0\.0)(:|\/|$)/i.test(trimmed);
  }
}

export function getPluginConnectionInfo(plugin: AiPlugin): PluginConnectionInfo {
  if (plugin.id === "local-rtx-gpu") {
    if (isBrowserLocalRuntime()) {
      return {
        kind: "local-gpu",
        quotaPool: "local-gpu",
        isConnected: true,
        supportsImageToVideo: true,
        labelKo: "내 PC 그래픽카드 직결 (CUDA · 할당량 무제한)",
        shortTagKo: "내 PC GPU",
        detailKo:
          "내 PC의 NVIDIA RTX 그래픽카드(local-gpu\\start_rtx_server.ps1 · 127.0.0.1:8765)로 LTX-Video 모델을 직접 실행해 이미지를 실제 AI 영상으로 변환합니다.",
      };
    }
    return {
      kind: "local-only",
      quotaPool: "local-gpu",
      isConnected: false,
      supportsImageToVideo: true,
      labelKo: "로컬 PC 전용 (localhost 실행 필요)",
      shortTagKo: "로컬 PC 전용",
      detailKo:
        "내 PC 그래픽카드 엔진은 로컬 환경(localhost:3000)에서 실행할 때만 연결할 수 있습니다.",
    };
  }

  if (plugin.id === "mediapipe-ai-matte") {
    return {
      kind: "free-local-ai",
      quotaPool: "local-ai",
      isConnected: true,
      supportsImageToVideo: false,
      labelKo: "무료 온디바이스 매팅 · 추적 (영상 합성 전용)",
      shortTagKo: "합성 전용",
      detailKo:
        "브라우저 WebGL/WASM 신경망으로 AI 배경 교체, 인물 앞·뒤 오버레이, 468포인트 얼굴 위치·각도 추적 일러스트 마스크 합성을 즉시 수행합니다. (이미지→영상 생성 엔진 아님)",
    };
  }

  if (plugin.id === "wan21-hf-free") {
    return {
      kind: "free-hf",
      quotaPool: "hf-zerogpu",
      isConnected: true,
      supportsImageToVideo: true,
      labelKo: "HF ZeroGPU 무료 공용 풀 (Wan 2.2)",
      shortTagKo: "HF ZeroGPU 공용",
      detailKo:
        "Hugging Face ZeroGPU 공개 Space(Upsampler/wan-2-2-14b-image-to-video)로 실제 동작 영상을 생성합니다. LTX-Video와 동일한 ZeroGPU 일일 할당량을 공유합니다.",
    };
  }

  if (plugin.id === "ltx-hf-free") {
    return {
      kind: "free-hf",
      quotaPool: "hf-zerogpu",
      isConnected: true,
      supportsImageToVideo: true,
      labelKo: "HF ZeroGPU 무료 공용 풀 (LTX-Video)",
      shortTagKo: "HF ZeroGPU 공용",
      detailKo:
        "Hugging Face ZeroGPU 공개 Space(Lightricks/ltx-video-distilled)로 이미지→영상 생성과 AI 스타일 재합성(V2V)을 지원합니다. Wan 2.1과 동일한 ZeroGPU 일일 할당량을 공유합니다.",
    };
  }

  if (plugin.id === "gemini-omni") {
    return {
      kind: "gemini-real",
      quotaPool: "gemini",
      isConnected: true,
      supportsImageToVideo: true,
      labelKo: "Google Gemini 독립 엔진 (ZeroGPU 무관)",
      shortTagKo: "Gemini 독립",
      detailKo:
        "Hugging Face ZeroGPU 할당량과 완전히 독립된 Google Gemini Omni 1.2 Flash 엔진입니다. Settings > Secrets의 유료 GEMINI_API_KEY로 최대 6장 참조 MP4 영상을 생성합니다.",
    };
  }

  const trimmedUrl = plugin.endpointUrl?.trim() ?? "";
  if (trimmedUrl.length > 0) {
    if (isLoopbackEndpointUrl(trimmedUrl)) {
      if (isBrowserLocalRuntime()) {
        return {
          kind: "external-api",
          quotaPool: "external",
          isConnected: true,
          supportsImageToVideo: true,
          labelKo: "로컬 GPU API 직결 (PC 실행 모드)",
          shortTagKo: "로컬 GPU 직결",
          detailKo: `내 PC에서 실행 중인 로컬 GPU 엔드포인트(${trimmedUrl})로 직접 요청을 보내 ZeroGPU 할당량 없이 영상을 생성·합성합니다.`,
        };
      }
      return {
        kind: "local-only",
        quotaPool: "external",
        isConnected: false,
        supportsImageToVideo: true,
        labelKo: "로컬 전용 주소 (로컬 실행 또는 터널 URL 필요)",
        shortTagKo: "로컬 주소",
        detailKo: `현재 주소(${trimmedUrl})는 내 PC 내부 루프백 주소여서 클라우드 미리보기에서는 접속할 수 없습니다. 소스를 다운로드해 로컬 IDE(localhost:3000)에서 실행하면 바로 연결되며, 클라우드에서는 Cloudflare Tunnel·ngrok 공개 HTTPS 주소를 입력해 주세요.`,
      };
    }

    return {
      kind: "external-api",
      quotaPool: "external",
      isConnected: true,
      supportsImageToVideo: true,
      labelKo: "외부 AI API 독립 연동",
      shortTagKo: "외부 API 독립",
      detailKo: `등록된 원격 엔드포인트(${trimmedUrl})로 이미지와 최적화 프롬프트를 전송해 ZeroGPU와 독립적으로 영상을 생성·합성합니다.`,
    };
  }

  return {
    kind: "unconfigured",
    quotaPool: "none",
    isConnected: false,
    supportsImageToVideo: true,
    labelKo: "외부 API URL 미입력",
    shortTagKo: "URL 미설정",
    detailKo:
      "외부 API 엔드포인트 URL이 비어 있습니다. 메뉴 1에서 원격 HTTPS URL(Fal·Replicate 프록시, 원격 ComfyUI 등)을 입력하면 독립 엔진으로 사용할 수 있습니다.",
  };
}

export function isPluginReadyForVideo(plugin: AiPlugin | undefined): boolean {
  if (!plugin || !plugin.enabled) return false;
  const conn = getPluginConnectionInfo(plugin);
  if (!conn.isConnected || !conn.supportsImageToVideo) return false;
  const remaining = Math.max(0, plugin.quotaLimit - plugin.usedTokens);
  return remaining > 0;
}

export function getIndependentAlternativePlugins(
  plugins: AiPlugin[],
  currentPlugin: AiPlugin
): AiPlugin[] {
  const currentConn = getPluginConnectionInfo(currentPlugin);
  return plugins
    .filter((p) => {
      if (p.id === currentPlugin.id || !p.enabled) return false;
      const conn = getPluginConnectionInfo(p);
      if (!conn.isConnected || !conn.supportsImageToVideo) return false;
      if (p.quotaLimit - p.usedTokens <= 0) return false;
      // Exclude plugins that share the exact same exhausted quota pool (e.g., Wan 2.1 <-> LTX-Video)
      if (
        currentConn.quotaPool === "hf-zerogpu" &&
        conn.quotaPool === "hf-zerogpu"
      ) {
        return false;
      }
      return true;
    })
    .sort((a, b) => {
      const ca = getPluginConnectionInfo(a);
      const cb = getPluginConnectionInfo(b);
      // Prefer Local GPU, then Gemini or connected external API first when leaving ZeroGPU
      const rank = (k: PluginConnectionKind) =>
        k === "local-gpu" ? 0 : k === "gemini-real" ? 1 : k === "external-api" ? 2 : 3;
      return rank(ca.kind) - rank(cb.kind) || a.priority - b.priority;
    });
}

export function isPluginReadyForComposite(
  plugin: AiPlugin | undefined,
  _mode?: CompositeMode
): boolean {
  if (!plugin || !plugin.enabled) return false;
  const conn = getPluginConnectionInfo(plugin);
  if (!conn.isConnected) return false;
  const remaining = Math.max(0, plugin.quotaLimit - plugin.usedTokens);
  if (remaining <= 0) return false;

  return conn.kind === "free-local-ai" || conn.kind === "external-api";
}

export function pickBestUsablePluginId(plugins: AiPlugin[]): string {
  // 0. Prefer Local PC RTX GPU when running on localhost
  const localGpuPlugin = plugins.find((p) => {
    const conn = getPluginConnectionInfo(p);
    return (
      p.enabled &&
      conn.kind === "local-gpu" &&
      conn.isConnected &&
      p.quotaLimit - p.usedTokens > 0
    );
  });
  if (localGpuPlugin) {
    return localGpuPlugin.id;
  }

  // 1. Prefer enabled built-in free AI API plugins with remaining tokens
  const freeConnected = plugins.filter((p) => {
    const conn = getPluginConnectionInfo(p);
    return (
      p.enabled &&
      conn.kind === "free-hf" &&
      p.quotaLimit - p.usedTokens > 0
    );
  });
  if (freeConnected.length > 0) {
    const nominal = freeConnected.find(
      (p) => (p.usedTokens / Math.max(1, p.quotaLimit)) * 100 < p.warningThresholdPct
    );
    return (nominal ?? freeConnected[0]).id;
  }

  // 2. Next prefer enabled Gemini or non-local external API
  const otherConnected = plugins.filter((p) => isPluginReadyForVideo(p));
  if (otherConnected.length > 0) {
    return otherConnected[0].id;
  }

  // 3. Fallback to any free-hf plugin
  const anyFreeHf = plugins.find(
    (p) => getPluginConnectionInfo(p).kind === "free-hf"
  );
  return anyFreeHf?.id ?? plugins[0]?.id ?? "wan21-hf-free";
}

export function pickBestCompositePluginId(
  plugins: AiPlugin[],
  mode: CompositeMode = "face-swap"
): string {
  const localMatte = plugins.find(
    (p) =>
      getPluginConnectionInfo(p).kind === "free-local-ai" &&
      isPluginReadyForComposite(p, mode)
  );
  if (localMatte) return localMatte.id;

  const ext = plugins.find(
    (p) =>
      getPluginConnectionInfo(p).kind === "external-api" &&
      isPluginReadyForComposite(p, mode)
  );
  if (ext) return ext.id;

  const anyMatte = plugins.find(
    (p) => getPluginConnectionInfo(p).kind === "free-local-ai"
  );
  return anyMatte?.id ?? plugins[0]?.id ?? "mediapipe-ai-matte";
}
