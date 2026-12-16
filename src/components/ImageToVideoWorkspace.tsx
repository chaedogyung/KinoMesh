import { useEffect, useRef, useState } from "react";
import {
  AlertTriangle,
  ArrowRight,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  ChevronUp,
  Cpu,
  Download,
  Eye,
  EyeOff,
  Film,
  ImagePlus,
  KeyRound,
  Loader2,
  Play,
  RefreshCw,
  RotateCcw,
  SlidersHorizontal,
  Square,
  Trash2,
  X,
} from "lucide-react";
import {
  MAX_UPLOAD_IMAGES,
  formatFileSize,
  processUploadedImageFiles,
} from "../lib/imageUtils";
import { getPluginConnectionInfo } from "../lib/pluginCapabilities";
import { calculateRunCost, getHealthStatus } from "../lib/tokenGuard";
import type { AiPlugin } from "../types/plugin";
import type {
  GeneratedVideoClip,
  ImageSequenceMode,
  ServerEngineHealth,
  UploadedSourceImage,
  VideoAspectRatio,
  VideoDurationSec,
  VideoGenerationError,
  VideoGenerationProgress,
  VideoResolution,
} from "../types/video";

export interface VideoGenerationRequest {
  images: UploadedSourceImage[];
  prompt: string;
  mode: ImageSequenceMode;
  aspectRatio: VideoAspectRatio;
  durationSec: VideoDurationSec;
  resolution: VideoResolution;
  multiplier: number;
  geminiApiKey?: string;
}

interface ImageToVideoWorkspaceProps {
  plugins: AiPlugin[];
  activePlugin: AiPlugin;
  independentAlternatives: AiPlugin[];
  serverHealth: ServerEngineHealth | null;
  images: UploadedSourceImage[];
  prompt: string;
  mode: ImageSequenceMode;
  aspectRatio: VideoAspectRatio;
  durationSec: VideoDurationSec;
  resolution: VideoResolution;
  isGenerating: boolean;
  progress: VideoGenerationProgress | null;
  errorInfo: VideoGenerationError | null;
  clips: GeneratedVideoClip[];
  activeClipId: string | null;
  onSelectEngine: (pluginId: string) => void;
  onChangeImages: (next: UploadedSourceImage[]) => void;
  onChangePrompt: (next: string) => void;
  onChangeMode: (next: ImageSequenceMode) => void;
  onChangeAspectRatio: (next: VideoAspectRatio) => void;
  onChangeDurationSec: (next: VideoDurationSec) => void;
  onChangeResolution: (next: VideoResolution) => void;
  onSelectClip: (clipId: string) => void;
  onGoToEngineSelect: () => void;
  onSwitchToPluginAndRetry: (pluginId: string, req: VideoGenerationRequest) => void;
  onRequestGenerate: (req: VideoGenerationRequest) => void;
  onCancelGenerate: () => void;
  onRefreshServerHealth?: () => Promise<void> | void;
  onNotify: (msg: string) => void;
}

const DURATION_OPTIONS: Array<{
  sec: VideoDurationSec;
  label: string;
  multiplier: number;
}> = [
  { sec: 4, label: "4초", multiplier: 1.0 },
  { sec: 6, label: "6초", multiplier: 1.5 },
  { sec: 10, label: "10초", multiplier: 2.5 },
];

const QUICK_ACTION_CUES = [
  "자리에서 천천히 일어나 뒤를 돌아본다",
  "카메라를 바라보며 자연스럽게 미소 짓는다",
  "두 팔을 부드럽게 머리 위로 들어 올린다",
  "천천히 앞으로 걸어 나오며 시선을 돌린다",
  "카메라가 피사체 주위를 부드럽게 회전한다",
];

function formatClipTime(ts: number): string {
  return new Date(ts).toLocaleTimeString("ko-KR", {
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
  });
}

export function ImageToVideoWorkspace({
  plugins,
  activePlugin,
  independentAlternatives,
  serverHealth,
  images,
  prompt,
  mode,
  aspectRatio,
  durationSec,
  resolution,
  isGenerating,
  progress,
  errorInfo,
  clips,
  activeClipId,
  onSelectEngine,
  onChangeImages,
  onChangePrompt,
  onChangeMode,
  onChangeAspectRatio,
  onChangeDurationSec,
  onChangeResolution,
  onSelectClip,
  onGoToEngineSelect,
  onSwitchToPluginAndRetry,
  onRequestGenerate,
  onCancelGenerate,
  onRefreshServerHealth,
  onNotify,
}: ImageToVideoWorkspaceProps) {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [isDragging, setIsDragging] = useState(false);
  const [elapsedSec, setElapsedSec] = useState(0);
  const [showRawError, setShowRawError] = useState(true);
  const [isRefreshingGpu, setIsRefreshingGpu] = useState(false);
  const [geminiApiKey, setGeminiApiKey] = useState<string>(() => {
    try {
      return localStorage.getItem("kinomesh_gemini_api_key") || "";
    } catch {
      return "";
    }
  });
  const [showGeminiKey, setShowGeminiKey] = useState(false);

  useEffect(() => {
    try {
      if (geminiApiKey.trim()) {
        localStorage.setItem("kinomesh_gemini_api_key", geminiApiKey.trim());
      } else {
        localStorage.removeItem("kinomesh_gemini_api_key");
      }
    } catch {
      // ignore storage errors
    }
  }, [geminiApiKey]);

  useEffect(() => {
    if (errorInfo) {
      setShowRawError(true);
    }
  }, [errorInfo]);

  useEffect(() => {
    if (!isGenerating) {
      setElapsedSec(0);
      return;
    }
    const started = performance.now();
    const timer = window.setInterval(() => {
      setElapsedSec((performance.now() - started) / 1000);
    }, 200);
    return () => window.clearInterval(timer);
  }, [isGenerating]);

  const durationMeta =
    DURATION_OPTIONS.find((d) => d.sec === durationSec) ?? DURATION_OPTIONS[1];
  const estimatedCost = calculateRunCost(
    activePlugin,
    durationMeta.multiplier,
    null
  );
  const remainingTokens = Math.max(
    0,
    activePlugin.quotaLimit - activePlugin.usedTokens
  );
  const health = getHealthStatus(activePlugin);
  const conn = getPluginConnectionInfo(activePlugin);
  const geminiPlugin = plugins.find((p) => p.id === "gemini-omni") ?? null;

  // Show only genuinely connected image-to-video engines in the selector
  const selectableVideoEngines = plugins.filter((p) => {
    if (p.id === activePlugin.id) return true;
    const pConn = getPluginConnectionInfo(p);
    return pConn.supportsImageToVideo && pConn.isConnected;
  });

  const needsHfTokenAttention =
    conn.kind === "free-hf" &&
    serverHealth !== null &&
    (!serverHealth.hasHfToken || !serverHealth.hfTokenValidPrefix);

  const activeClip =
    clips.find((c) => c.id === activeClipId) ?? clips[0] ?? null;

  const isReadyToGenerate =
    !isGenerating &&
    images.length > 0 &&
    prompt.trim().length > 0;

  async function handleIncomingFiles(files: FileList | File[] | null) {
    if (!files || files.length === 0) return;
    const { added, skippedOverLimit, skippedInvalid } =
      await processUploadedImageFiles(files, images.length);

    if (added.length > 0) {
      onChangeImages([...images, ...added]);
    }
    if (skippedOverLimit > 0) {
      onNotify(
        `이미지는 최대 ${MAX_UPLOAD_IMAGES}장까지 업로드할 수 있어 ${skippedOverLimit}장은 제외되었습니다.`
      );
    } else if (skippedInvalid > 0 && added.length === 0) {
      onNotify("이미지 파일(JPG, PNG, WebP 등)만 업로드할 수 있습니다.");
    }
  }

  function handleMoveImage(index: number, direction: -1 | 1) {
    const target = index + direction;
    if (target < 0 || target >= images.length) return;
    const next = [...images];
    const [moved] = next.splice(index, 1);
    next.splice(target, 0, moved);
    onChangeImages(next);
  }

  function handleRemoveImage(id: string) {
    const found = images.find((img) => img.id === id);
    if (found) URL.revokeObjectURL(found.previewUrl);
    onChangeImages(images.filter((img) => img.id !== id));
  }

  function handleClearAllImages() {
    for (const img of images) {
      URL.revokeObjectURL(img.previewUrl);
    }
    onChangeImages([]);
  }

  function handleAppendCue(cue: string) {
    const trimmed = prompt.trim();
    if (!trimmed) {
      onChangePrompt(cue);
      return;
    }
    if (trimmed.includes(cue)) return;
    onChangePrompt(`${trimmed}. ${cue}`);
  }

  function buildCurrentRequest(): VideoGenerationRequest {
    return {
      images,
      prompt: prompt.trim(),
      mode,
      aspectRatio,
      durationSec,
      resolution,
      multiplier: durationMeta.multiplier,
      geminiApiKey: geminiApiKey.trim() || undefined,
    };
  }

  function triggerGenerate() {
    if (images.length === 0) {
      onNotify("먼저 이미지를 1장 이상 업로드해 주세요.");
      return;
    }
    if (!prompt.trim()) {
      onNotify("인물이나 장면의 움직임을 설명하는 프롬프트를 입력해 주세요.");
      return;
    }
    onRequestGenerate(buildCurrentRequest());
  }

  return (
    <div className="space-y-6">
      {/* Page Heading */}
      <header className="border-b border-white/[0.08] pb-5">
        <h1 className="font-display text-2xl font-semibold tracking-tight text-zinc-100">
          이미지 → 영상 변환
        </h1>
        <p className="mt-1 text-sm text-zinc-400">
          업로드한 이미지와 한국어 동작 프롬프트를 실제 생성형 AI 영상 모델로 전달해 인물·장면이 직접 움직이는 영상을 생성하고 재생합니다.
        </p>
      </header>

      {/* Direct Engine Switcher Bar (Always respects user choice, synced with Menu 1) */}
      <section
        aria-label="선택된 영상 생성 엔진"
        className="space-y-3 rounded-xl border border-white/[0.08] bg-[#121216] px-5 py-4"
      >
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="min-w-0 flex-1">
            <label
              htmlFor="video-engine-select"
              className="block text-xs font-medium text-zinc-400"
            >
              현재 실행 엔진 (선택한 엔진으로 고정 실행되며 자동으로 되돌아가지 않습니다)
            </label>
            <div className="mt-1.5 flex flex-wrap items-center gap-2.5">
              <select
                id="video-engine-select"
                disabled={isGenerating}
                value={activePlugin.id}
                onChange={(e) => onSelectEngine(e.target.value)}
                className="min-w-[260px] max-w-full flex-1 sm:flex-none sm:w-[380px] rounded-lg border border-white/[0.14] bg-[#09090B] px-3 py-2 text-xs font-medium text-zinc-100 focus:border-amber-500 focus:outline-none disabled:opacity-50 cursor-pointer"
              >
                {selectableVideoEngines.map((p) => {
                  const pConn = getPluginConnectionInfo(p);
                  return (
                    <option key={p.id} value={p.id}>
                      {p.name} [{pConn.shortTagKo}]
                    </option>
                  );
                })}
              </select>

              <span
                className={`text-xs font-medium ${
                  conn.kind === "gemini-real"
                    ? "text-sky-400"
                    : conn.kind === "local-gpu" ||
                      conn.kind === "free-hf" ||
                      conn.kind === "external-api"
                    ? "text-emerald-400"
                    : "text-amber-400"
                }`}
              >
                {conn.labelKo}
              </span>
            </div>
          </div>

          <button
            type="button"
            onClick={onGoToEngineSelect}
            className="inline-flex items-center gap-1.5 rounded-lg border border-white/[0.12] bg-[#18181D] px-3.5 py-2 text-xs font-medium text-zinc-200 hover:bg-[#22222A] hover:text-zinc-100 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            <SlidersHorizontal className="h-3.5 w-3.5" />
            플러그인 · 외부 URL 관리
          </button>
        </div>

        {/* Concise Engine Pool & Server Key Metadata Strip */}
        <div className="flex flex-wrap items-center gap-x-3 gap-y-1 border-t border-white/[0.06] pt-2.5 text-xs text-zinc-400">
          <span className="font-mono-tabular text-zinc-300">
            잔여 {remainingTokens.toLocaleString()} /{" "}
            {activePlugin.quotaLimit.toLocaleString()} 토큰
          </span>
          <span className="text-zinc-700">·</span>
          <span
            className={
              health.status === "exhausted"
                ? "text-rose-400 font-medium"
                : health.status === "warning"
                ? "text-amber-400 font-medium"
                : health.status === "disabled"
                ? "text-zinc-500"
                : "text-emerald-400 font-medium"
            }
          >
            {health.labelKo}
          </span>
          {conn.kind === "local-gpu" && (
            <>
              <span className="text-zinc-700">·</span>
              <span
                className={`inline-flex items-center gap-1.5 ${
                  serverHealth?.localGpu?.reachable &&
                  serverHealth?.localGpu?.i2vAvailable
                    ? "text-emerald-300"
                    : "text-amber-300"
                }`}
              >
                <Cpu className="h-3.5 w-3.5 shrink-0" />
                {serverHealth?.localGpu?.reachable
                  ? serverHealth.localGpu.i2vAvailable
                    ? `${serverHealth.localGpu.gpuName || "NVIDIA RTX GPU"}${
                        serverHealth.localGpu.vramTotalMb
                          ? ` (${serverHealth.localGpu.vramTotalMb}MB VRAM)`
                          : ""
                      } · CUDA 연결됨 (${serverHealth.localGpu.i2vModelId || "LTX-Video"})`
                    : "로컬 GPU 서버 응답함 · CUDA/diffusers 패키지 설치 필요"
                  : "로컬 GPU 서버 미실행 (127.0.0.1:8765)"}
              </span>
              {onRefreshServerHealth && (
                <button
                  type="button"
                  disabled={isRefreshingGpu}
                  onClick={async () => {
                    setIsRefreshingGpu(true);
                    try {
                      await onRefreshServerHealth();
                    } finally {
                      setIsRefreshingGpu(false);
                    }
                  }}
                  className="inline-flex items-center gap-1 rounded border border-white/[0.12] bg-[#18181D] px-2 py-0.5 text-[11px] text-zinc-300 hover:bg-[#22222A] hover:text-zinc-100 disabled:opacity-50 cursor-pointer"
                >
                  <RefreshCw
                    className={`h-3 w-3 ${isRefreshingGpu ? "animate-spin" : ""}`}
                  />
                  상태 새로고침
                </button>
              )}
            </>
          )}
          {conn.kind === "free-hf" && (
            <>
              <span className="text-zinc-700">·</span>
              <span className="text-zinc-400">
                {serverHealth?.hasHfToken
                  ? serverHealth.hfTokenValidPrefix
                    ? "서버 HF_TOKEN 인증 적용됨"
                    : "서버 HF_TOKEN 형식 점검 필요 (hf_ 접두사)"
                  : "서버 HF_TOKEN 미등록 (익명 공용 IP 할당량)"}
                {" · "}Wan 2.1과 LTX-Video는 같은 HF ZeroGPU 일일 할당량을 공유합니다
              </span>
            </>
          )}
          {conn.kind === "gemini-real" && (
            <>
              <span className="text-zinc-700">·</span>
              <span
                className={
                  geminiApiKey.trim() || serverHealth?.hasGeminiKey
                    ? "text-sky-300"
                    : "text-amber-300"
                }
              >
                {geminiApiKey.trim()
                  ? "사용자 입력 GEMINI_API_KEY 적용됨 · ZeroGPU 할당량과 완전 독립 실행"
                  : serverHealth?.hasGeminiKey
                    ? "서버 GEMINI_API_KEY 감지됨 · ZeroGPU 할당량과 완전 독립 실행"
                    : "GEMINI_API_KEY 미등록 (아래 입력란 또는 .env에 등록 필요)"}
              </span>
            </>
          )}
          {conn.kind === "external-api" && activePlugin.endpointUrl && (
            <>
              <span className="text-zinc-700">·</span>
              <span className="font-mono-tabular text-zinc-300 truncate max-w-[360px]">
                {activePlugin.endpointUrl.trim()}
              </span>
            </>
          )}
        </div>

        {conn.kind === "gemini-real" && (
          <div className="flex flex-wrap items-center gap-2 border-t border-white/[0.06] pt-3">
            <label
              htmlFor="gemini-api-key-input"
              className="flex items-center gap-1.5 text-xs font-medium text-zinc-300"
            >
              <KeyRound className="h-3.5 w-3.5 text-sky-400" />
              Gemini API Key
            </label>
            <div className="relative flex min-w-[260px] flex-1 items-center">
              <input
                id="gemini-api-key-input"
                type={showGeminiKey ? "text" : "password"}
                value={geminiApiKey}
                disabled={isGenerating}
                onChange={(e) => setGeminiApiKey(e.target.value)}
                placeholder={
                  serverHealth?.hasGeminiKey
                    ? "서버 .env 키 사용 중 (다른 키로 덮어쓰려면 입력)"
                    : "Gemini API 키를 입력하세요"
                }
                className="w-full rounded-lg border border-white/[0.14] bg-[#09090B] py-1.5 pl-3 pr-16 font-mono text-xs text-zinc-100 placeholder:text-zinc-500 focus:border-sky-500 focus:outline-none disabled:opacity-50"
              />
              <div className="absolute right-1.5 flex items-center gap-1">
                <button
                  type="button"
                  onClick={() => setShowGeminiKey((v) => !v)}
                  className="rounded p-1 text-zinc-400 hover:bg-white/[0.06] hover:text-zinc-200"
                  title={showGeminiKey ? "키 숨기기" : "키 보기"}
                >
                  {showGeminiKey ? (
                    <EyeOff className="h-3.5 w-3.5" />
                  ) : (
                    <Eye className="h-3.5 w-3.5" />
                  )}
                </button>
                {geminiApiKey && (
                  <button
                    type="button"
                    disabled={isGenerating}
                    onClick={() => setGeminiApiKey("")}
                    className="rounded p-1 text-zinc-400 hover:bg-white/[0.06] hover:text-zinc-200 disabled:opacity-50"
                    title="입력한 키 지우기"
                  >
                    <X className="h-3.5 w-3.5" />
                  </button>
                )}
              </div>
            </div>
          </div>
        )}
      </section>

      {/* Local RTX GPU Server Setup Banner when not reachable or missing CUDA I2V */}
      {conn.kind === "local-gpu" &&
        serverHealth !== null &&
        (!serverHealth.localGpu?.reachable ||
          !serverHealth.localGpu?.i2vAvailable) && (
          <section
            role="status"
            className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-amber-500/35 bg-amber-500/[0.06] px-5 py-3.5"
          >
            <div className="min-w-0 flex-1 text-xs leading-relaxed text-zinc-200">
              <span className="font-semibold text-amber-300">
                {serverHealth.localGpu?.reachable
                  ? "로컬 RTX GPU 영상 변환 패키지 설치 필요"
                  : "로컬 RTX GPU 서버 실행 안내"}
                :{" "}
              </span>
              {serverHealth.localGpu?.reachable ? (
                <>
                  로컬 GPU 서버(127.0.0.1:8765)는 켜져 있지만 PyTorch CUDA 또는
                  diffusers 패키지가 아직 준비되지 않았습니다. PowerShell에서{" "}
                  <code className="rounded bg-black/40 px-1.5 py-0.5 font-mono text-[11px] text-amber-200">
                    .\local-gpu\start_rtx_server.ps1
                  </code>
                  를 다시 실행해 주세요.
                </>
              ) : (
                <>
                  내 PC 그래픽카드(RTX GPU)로 이미지를 영상으로 변환하려면
                  프로젝트 폴더에서{" "}
                  <code className="rounded bg-black/40 px-1.5 py-0.5 font-mono text-[11px] text-amber-200">
                    .\local-gpu\start_rtx_server.ps1
                  </code>
                  를 실행해 로컬 GPU 서버(127.0.0.1:8765)를 켠 뒤 아래 버튼으로
                  연결 상태를 확인해 주세요.
                </>
              )}
            </div>
            {onRefreshServerHealth && (
              <button
                type="button"
                disabled={isRefreshingGpu}
                onClick={async () => {
                  setIsRefreshingGpu(true);
                  try {
                    await onRefreshServerHealth();
                  } finally {
                    setIsRefreshingGpu(false);
                  }
                }}
                className="inline-flex items-center gap-1.5 rounded-lg bg-amber-500 px-3.5 py-2 text-xs font-semibold text-zinc-950 hover:bg-amber-400 transition-colors whitespace-nowrap shrink-0 cursor-pointer disabled:opacity-50"
              >
                <RefreshCw
                  className={`h-3.5 w-3.5 ${isRefreshingGpu ? "animate-spin" : ""}`}
                />
                GPU 연결 다시 확인
              </button>
            )}
          </section>
        )}

      {/* HF_TOKEN Advisory Banner with One-Click Switch to Gemini Omni */}
      {needsHfTokenAttention && (
        <section
          role="status"
          className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-sky-500/30 bg-sky-500/[0.06] px-5 py-3.5"
        >
          <div className="min-w-0 flex-1 text-xs leading-relaxed text-zinc-200">
            <span className="font-semibold text-sky-300">
              {serverHealth?.hasHfToken
                ? "HF_TOKEN 형식 점검 필요"
                : "HF_TOKEN 미등록 안내"}
              :{" "}
            </span>
            {serverHealth?.hasHfToken
              ? "현재 Secrets의 HF_TOKEN이 hf_로 시작하지 않아 익명 공용 IP 할당량으로 실행됩니다. Settings > Secrets에 hf_ 토큰을 등록하거나, ZeroGPU와 무관한 Gemini Omni 1.2 Flash로 전환해 주세요."
              : "익명 공용 IP는 일일 ZeroGPU 할당량이 빠르게 소진될 수 있습니다. Settings > Secrets에 무료 hf_ 토큰을 등록하거나 Gemini Omni 1.2 Flash로 바로 전환해 보세요."}
          </div>
          {geminiPlugin && (
            <button
              type="button"
              onClick={() => onSelectEngine(geminiPlugin.id)}
              className="inline-flex items-center gap-1.5 rounded-lg bg-amber-500 px-3.5 py-2 text-xs font-semibold text-zinc-950 hover:bg-amber-400 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              Gemini Omni 1.2 Flash로 전환
              <ArrowRight className="h-3.5 w-3.5" />
            </button>
          )}
        </section>
      )}

      {/* Non-Ready / Local-Only / Composite-Only Honest Guidance Banner */}
      {(!conn.isConnected || !conn.supportsImageToVideo) && (
        <section
          role="alert"
          className="flex flex-wrap items-center justify-between gap-4 rounded-xl border border-amber-500/35 bg-amber-500/[0.06] px-5 py-4"
        >
          <div className="flex min-w-0 items-start gap-3">
            <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0 text-amber-400" />
            <div className="min-w-0">
              <div className="text-sm font-semibold text-zinc-100">
                {!conn.supportsImageToVideo
                  ? `${activePlugin.name}은(는) AI 영상 합성 전용 엔진입니다`
                  : conn.kind === "local-only"
                  ? `${activePlugin.name}의 주소(${activePlugin.endpointUrl?.trim()})는 로컬 전용 주소입니다`
                  : `${activePlugin.name}은(는) 아직 외부 API URL이 입력되지 않았습니다`}
              </div>
              <p className="mt-1 text-xs leading-relaxed text-zinc-300">
                {conn.detailKo}
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2 shrink-0">
            {independentAlternatives.slice(0, 2).map((alt) => (
              <button
                key={alt.id}
                type="button"
                onClick={() => onSelectEngine(alt.id)}
                className="inline-flex items-center gap-1.5 rounded-lg bg-amber-500 px-3 py-2 text-xs font-semibold text-zinc-950 hover:bg-amber-400 transition-colors whitespace-nowrap cursor-pointer"
              >
                {alt.name} 선택
                <ArrowRight className="h-3.5 w-3.5" />
              </button>
            ))}
            <button
              type="button"
              onClick={onGoToEngineSelect}
              className="inline-flex items-center gap-1.5 rounded-lg border border-white/[0.14] bg-[#18181D] px-3.5 py-2 text-xs font-medium text-zinc-200 hover:bg-[#22222A] transition-colors whitespace-nowrap cursor-pointer"
            >
              메뉴 1에서 URL 설정
            </button>
          </div>
        </section>
      )}

      {/* Main 2-Column Studio Grid */}
      <div className="grid grid-cols-1 gap-6 xl:grid-cols-[minmax(0,1fr)_minmax(0,1.08fr)]">
        {/* Left Column: Multi-Image Upload + Prompt + Output Options + Generate CTA */}
        <section className="space-y-5 rounded-xl border border-white/[0.08] bg-[#121216] p-5">
          {/* 1. Multi-Image Uploader */}
          <div>
            <div className="flex items-center justify-between gap-2">
              <div>
                <h2 className="font-display text-sm font-semibold text-zinc-100">
                  1. 이미지 업로드
                </h2>
                <p className="mt-0.5 text-xs text-zinc-400">
                  여러 장을 한 번에 선택하거나 끌어다 놓을 수 있습니다 (최대{" "}
                  {MAX_UPLOAD_IMAGES}장).
                </p>
              </div>
              <div className="flex items-center gap-3 shrink-0">
                <span className="text-xs font-mono-tabular text-zinc-400">
                  {images.length} / {MAX_UPLOAD_IMAGES}장
                </span>
                {images.length > 0 && (
                  <button
                    type="button"
                    disabled={isGenerating}
                    onClick={handleClearAllImages}
                    className="inline-flex items-center gap-1 text-xs text-zinc-400 hover:text-rose-400 disabled:opacity-40 cursor-pointer whitespace-nowrap"
                  >
                    <Trash2 className="h-3.5 w-3.5" />
                    전체 비우기
                  </button>
                )}
              </div>
            </div>

            <input
              ref={fileInputRef}
              type="file"
              accept="image/*"
              multiple
              className="hidden"
              onChange={(e) => {
                void handleIncomingFiles(e.target.files);
                e.target.value = "";
              }}
            />

            {/* Dropzone */}
            <div
              role="button"
              tabIndex={0}
              onClick={() => {
                if (!isGenerating && images.length < MAX_UPLOAD_IMAGES) {
                  fileInputRef.current?.click();
                }
              }}
              onKeyDown={(e) => {
                if (
                  (e.key === "Enter" || e.key === " ") &&
                  !isGenerating &&
                  images.length < MAX_UPLOAD_IMAGES
                ) {
                  e.preventDefault();
                  fileInputRef.current?.click();
                }
              }}
              onDragOver={(e) => {
                e.preventDefault();
                if (!isGenerating) setIsDragging(true);
              }}
              onDragLeave={() => setIsDragging(false)}
              onDrop={(e) => {
                e.preventDefault();
                setIsDragging(false);
                if (!isGenerating) {
                  void handleIncomingFiles(e.dataTransfer.files);
                }
              }}
              className={`mt-3 flex flex-col items-center justify-center rounded-lg border border-dashed px-4 py-6 text-center transition-colors ${
                images.length >= MAX_UPLOAD_IMAGES
                  ? "border-white/[0.06] bg-[#0D0D11] opacity-60 cursor-not-allowed"
                  : isDragging
                  ? "border-amber-500 bg-amber-500/10 cursor-pointer"
                  : "border-white/[0.14] bg-[#0B0B0F] hover:border-amber-500/60 hover:bg-[#14141A] cursor-pointer"
              }`}
            >
              <ImagePlus className="h-5 w-5 text-amber-400" />
              <div className="mt-2 text-xs font-medium text-zinc-200">
                {images.length >= MAX_UPLOAD_IMAGES
                  ? `최대 ${MAX_UPLOAD_IMAGES}장 업로드 완료`
                  : "클릭하여 이미지 여러 장 선택 또는 여기에 드래그"}
              </div>
              <div className="mt-1 text-[11px] text-zinc-500">
                JPG · PNG · WebP 지원 · 업로드 후 좌우 버튼으로 참조 순서 변경 가능
              </div>
            </div>

            {/* Uploaded Thumbnails Grid */}
            {images.length > 0 && (
              <div className="mt-3 grid grid-cols-2 gap-2.5 sm:grid-cols-3">
                {images.map((img, idx) => (
                  <div
                    key={img.id}
                    className="group overflow-hidden rounded-lg border border-white/[0.08] bg-[#0D0D11]"
                  >
                    <div className="relative aspect-video w-full overflow-hidden bg-zinc-950">
                      <img
                        src={img.previewUrl}
                        alt={`업로드 이미지 ${idx + 1} - ${img.fileName}`}
                        referrerPolicy="no-referrer"
                        className="h-full w-full object-cover"
                      />
                      <div className="absolute inset-x-0 bottom-0 flex items-center justify-between bg-gradient-to-t from-black/85 via-black/40 to-transparent px-2 py-1.5">
                        <span className="font-mono-tabular text-[11px] font-semibold text-zinc-100">
                          {String(idx + 1).padStart(2, "0")}
                        </span>
                        <div className="flex items-center gap-1">
                          <button
                            type="button"
                            disabled={idx === 0 || isGenerating}
                            onClick={() => handleMoveImage(idx, -1)}
                            aria-label="이전 순서로 이동"
                            className="flex h-6 w-6 items-center justify-center rounded bg-black/60 text-zinc-200 hover:bg-amber-500 hover:text-zinc-950 disabled:opacity-30 cursor-pointer"
                          >
                            <ChevronLeft className="h-3.5 w-3.5" />
                          </button>
                          <button
                            type="button"
                            disabled={idx === images.length - 1 || isGenerating}
                            onClick={() => handleMoveImage(idx, 1)}
                            aria-label="다음 순서로 이동"
                            className="flex h-6 w-6 items-center justify-center rounded bg-black/60 text-zinc-200 hover:bg-amber-500 hover:text-zinc-950 disabled:opacity-30 cursor-pointer"
                          >
                            <ChevronRight className="h-3.5 w-3.5" />
                          </button>
                          <button
                            type="button"
                            disabled={isGenerating}
                            onClick={() => handleRemoveImage(img.id)}
                            aria-label="이미지 삭제"
                            className="flex h-6 w-6 items-center justify-center rounded bg-black/60 text-zinc-200 hover:bg-rose-500 hover:text-white disabled:opacity-30 cursor-pointer"
                          >
                            <X className="h-3.5 w-3.5" />
                          </button>
                        </div>
                      </div>
                    </div>
                    <div className="flex items-center justify-between gap-2 px-2.5 py-1.5 text-[11px]">
                      <span className="truncate text-zinc-300">
                        {img.fileName}
                      </span>
                      <span className="shrink-0 font-mono-tabular text-zinc-500">
                        {formatFileSize(img.sizeBytes)}
                      </span>
                    </div>
                  </div>
                ))}
              </div>
            )}

            {/* Multi-Image Mode Toggle */}
            {images.length >= 2 && (
              <div className="mt-3 flex flex-wrap items-center justify-between gap-2 border-t border-white/[0.06] pt-3">
                <span className="text-xs text-zinc-400">
                  멀티 이미지 반영 방식
                </span>
                <div className="flex items-center gap-1 rounded-lg border border-white/[0.08] bg-[#0B0B0F] p-1">
                  <button
                    type="button"
                    disabled={isGenerating}
                    onClick={() => onChangeMode("sequence")}
                    className={`rounded-md px-3 py-1 text-xs font-medium whitespace-nowrap transition-colors cursor-pointer ${
                      mode === "sequence"
                        ? "bg-[#22222A] text-zinc-100"
                        : "text-zinc-400 hover:text-zinc-200"
                    }`}
                  >
                    순서대로 장면 연결
                  </button>
                  <button
                    type="button"
                    disabled={isGenerating}
                    onClick={() => onChangeMode("reference")}
                    className={`rounded-md px-3 py-1 text-xs font-medium whitespace-nowrap transition-colors cursor-pointer ${
                      mode === "reference"
                        ? "bg-[#22222A] text-zinc-100"
                        : "text-zinc-400 hover:text-zinc-200"
                    }`}
                  >
                    멀티 레퍼런스 조합
                  </button>
                </div>
              </div>
            )}
          </div>

          {/* 2. Prompt Input */}
          <div className="border-t border-white/[0.08] pt-5">
            <div className="flex items-center justify-between gap-2">
              <label
                htmlFor="video-prompt-input"
                className="font-display text-sm font-semibold text-zinc-100"
              >
                2. 프롬프트 입력
              </label>
              <span className="text-[11px] text-zinc-400">
                한국어 입력 시 AI가 영상용 영어 동작 프롬프트로 자동 최적화
              </span>
            </div>
            <textarea
              id="video-prompt-input"
              rows={4}
              disabled={isGenerating}
              value={prompt}
              onChange={(e) => onChangePrompt(e.target.value)}
              placeholder="예: 소파에 앉아 있던 인물이 천천히 일어나 뒤를 돌아본 뒤, 다시 카메라 쪽으로 몸을 돌려 미소 지으며 두 팔을 머리 위로 올린다."
              className="mt-2 w-full resize-y rounded-lg border border-white/[0.1] bg-[#09090B] px-3.5 py-2.5 text-sm leading-relaxed text-zinc-100 placeholder:text-zinc-600 focus:border-amber-500 focus:outline-none disabled:opacity-60"
            />

            {/* Real Subject/Camera Action Cues */}
            <div className="mt-2.5 flex flex-wrap items-center gap-1.5">
              {QUICK_ACTION_CUES.map((cue) => (
                <button
                  key={cue}
                  type="button"
                  disabled={isGenerating}
                  onClick={() => handleAppendCue(cue)}
                  className="rounded-md border border-white/[0.08] bg-[#18181D] px-2.5 py-1 text-[11px] text-zinc-300 hover:border-amber-500/50 hover:text-zinc-100 transition-colors cursor-pointer disabled:opacity-40 whitespace-nowrap"
                >
                  + {cue}
                </button>
              ))}
            </div>
          </div>

          {/* 3. Output Settings */}
          <div className="grid grid-cols-1 gap-3 border-t border-white/[0.08] pt-5 sm:grid-cols-3">
            <div>
              <div className="mb-1.5 text-xs text-zinc-400">화면 비율</div>
              <div className="grid grid-cols-2 gap-1 rounded-lg border border-white/[0.08] bg-[#09090B] p-1">
                {(["16:9", "9:16"] as VideoAspectRatio[]).map((ratio) => (
                  <button
                    key={ratio}
                    type="button"
                    disabled={isGenerating}
                    onClick={() => onChangeAspectRatio(ratio)}
                    className={`rounded-md py-1.5 text-xs font-mono-tabular font-medium transition-colors cursor-pointer ${
                      aspectRatio === ratio
                        ? "bg-[#22222A] text-zinc-100"
                        : "text-zinc-400 hover:text-zinc-200"
                    }`}
                  >
                    {ratio}
                  </button>
                ))}
              </div>
            </div>

            <div>
              <div className="mb-1.5 text-xs text-zinc-400">영상 길이</div>
              <div className="grid grid-cols-3 gap-1 rounded-lg border border-white/[0.08] bg-[#09090B] p-1">
                {DURATION_OPTIONS.map((opt) => (
                  <button
                    key={opt.sec}
                    type="button"
                    disabled={isGenerating}
                    onClick={() => onChangeDurationSec(opt.sec)}
                    className={`rounded-md py-1.5 text-xs font-mono-tabular font-medium transition-colors cursor-pointer ${
                      durationSec === opt.sec
                        ? "bg-[#22222A] text-zinc-100"
                        : "text-zinc-400 hover:text-zinc-200"
                    }`}
                  >
                    {opt.label}
                  </button>
                ))}
              </div>
            </div>

            <div>
              <div className="mb-1.5 text-xs text-zinc-400">해상도</div>
              <div className="grid grid-cols-2 gap-1 rounded-lg border border-white/[0.08] bg-[#09090B] p-1">
                {(["720p", "1080p"] as VideoResolution[]).map((res) => (
                  <button
                    key={res}
                    type="button"
                    disabled={isGenerating}
                    onClick={() => onChangeResolution(res)}
                    className={`rounded-md py-1.5 text-xs font-mono-tabular font-medium transition-colors cursor-pointer ${
                      resolution === res
                        ? "bg-[#22222A] text-zinc-100"
                        : "text-zinc-400 hover:text-zinc-200"
                    }`}
                  >
                    {res}
                  </button>
                ))}
              </div>
            </div>
          </div>

          {/* 4. Primary Generate CTA */}
          <div className="border-t border-white/[0.08] pt-5">
            {isGenerating ? (
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  disabled
                  className="inline-flex flex-1 items-center justify-center gap-2 rounded-lg bg-amber-500/70 px-5 py-3 text-sm font-semibold text-zinc-950 cursor-wait"
                >
                  <Loader2 className="h-4 w-4 animate-spin" />
                  실제 AI 영상 생성 중 ({elapsedSec.toFixed(0)}초)
                </button>
                <button
                  type="button"
                  onClick={onCancelGenerate}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-white/[0.14] bg-[#18181D] px-4 py-3 text-xs font-medium text-zinc-200 hover:border-rose-500/40 hover:text-rose-300 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
                >
                  <Square className="h-3.5 w-3.5" />
                  취소
                </button>
              </div>
            ) : (
              <button
                type="button"
                onClick={triggerGenerate}
                className={`inline-flex w-full items-center justify-center gap-2 rounded-lg px-5 py-3 text-sm font-semibold active:scale-[0.99] transition-all cursor-pointer ${
                  isReadyToGenerate
                    ? "bg-amber-500 text-zinc-950 hover:bg-amber-400"
                    : "bg-amber-500/80 text-zinc-950 hover:bg-amber-400"
                }`}
              >
                <Play className="h-4 w-4" />
                영상 만들기
                <span className="font-mono-tabular text-xs font-semibold text-zinc-900/80">
                  (예상 {estimatedCost.toLocaleString()} 토큰)
                </span>
              </button>
            )}

            {!isGenerating && !isReadyToGenerate && (
              <p className="mt-2 text-center text-xs text-zinc-500">
                {images.length === 0
                  ? "이미지를 1장 이상 업로드하고 프롬프트를 입력한 뒤 영상 만들기를 눌러주세요."
                  : "동작을 설명하는 프롬프트를 입력한 뒤 영상 만들기를 눌러주세요."}
              </p>
            )}
          </div>
        </section>

        {/* Right Column: Video Playback Monitor + Session History */}
        <section className="flex flex-col gap-5">
          <div className="rounded-xl border border-white/[0.08] bg-[#121216] p-5">
            <div className="flex items-center justify-between gap-3">
              <h2 className="font-display text-sm font-semibold text-zinc-100">
                생성 영상 미리보기 및 재생
              </h2>
              {activeClip && !isGenerating && (
                <a
                  href={activeClip.videoUrl}
                  download={`kinomesh-${activeClip.id}.${activeClip.fileExtension}`}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-white/[0.12] bg-[#18181D] px-3 py-1.5 text-xs font-medium text-zinc-200 hover:bg-[#22222A] hover:text-zinc-100 transition-colors whitespace-nowrap shrink-0"
                >
                  <Download className="h-3.5 w-3.5" />
                  영상 다운로드
                </a>
              )}
            </div>

            {/* Viewport Frame */}
            <div className="mt-4 overflow-hidden rounded-lg border border-white/[0.08] bg-[#09090B]">
              <div
                className={`relative flex w-full items-center justify-center ${
                  aspectRatio === "9:16" && !activeClip
                    ? "aspect-[9/16] max-h-[540px] mx-auto"
                    : "aspect-video"
                }`}
              >
                {isGenerating ? (
                  <div className="flex w-full max-w-md flex-col items-center px-6 text-center">
                    <Loader2 className="h-8 w-8 animate-spin text-amber-400" />
                    <div className="mt-4 text-sm font-semibold text-zinc-100">
                      {progress?.stageLabel || "실제 AI 영상을 생성하고 있습니다..."}
                    </div>
                    <div className="mt-1.5 flex items-center gap-2 text-xs text-zinc-400 font-mono-tabular">
                      <span>{activePlugin.name}</span>
                      <span className="text-zinc-600">·</span>
                      <span>경과 {elapsedSec.toFixed(1)}초</span>
                      {typeof progress?.percent === "number" && (
                        <>
                          <span className="text-zinc-600">·</span>
                          <span className="text-amber-300">
                            {Math.round(progress.percent)}%
                          </span>
                        </>
                      )}
                    </div>
                    {typeof progress?.percent === "number" && (
                      <div className="mt-3 h-1.5 w-full overflow-hidden rounded-full bg-white/[0.08]">
                        <div
                          className="h-full rounded-full bg-amber-400 transition-all duration-300"
                          style={{
                            width: `${Math.max(4, Math.min(100, progress.percent))}%`,
                          }}
                        />
                      </div>
                    )}
                    {progress?.optimizedPrompt && (
                      <div className="mt-4 w-full rounded-lg border border-white/[0.08] bg-[#121216] p-3 text-left">
                        <div className="text-[11px] font-medium text-zinc-400">
                          AI 모델로 전달된 영어 동작 프롬프트
                        </div>
                        <p className="mt-1 text-xs leading-relaxed text-zinc-300">
                          {progress.optimizedPrompt}
                        </p>
                      </div>
                    )}
                  </div>
                ) : errorInfo ? (
                  <div className="flex w-full max-w-lg flex-col px-6 py-6 text-left">
                    <div className="flex items-start gap-3">
                      <AlertTriangle className="mt-0.5 h-6 w-6 shrink-0 text-rose-400" />
                      <div className="min-w-0 flex-1">
                        <div className="text-sm font-semibold text-zinc-100">
                          실제 AI 영상 생성을 완료할 수 없습니다
                        </div>
                        <p className="mt-1.5 text-xs leading-relaxed text-rose-300">
                          {errorInfo.summary}
                        </p>
                      </div>
                    </div>

                    {/* Structured Engine Execution Trace & Raw Error Diagnostics */}
                    {errorInfo.diagnostics && (
                      <div className="mt-4 rounded-lg border border-white/[0.08] bg-[#121216] p-3.5 text-xs">
                        <div className="grid grid-cols-1 gap-1.5 sm:grid-cols-2">
                          <div>
                            <span className="text-zinc-500">실제 실행 엔진: </span>
                            <span className="font-semibold text-zinc-100">
                              {errorInfo.diagnostics.executedEngine}
                            </span>
                          </div>
                          <div>
                            <span className="text-zinc-500">인증 · 연결: </span>
                            <span className="text-zinc-200">
                              {errorInfo.diagnostics.authMode}
                            </span>
                          </div>
                          <div className="sm:col-span-2">
                            <span className="text-zinc-500">호출 대상: </span>
                            <span className="font-mono-tabular text-zinc-300 break-all">
                              {errorInfo.diagnostics.providerTarget}
                            </span>
                          </div>
                        </div>

                        <div className="mt-2.5 border-t border-white/[0.06] pt-2">
                          <button
                            type="button"
                            onClick={() => setShowRawError((prev) => !prev)}
                            className="inline-flex items-center gap-1 text-[11px] font-medium text-zinc-400 hover:text-zinc-200 cursor-pointer"
                          >
                            {showRawError ? (
                              <ChevronUp className="h-3.5 w-3.5" />
                            ) : (
                              <ChevronDown className="h-3.5 w-3.5" />
                            )}
                            원문 오류 사유 {showRawError ? "숨기기" : "보기"}
                          </button>
                          {showRawError && (
                            <pre className="mt-1.5 max-h-28 overflow-auto whitespace-pre-wrap break-words rounded-md bg-[#09090B] p-2.5 font-mono text-[11px] leading-relaxed text-zinc-300">
                              {errorInfo.diagnostics.rawDetail}
                            </pre>
                          )}
                        </div>
                      </div>
                    )}

                    {/* Independent Alternative Engine Actions (never suggests same exhausted ZeroGPU pool) */}
                    <div className="mt-4 flex flex-wrap items-center gap-2">
                      {independentAlternatives.slice(0, 2).map((alt) => (
                        <button
                          key={alt.id}
                          type="button"
                          onClick={() => {
                            if (images.length > 0 && prompt.trim().length > 0) {
                              onSwitchToPluginAndRetry(
                                alt.id,
                                buildCurrentRequest()
                              );
                            } else {
                              onSelectEngine(alt.id);
                            }
                          }}
                          className="inline-flex items-center gap-1.5 rounded-lg bg-amber-500 px-3.5 py-2 text-xs font-semibold text-zinc-950 hover:bg-amber-400 cursor-pointer"
                        >
                          <Play className="h-3.5 w-3.5" />
                          {alt.name}으로 전환 · 재시도
                        </button>
                      ))}
                      <button
                        type="button"
                        onClick={triggerGenerate}
                        className="inline-flex items-center gap-1.5 rounded-lg border border-white/[0.14] bg-[#18181D] px-3.5 py-2 text-xs font-medium text-zinc-200 hover:bg-[#22222A] cursor-pointer"
                      >
                        <RotateCcw className="h-3.5 w-3.5" />
                        현재 엔진 다시 시도
                      </button>
                      <button
                        type="button"
                        onClick={onGoToEngineSelect}
                        className="inline-flex items-center gap-1.5 rounded-lg border border-white/[0.12] bg-[#18181D] px-3.5 py-2 text-xs font-medium text-zinc-200 hover:bg-[#22222A] cursor-pointer"
                      >
                        외부 API 설정 (메뉴 1)
                        <ArrowRight className="h-3.5 w-3.5" />
                      </button>
                    </div>
                  </div>
                ) : activeClip ? (
                  <video
                    key={activeClip.id}
                    src={activeClip.videoUrl}
                    controls
                    autoPlay
                    loop
                    playsInline
                    className="h-full w-full bg-black object-contain"
                  />
                ) : images.length > 0 ? (
                  <div className="relative h-full w-full">
                    <img
                      src={images[0].previewUrl}
                      alt="업로드된 첫 번째 이미지 미리보기"
                      referrerPolicy="no-referrer"
                      className="h-full w-full object-cover opacity-40"
                    />
                    <div className="absolute inset-0 flex flex-col items-center justify-center bg-gradient-to-t from-black/80 via-black/50 to-black/40 px-6 text-center">
                      <Film className="h-7 w-7 text-amber-400" />
                      <div className="mt-3 text-sm font-semibold text-zinc-100">
                        이미지 {images.length}장 준비 완료
                      </div>
                      <p className="mt-1 text-xs text-zinc-300">
                        {conn.isConnected && conn.supportsImageToVideo
                          ? `프롬프트를 입력하고 영상 만들기를 누르면 ${activePlugin.name}으로 실제 AI 영상이 생성됩니다.`
                          : "상단 엔진 선택기에서 연결된 영상 생성 엔진을 선택하거나 외부 URL을 설정해 주세요."}
                      </p>
                    </div>
                  </div>
                ) : (
                  <div className="flex flex-col items-center px-6 text-center">
                    <Film className="h-7 w-7 text-zinc-500" />
                    <div className="mt-3 text-sm font-medium text-zinc-300">
                      실제 AI 생성 영상이 여기에 재생됩니다
                    </div>
                    <p className="mt-1 text-xs text-zinc-500">
                      왼쪽에서 이미지 여러 장을 업로드하고 동작 프롬프트를 입력해 시작하세요.
                    </p>
                  </div>
                )}
              </div>
            </div>

            {/* Active Clip Metadata (Unboxed inline separators) */}
            {activeClip && !isGenerating && (
              <div className="mt-4 space-y-2 border-t border-white/[0.06] pt-3.5">
                <div className="flex flex-wrap items-center gap-2 text-xs text-zinc-400">
                  <span className="font-medium text-zinc-200">
                    {activeClip.pluginName}
                  </span>
                  <span className="text-zinc-600">·</span>
                  <span>{activeClip.engineSourceLabel}</span>
                  <span className="text-zinc-600">·</span>
                  <span className="font-mono-tabular">
                    {activeClip.aspectRatio}
                  </span>
                  <span className="text-zinc-600">·</span>
                  <span className="font-mono-tabular">
                    {activeClip.durationSec}초
                  </span>
                  <span className="text-zinc-600">·</span>
                  <span className="font-mono-tabular">
                    {activeClip.resolution}
                  </span>
                  <span className="text-zinc-600">·</span>
                  <span className="font-mono-tabular">
                    이미지 {activeClip.imageCount}장
                  </span>
                  <span className="text-zinc-600">·</span>
                  <span className="font-mono-tabular text-amber-400">
                    -{activeClip.tokensSpent.toLocaleString()} 토큰
                  </span>
                </div>

                <p className="text-xs leading-relaxed text-zinc-300">
                  입력 프롬프트: {activeClip.prompt}
                </p>

                {activeClip.optimizedPrompt &&
                  activeClip.optimizedPrompt !== activeClip.prompt && (
                    <p className="text-xs leading-relaxed text-zinc-400">
                      AI 전달 영어 프롬프트: {activeClip.optimizedPrompt}
                    </p>
                  )}
              </div>
            )}
          </div>

          {/* Session Generated Clips History */}
          {clips.length > 0 && (
            <div className="rounded-xl border border-white/[0.08] bg-[#121216] p-5">
              <div className="flex items-center justify-between">
                <h3 className="font-display text-sm font-semibold text-zinc-100">
                  이번 세션 생성 영상
                </h3>
                <span className="text-xs font-mono-tabular text-zinc-500">
                  총 {clips.length}개
                </span>
              </div>

              <div className="mt-3 divide-y divide-white/[0.06]">
                {clips.map((clip) => {
                  const selected = clip.id === activeClip?.id;
                  return (
                    <button
                      key={clip.id}
                      type="button"
                      onClick={() => onSelectClip(clip.id)}
                      className={`flex w-full items-center justify-between gap-3 py-2.5 text-left transition-colors cursor-pointer ${
                        selected
                          ? "text-zinc-100"
                          : "text-zinc-400 hover:text-zinc-200"
                      }`}
                    >
                      <div className="min-w-0 flex-1">
                        <div className="flex items-center gap-2 text-xs">
                          <span
                            className={`font-semibold ${
                              selected ? "text-amber-400" : "text-zinc-200"
                            }`}
                          >
                            {clip.pluginName}
                          </span>
                          <span className="text-zinc-600">·</span>
                          <span className="font-mono-tabular">
                            {clip.imageCount}장 · {clip.durationSec}초 ·{" "}
                            {clip.aspectRatio}
                          </span>
                        </div>
                        <p className="mt-0.5 truncate text-xs text-zinc-400">
                          {clip.prompt}
                        </p>
                      </div>
                      <span className="shrink-0 font-mono-tabular text-[11px] text-zinc-500">
                        {formatClipTime(clip.createdAt)}
                      </span>
                    </button>
                  );
                })}
              </div>
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
