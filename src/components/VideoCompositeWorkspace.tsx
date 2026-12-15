import { useEffect, useRef, useState } from "react";
import {
  AlertTriangle,
  ArrowRight,
  Film,
  ImagePlus,
  Layers,
  Loader2,
  Play,
  RotateCcw,
  SlidersHorizontal,
  Square,
  Upload,
  X,
} from "lucide-react";
import { FACE_MASK_PRESETS, getFaceMaskPreset } from "../data/faceMaskPresets";
import { renderCompositePreviewSnapshot } from "../lib/aiMattingCompositor";
import { renderFaceMaskPreviewSnapshot } from "../lib/faceMaskTracker";
import { formatFileSize, processUploadedImageFiles } from "../lib/imageUtils";
import {
  getPluginConnectionInfo,
  isPluginReadyForComposite,
} from "../lib/pluginCapabilities";
import { calculateRunCost, getHealthStatus } from "../lib/tokenGuard";
import {
  formatDurationKo,
  processUploadedVideoFile,
} from "../lib/videoFileUtils";
import type {
  BackgroundReplaceSettings,
  CompositeMode,
  CompositeProgress,
  CompositeVideoClip,
  FaceMaskSettings,
  ImageOverlaySettings,
  OverlayBlendMode,
  StyleFusionSettings,
  UploadedSourceVideo,
} from "../types/composite";
import type { AiPlugin } from "../types/plugin";
import type { UploadedSourceImage } from "../types/video";
import { VideoCompareMonitor } from "./VideoCompareMonitor";

export interface VideoCompositeRequest {
  mode: CompositeMode;
  sourceVideo: UploadedSourceVideo;
  compositeImage: UploadedSourceImage | null;
  bgSettings: BackgroundReplaceSettings;
  overlaySettings: ImageOverlaySettings;
  faceMaskSettings: FaceMaskSettings;
  styleSettings: StyleFusionSettings;
  multiplier: number;
}

interface VideoCompositeWorkspaceProps {
  activePlugin: AiPlugin;
  mode: CompositeMode;
  sourceVideo: UploadedSourceVideo | null;
  compositeImage: UploadedSourceImage | null;
  bgSettings: BackgroundReplaceSettings;
  overlaySettings: ImageOverlaySettings;
  faceMaskSettings: FaceMaskSettings;
  styleSettings: StyleFusionSettings;
  isCompositing: boolean;
  progress: CompositeProgress | null;
  errorMsg: string | null;
  clips: CompositeVideoClip[];
  activeClipId: string | null;
  onChangeMode: (next: CompositeMode) => void;
  onChangeSourceVideo: (next: UploadedSourceVideo | null) => void;
  onChangeCompositeImage: (next: UploadedSourceImage | null) => void;
  onChangeBgSettings: (next: BackgroundReplaceSettings) => void;
  onChangeOverlaySettings: (next: ImageOverlaySettings) => void;
  onChangeFaceMaskSettings: (next: FaceMaskSettings) => void;
  onChangeStyleSettings: (next: StyleFusionSettings) => void;
  onSelectClip: (clipId: string) => void;
  onGoToEngineSelect: () => void;
  onAutoConnectCompositeEngine: (mode: CompositeMode) => void;
  onRequestComposite: (req: VideoCompositeRequest) => void;
  onCancelComposite: () => void;
  onNotify: (msg: string) => void;
}

const MODE_TABS: Array<{
  id: CompositeMode;
  label: string;
  desc: string;
  imageLabel: string;
  imageHint: string;
}> = [
  {
    id: "background-replace",
    label: "AI 배경 교체",
    desc: "AI 인물 매팅 신경망으로 움직이는 피사체를 분리하고 업로드한 배경 이미지로 자연스럽게 교체합니다.",
    imageLabel: "2. 새 배경 이미지 업로드",
    imageHint: "원본 영상의 인물 뒤에 합성할 배경 사진(JPG·PNG·WebP)",
  },
  {
    id: "image-overlay",
    label: "이미지 오버레이",
    desc: "소품·로고·그래픽 이미지를 원본 영상 위 또는 움직이는 인물 뒤(AI 매팅 레이어)에 자연스럽게 합성합니다.",
    imageLabel: "2. 덧씌울 이미지 업로드",
    imageHint: "투명 배경 PNG 또는 합성할 그래픽·소품 이미지",
  },
  {
    id: "face-track-mask",
    label: "얼굴 추적 마스크",
    desc: "468포인트 AI 얼굴 랜드마크 추적으로 영상 속 얼굴의 위치·각도·기울기를 따라 캐릭터 마스크와 스티커를 자연스럽게 합성합니다.",
    imageLabel: "2. 일러스트 마스크 · 스티커 선택",
    imageHint: "기본 제공 일러스트 마스크·액세서리·모자이크 프리셋",
  },
  {
    id: "ai-style-fusion",
    label: "AI 스타일 · 장면 재합성",
    desc: "참조 이미지의 분위기·조명·화풍을 원본 영상의 움직임에 맞춰 무료 GPU Video-to-Video 모델로 재합성합니다.",
    imageLabel: "2. 스타일 · 장면 참조 이미지",
    imageHint: "조명·색감·질감을 참고할 이미지 (선택 가능)",
  },
];

const BLEND_MODES: Array<{ id: OverlayBlendMode; label: string }> = [
  { id: "source-over", label: "일반" },
  { id: "screen", label: "스크린 (밝게)" },
  { id: "multiply", label: "곱하기 (어둡게)" },
  { id: "overlay", label: "오버레이" },
  { id: "soft-light", label: "소프트라이트" },
];

const STYLE_PROMPT_CUES = [
  "참조 이미지의 야경 네온 조명과 색감을 원본 영상 전체에 자연스럽게 융합한다",
  "원본 인물의 움직임은 유지하고 배경과 빛을 참조 이미지의 시네마틱 필름 분위기로 전환한다",
  "참조 이미지의 따뜻한 석양빛과 부드러운 화풍 질감을 영상에 입힌다",
];

function formatClipTime(ts: number): string {
  return new Date(ts).toLocaleTimeString("ko-KR", {
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
  });
}

export function VideoCompositeWorkspace({
  activePlugin,
  mode,
  sourceVideo,
  compositeImage,
  bgSettings,
  overlaySettings,
  faceMaskSettings,
  styleSettings,
  isCompositing,
  progress,
  errorMsg,
  clips,
  activeClipId,
  onChangeMode,
  onChangeSourceVideo,
  onChangeCompositeImage,
  onChangeBgSettings,
  onChangeOverlaySettings,
  onChangeFaceMaskSettings,
  onChangeStyleSettings,
  onSelectClip,
  onGoToEngineSelect,
  onAutoConnectCompositeEngine,
  onRequestComposite,
  onCancelComposite,
  onNotify,
}: VideoCompositeWorkspaceProps) {
  const videoInputRef = useRef<HTMLInputElement | null>(null);
  const imageInputRef = useRef<HTMLInputElement | null>(null);
  const previewCanvasRef = useRef<HTMLCanvasElement | null>(null);

  const [isDraggingVideo, setIsDraggingVideo] = useState(false);
  const [isDraggingImage, setIsDraggingImage] = useState(false);
  const [isLoadingVideo, setIsLoadingVideo] = useState(false);
  const [isPreviewRendering, setIsPreviewRendering] = useState(false);
  const [previewError, setPreviewError] = useState<string | null>(null);
  const [detectedFaceCount, setDetectedFaceCount] = useState<number | null>(
    null
  );
  const [elapsedSec, setElapsedSec] = useState(0);

  useEffect(() => {
    if (!isCompositing) {
      setElapsedSec(0);
      return;
    }
    const started = performance.now();
    const timer = window.setInterval(() => {
      setElapsedSec((performance.now() - started) / 1000);
    }, 200);
    return () => window.clearInterval(timer);
  }, [isCompositing]);

  const activeTab =
    MODE_TABS.find((t) => t.id === mode) ?? MODE_TABS[0];
  const conn = getPluginConnectionInfo(activePlugin);
  const health = getHealthStatus(activePlugin);
  const isEngineCompatible = isPluginReadyForComposite(activePlugin, mode);
  const remainingTokens = Math.max(
    0,
    activePlugin.quotaLimit - activePlugin.usedTokens
  );

  const multiplier =
    mode === "ai-style-fusion"
      ? styleSettings.durationSec === 6
        ? 1.5
        : 1.0
      : 1.0;
  const estimatedCost = calculateRunCost(activePlugin, multiplier, null);

  const activeClip = activeClipId
    ? clips.find((c) => c.id === activeClipId) ?? null
    : null;

  const canShowLivePreview =
    !isCompositing &&
    !activeClip &&
    Boolean(sourceVideo) &&
    (mode === "face-track-mask" ||
      ((mode === "background-replace" || mode === "image-overlay") &&
        Boolean(compositeImage)));

  // Live snapshot composite preview on keyframe when inputs/settings change
  useEffect(() => {
    if (!canShowLivePreview || !sourceVideo) {
      return;
    }
    const canvas = previewCanvasRef.current;
    if (!canvas) return;

    let cancelled = false;
    const timer = window.setTimeout(async () => {
      setIsPreviewRendering(true);
      setPreviewError(null);
      try {
        if (mode === "face-track-mask") {
          const { detectedFaces } = await renderFaceMaskPreviewSnapshot({
            canvas,
            keyframeDataUrl: sourceVideo.keyframeDataUrl,
            settings: faceMaskSettings,
          });
          if (!cancelled) setDetectedFaceCount(detectedFaces);
        } else if (
          compositeImage &&
          (mode === "background-replace" || mode === "image-overlay")
        ) {
          setDetectedFaceCount(null);
          await renderCompositePreviewSnapshot({
            canvas,
            keyframeDataUrl: sourceVideo.keyframeDataUrl,
            compositeImageUrl: compositeImage.previewUrl,
            mode,
            bgSettings,
            overlaySettings,
          });
        }
      } catch (err) {
        if (!cancelled) {
          setPreviewError(
            err instanceof Error
              ? err.message
              : "실시간 합성 미리보기를 생성하지 못했습니다."
          );
        }
      } finally {
        if (!cancelled) setIsPreviewRendering(false);
      }
    }, 120);

    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
  }, [
    canShowLivePreview,
    mode,
    sourceVideo,
    compositeImage,
    bgSettings,
    overlaySettings,
    faceMaskSettings,
  ]);

  async function handleIncomingVideo(files: FileList | File[] | null) {
    if (!files || files.length === 0) return;
    setIsLoadingVideo(true);
    try {
      const processed = await processUploadedVideoFile(files[0]);
      if (sourceVideo) {
        URL.revokeObjectURL(sourceVideo.previewUrl);
      }
      onChangeSourceVideo(processed);
      // Update overlay endSec default to match new source video duration
      onChangeOverlaySettings({
        ...overlaySettings,
        startSec: 0,
        endSec: Math.max(1, Math.ceil(processed.durationSec)),
      });
      onNotify(
        `원본 영상(${processed.fileName}, ${formatDurationKo(processed.durationSec)})을 불러왔습니다.`
      );
    } catch (err) {
      onNotify(
        err instanceof Error
          ? err.message
          : "원본 영상을 불러오는 중 오류가 발생했습니다."
      );
    } finally {
      setIsLoadingVideo(false);
    }
  }

  async function handleIncomingImage(files: FileList | File[] | null) {
    if (!files || files.length === 0) return;
    const { added, skippedInvalid } = await processUploadedImageFiles(
      [files[0]],
      0
    );
    if (added.length > 0) {
      if (compositeImage) {
        URL.revokeObjectURL(compositeImage.previewUrl);
      }
      onChangeCompositeImage(added[0]);
    } else if (skippedInvalid > 0) {
      onNotify("이미지 파일(JPG, PNG, WebP)만 업로드할 수 있습니다.");
    }
  }

  function triggerComposite() {
    if (!sourceVideo) {
      onNotify("먼저 합성의 기준이 될 원본 영상을 업로드해 주세요.");
      return;
    }
    if (
      (mode === "background-replace" || mode === "image-overlay") &&
      !compositeImage
    ) {
      onNotify(
        mode === "background-replace"
          ? "교체할 배경 이미지를 업로드해 주세요."
          : "영상에 덧씌울 오버레이 이미지를 업로드해 주세요."
      );
      return;
    }
    if (mode === "ai-style-fusion" && !styleSettings.prompt.trim()) {
      onNotify("AI 스타일·장면 재합성 프롬프트를 입력해 주세요.");
      return;
    }

    onRequestComposite({
      mode,
      sourceVideo,
      compositeImage,
      bgSettings,
      overlaySettings,
      faceMaskSettings,
      styleSettings,
      multiplier,
    });
  }

  const maxVidSec = Math.max(1, Math.ceil(sourceVideo?.durationSec || 30));

  return (
    <div className="space-y-6">
      {/* Page Heading */}
      <header className="border-b border-white/[0.08] pb-5">
        <h1 className="font-display text-2xl font-semibold tracking-tight text-zinc-100">
          AI 영상 합성
        </h1>
        <p className="mt-1 text-sm text-zinc-400">
          원본 영상과 합성할 이미지를 업로드해 AI 배경 교체, 인물 앞·뒤 이미지 오버레이, AI 스타일 재합성을 수행하고 원본과 나란히 비교·다운로드합니다.
        </p>
      </header>

      {/* Active Engine Bar */}
      <section
        aria-label="선택된 AI 영상 합성 엔진"
        className="flex flex-wrap items-center justify-between gap-4 rounded-xl border border-white/[0.08] bg-[#121216] px-5 py-4"
      >
        <div className="min-w-0">
          <div className="text-xs text-zinc-400">
            현재 자동 적용된 합성 엔진
          </div>
          <div className="mt-1 flex flex-wrap items-center gap-2 text-sm">
            <span className="font-semibold text-zinc-100">
              {activePlugin.name}
            </span>
            <span className="text-zinc-600">·</span>
            <span
              className={`text-xs font-medium ${
                conn.kind === "free-local-ai" ||
                conn.kind === "free-hf" ||
                conn.kind === "external-api"
                  ? "text-emerald-400"
                  : conn.kind === "gemini-real"
                  ? "text-sky-400"
                  : "text-rose-400"
              }`}
            >
              {conn.labelKo}
            </span>
            <span className="text-zinc-600">·</span>
            <span className="text-xs font-mono-tabular text-zinc-300">
              잔여 {remainingTokens.toLocaleString()} /{" "}
              {activePlugin.quotaLimit.toLocaleString()} 토큰
            </span>
            <span className="text-zinc-600">·</span>
            <span
              className={`text-xs font-medium ${
                health.status === "exhausted"
                  ? "text-rose-400"
                  : health.status === "warning"
                  ? "text-amber-400"
                  : health.status === "disabled"
                  ? "text-zinc-500"
                  : "text-emerald-400"
              }`}
            >
              {health.labelKo}
            </span>
          </div>
        </div>

        <button
          type="button"
          onClick={onGoToEngineSelect}
          className="inline-flex items-center gap-1.5 rounded-lg border border-white/[0.12] bg-[#18181D] px-3.5 py-2 text-xs font-medium text-zinc-200 hover:bg-[#22222A] hover:text-zinc-100 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
        >
          <SlidersHorizontal className="h-3.5 w-3.5" />
          엔진 변경
        </button>
      </section>

      {/* Engine Compatibility Auto-Switch Notice */}
      {!isEngineCompatible && (
        <section
          role="alert"
          className="flex flex-wrap items-center justify-between gap-4 rounded-xl border border-amber-500/35 bg-amber-500/[0.06] px-5 py-3.5"
        >
          <div className="flex min-w-0 items-start gap-3">
            <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-400" />
            <p className="text-xs leading-relaxed text-zinc-200">
              현재 선택된 <strong>{activePlugin.name}</strong>은(는){" "}
              <strong>{activeTab.label}</strong> 모드에 직접 연결되어 있지 않습니다.
              합성 시작 버튼을 누르거나 오른쪽 버튼을 클릭하면 최적의 무료 AI 합성 엔진으로 자동 연결됩니다.
            </p>
          </div>
          <button
            type="button"
            onClick={() => onAutoConnectCompositeEngine(mode)}
            className="inline-flex items-center gap-1.5 rounded-lg bg-amber-500 px-3.5 py-1.5 text-xs font-semibold text-zinc-950 hover:bg-amber-400 whitespace-nowrap shrink-0 cursor-pointer"
          >
            무료 AI 합성 엔진 자동 연결
            <ArrowRight className="h-3.5 w-3.5" />
          </button>
        </section>
      )}

      {/* Composite Mode Segmented Selector */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div
          role="tablist"
          aria-label="AI 영상 합성 모드 선택"
          className="flex flex-wrap items-center gap-1 rounded-xl border border-white/[0.08] bg-[#121216] p-1"
        >
          {MODE_TABS.map((tab) => {
            const active = tab.id === mode;
            return (
              <button
                key={tab.id}
                role="tab"
                type="button"
                aria-selected={active}
                disabled={isCompositing}
                onClick={() => onChangeMode(tab.id)}
                className={`rounded-lg px-4 py-2 text-xs font-medium whitespace-nowrap transition-colors cursor-pointer disabled:opacity-50 ${
                  active
                    ? "bg-amber-500 text-zinc-950 font-semibold"
                    : "text-zinc-300 hover:bg-white/[0.04] hover:text-zinc-100"
                }`}
              >
                {tab.label}
              </button>
            );
          })}
        </div>

        <p className="text-xs text-zinc-400">{activeTab.desc}</p>
      </div>

      {/* Main 2-Column Studio Grid */}
      <div className="grid grid-cols-1 gap-6 xl:grid-cols-[minmax(0,1fr)_minmax(0,1.15fr)]">
        {/* Left Column: Dual Uploaders + Mode Controls + CTA */}
        <section className="space-y-5 rounded-xl border border-white/[0.08] bg-[#121216] p-5">
          {/* Dual Upload Row (Single Video Uploader when in Face Track Mask mode) */}
          <div
            className={
              mode === "face-track-mask"
                ? "grid grid-cols-1 gap-4"
                : "grid grid-cols-1 gap-4 sm:grid-cols-2"
            }
          >
            {/* 1. Source Video Uploader */}
            <div>
              <div className="flex items-center justify-between gap-2">
                <h2 className="font-display text-xs font-semibold text-zinc-100">
                  1. 원본 영상 업로드
                </h2>
                {sourceVideo && (
                  <button
                    type="button"
                    disabled={isCompositing}
                    onClick={() => {
                      URL.revokeObjectURL(sourceVideo.previewUrl);
                      onChangeSourceVideo(null);
                    }}
                    className="inline-flex items-center gap-1 text-[11px] text-zinc-400 hover:text-rose-400 cursor-pointer"
                  >
                    <X className="h-3 w-3" />
                    제거
                  </button>
                )}
              </div>

              <input
                ref={videoInputRef}
                type="file"
                accept="video/*"
                className="hidden"
                onChange={(e) => {
                  void handleIncomingVideo(e.target.files);
                  e.target.value = "";
                }}
              />

              {sourceVideo ? (
                <div className="mt-2 overflow-hidden rounded-lg border border-white/[0.1] bg-[#09090B]">
                  <div className="relative aspect-video w-full bg-black">
                    <img
                      src={sourceVideo.keyframeDataUrl}
                      alt={`원본 영상 미리보기 - ${sourceVideo.fileName}`}
                      referrerPolicy="no-referrer"
                      className="h-full w-full object-cover"
                    />
                    <button
                      type="button"
                      disabled={isCompositing}
                      onClick={() => videoInputRef.current?.click()}
                      className="absolute right-2 bottom-2 rounded-md bg-black/75 px-2 py-1 text-[11px] text-zinc-200 hover:bg-amber-500 hover:text-zinc-950 transition-colors cursor-pointer"
                    >
                      영상 교체
                    </button>
                  </div>
                  <div className="flex items-center justify-between gap-2 px-2.5 py-2 text-[11px]">
                    <span className="truncate text-zinc-200">
                      {sourceVideo.fileName}
                    </span>
                    <span className="shrink-0 font-mono-tabular text-zinc-400">
                      {formatDurationKo(sourceVideo.durationSec)} ·{" "}
                      {formatFileSize(sourceVideo.sizeBytes)}
                    </span>
                  </div>
                </div>
              ) : (
                <div
                  role="button"
                  tabIndex={0}
                  onClick={() => !isCompositing && videoInputRef.current?.click()}
                  onKeyDown={(e) => {
                    if (
                      (e.key === "Enter" || e.key === " ") &&
                      !isCompositing
                    ) {
                      e.preventDefault();
                      videoInputRef.current?.click();
                    }
                  }}
                  onDragOver={(e) => {
                    e.preventDefault();
                    if (!isCompositing) setIsDraggingVideo(true);
                  }}
                  onDragLeave={() => setIsDraggingVideo(false)}
                  onDrop={(e) => {
                    e.preventDefault();
                    setIsDraggingVideo(false);
                    if (!isCompositing) {
                      void handleIncomingVideo(e.dataTransfer.files);
                    }
                  }}
                  className={`mt-2 flex aspect-video flex-col items-center justify-center rounded-lg border border-dashed px-3 text-center transition-colors cursor-pointer ${
                    isDraggingVideo
                      ? "border-amber-500 bg-amber-500/10"
                      : "border-white/[0.14] bg-[#09090B] hover:border-amber-500/60 hover:bg-[#14141A]"
                  }`}
                >
                  {isLoadingVideo ? (
                    <Loader2 className="h-5 w-5 animate-spin text-amber-400" />
                  ) : (
                    <Upload className="h-5 w-5 text-amber-400" />
                  )}
                  <div className="mt-2 text-xs font-medium text-zinc-200">
                    원본 영상 선택 또는 드래그
                  </div>
                  <div className="mt-1 text-[11px] text-zinc-500">
                    MP4 · WebM · MOV (최대 60MB)
                  </div>
                </div>
              )}
            </div>

            {/* 2. Composite Image Uploader (Hidden in Face Track Mask mode where preset gallery is used) */}
            {mode !== "face-track-mask" && (
              <div>
                <div className="flex items-center justify-between gap-2">
                  <h2 className="font-display text-xs font-semibold text-zinc-100">
                    {activeTab.imageLabel}
                  </h2>
                  {compositeImage && (
                    <button
                      type="button"
                      disabled={isCompositing}
                      onClick={() => {
                        URL.revokeObjectURL(compositeImage.previewUrl);
                        onChangeCompositeImage(null);
                      }}
                      className="inline-flex items-center gap-1 text-[11px] text-zinc-400 hover:text-rose-400 cursor-pointer"
                    >
                      <X className="h-3 w-3" />
                      제거
                    </button>
                  )}
                </div>

                <input
                  ref={imageInputRef}
                  type="file"
                  accept="image/*"
                  className="hidden"
                  onChange={(e) => {
                    void handleIncomingImage(e.target.files);
                    e.target.value = "";
                  }}
                />

                {compositeImage ? (
                  <div className="mt-2 overflow-hidden rounded-lg border border-white/[0.1] bg-[#09090B]">
                    <div className="relative aspect-video w-full bg-zinc-950">
                      <img
                        src={compositeImage.previewUrl}
                        alt={`합성 이미지 미리보기 - ${compositeImage.fileName}`}
                        referrerPolicy="no-referrer"
                        className="h-full w-full object-contain"
                      />
                      <button
                        type="button"
                        disabled={isCompositing}
                        onClick={() => imageInputRef.current?.click()}
                        className="absolute right-2 bottom-2 rounded-md bg-black/75 px-2 py-1 text-[11px] text-zinc-200 hover:bg-amber-500 hover:text-zinc-950 transition-colors cursor-pointer"
                      >
                        이미지 교체
                      </button>
                    </div>
                    <div className="flex items-center justify-between gap-2 px-2.5 py-2 text-[11px]">
                      <span className="truncate text-zinc-200">
                        {compositeImage.fileName}
                      </span>
                      <span className="shrink-0 font-mono-tabular text-zinc-400">
                        {compositeImage.width}×{compositeImage.height} ·{" "}
                        {formatFileSize(compositeImage.sizeBytes)}
                      </span>
                    </div>
                  </div>
                ) : (
                  <div
                    role="button"
                    tabIndex={0}
                    onClick={() => !isCompositing && imageInputRef.current?.click()}
                    onKeyDown={(e) => {
                      if (
                        (e.key === "Enter" || e.key === " ") &&
                        !isCompositing
                      ) {
                        e.preventDefault();
                        imageInputRef.current?.click();
                      }
                    }}
                    onDragOver={(e) => {
                      e.preventDefault();
                      if (!isCompositing) setIsDraggingImage(true);
                    }}
                    onDragLeave={() => setIsDraggingImage(false)}
                    onDrop={(e) => {
                      e.preventDefault();
                      setIsDraggingImage(false);
                      if (!isCompositing) {
                        void handleIncomingImage(e.dataTransfer.files);
                      }
                    }}
                    className={`mt-2 flex aspect-video flex-col items-center justify-center rounded-lg border border-dashed px-3 text-center transition-colors cursor-pointer ${
                      isDraggingImage
                        ? "border-amber-500 bg-amber-500/10"
                        : "border-white/[0.14] bg-[#09090B] hover:border-amber-500/60 hover:bg-[#14141A]"
                    }`}
                  >
                    <ImagePlus className="h-5 w-5 text-amber-400" />
                    <div className="mt-2 text-xs font-medium text-zinc-200">
                      합성 이미지 선택 또는 드래그
                    </div>
                    <div className="mt-1 text-[11px] text-zinc-500">
                      {activeTab.imageHint}
                    </div>
                  </div>
                )}
              </div>
            )}
          </div>

          {/* 2. Illustrated Face Mask Preset Gallery (Face Track Mask mode only) */}
          {mode === "face-track-mask" && (
            <div className="border-t border-white/[0.08] pt-5">
              <div className="flex items-center justify-between gap-2">
                <h2 className="font-display text-sm font-semibold text-zinc-100">
                  2. 일러스트 마스크 · 스티커 선택
                </h2>
                <span className="text-[11px] text-zinc-400">
                  선택 즉시 얼굴 위치·각도 자동 추적 적용
                </span>
              </div>
              <div className="mt-3 grid grid-cols-2 gap-2.5 sm:grid-cols-4">
                {FACE_MASK_PRESETS.map((preset) => {
                  const selected = faceMaskSettings.presetId === preset.id;
                  return (
                    <button
                      key={preset.id}
                      type="button"
                      disabled={isCompositing}
                      onClick={() =>
                        onChangeFaceMaskSettings({
                          ...faceMaskSettings,
                          presetId: preset.id,
                          scalePct: preset.defaultScalePct,
                          offsetYPct: preset.defaultOffsetYPct,
                        })
                      }
                      className={`flex flex-col items-center rounded-lg border p-2.5 text-center transition-colors cursor-pointer disabled:opacity-50 ${
                        selected
                          ? "border-amber-500 bg-amber-500/10 text-zinc-100"
                          : "border-white/[0.08] bg-[#09090B] text-zinc-300 hover:border-white/[0.2] hover:bg-[#16161C]"
                      }`}
                    >
                      <div className="flex h-12 w-12 items-center justify-center">
                        <img
                          src={preset.svgDataUrl}
                          alt={preset.nameKo}
                          referrerPolicy="no-referrer"
                          className="max-h-12 max-w-12 object-contain"
                        />
                      </div>
                      <span className="mt-1.5 text-xs font-medium whitespace-nowrap">
                        {preset.nameKo}
                      </span>
                      <span className="text-[10px] text-zinc-500 whitespace-nowrap">
                        {preset.categoryKo}
                      </span>
                    </button>
                  );
                })}
              </div>
            </div>
          )}

          {/* 3. Mode-Specific Fine Controls */}
          <div className="border-t border-white/[0.08] pt-5">
            <h2 className="font-display text-sm font-semibold text-zinc-100">
              3. {activeTab.label} 세부 설정
            </h2>

            {mode === "background-replace" && (
              <div className="mt-4 space-y-4">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="text-xs text-zinc-400">배경 채우기 방식</span>
                  <div className="flex items-center gap-1 rounded-lg border border-white/[0.08] bg-[#09090B] p-1">
                    <button
                      type="button"
                      disabled={isCompositing}
                      onClick={() =>
                        onChangeBgSettings({ ...bgSettings, fitMode: "cover" })
                      }
                      className={`rounded-md px-3 py-1 text-xs font-medium cursor-pointer ${
                        bgSettings.fitMode === "cover"
                          ? "bg-[#22222A] text-zinc-100"
                          : "text-zinc-400 hover:text-zinc-200"
                      }`}
                    >
                      화면 꽉 채우기
                    </button>
                    <button
                      type="button"
                      disabled={isCompositing}
                      onClick={() =>
                        onChangeBgSettings({ ...bgSettings, fitMode: "contain" })
                      }
                      className={`rounded-md px-3 py-1 text-xs font-medium cursor-pointer ${
                        bgSettings.fitMode === "contain"
                          ? "bg-[#22222A] text-zinc-100"
                          : "text-zinc-400 hover:text-zinc-200"
                      }`}
                    >
                      배경 비율 유지
                    </button>
                  </div>
                </div>

                <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
                  <label className="block text-xs text-zinc-400">
                    <div className="flex justify-between">
                      <span>인물 경계 부드러움 (Feather)</span>
                      <span className="font-mono-tabular text-zinc-200">
                        {bgSettings.edgeFeatherPx}px
                      </span>
                    </div>
                    <input
                      type="range"
                      min={0}
                      max={12}
                      step={1}
                      disabled={isCompositing}
                      value={bgSettings.edgeFeatherPx}
                      onChange={(e) =>
                        onChangeBgSettings({
                          ...bgSettings,
                          edgeFeatherPx: Number(e.target.value),
                        })
                      }
                      className="mt-1.5 w-full accent-amber-500 cursor-pointer"
                    />
                  </label>

                  <label className="block text-xs text-zinc-400">
                    <div className="flex justify-between">
                      <span>배경 심도 블러</span>
                      <span className="font-mono-tabular text-zinc-200">
                        {bgSettings.backgroundBlurPx}px
                      </span>
                    </div>
                    <input
                      type="range"
                      min={0}
                      max={18}
                      step={1}
                      disabled={isCompositing}
                      value={bgSettings.backgroundBlurPx}
                      onChange={(e) =>
                        onChangeBgSettings({
                          ...bgSettings,
                          backgroundBlurPx: Number(e.target.value),
                        })
                      }
                      className="mt-1.5 w-full accent-amber-500 cursor-pointer"
                    />
                  </label>

                  <label className="block text-xs text-zinc-400">
                    <div className="flex justify-between">
                      <span>주변광 색감 매칭</span>
                      <span className="font-mono-tabular text-zinc-200">
                        {bgSettings.colorMatchPct}%
                      </span>
                    </div>
                    <input
                      type="range"
                      min={0}
                      max={100}
                      step={5}
                      disabled={isCompositing}
                      value={bgSettings.colorMatchPct}
                      onChange={(e) =>
                        onChangeBgSettings({
                          ...bgSettings,
                          colorMatchPct: Number(e.target.value),
                        })
                      }
                      className="mt-1.5 w-full accent-amber-500 cursor-pointer"
                    />
                  </label>

                  <label className="block text-xs text-zinc-400">
                    <div className="flex justify-between">
                      <span>AI 인물 분리 민감도</span>
                      <span className="font-mono-tabular text-zinc-200">
                        {Math.round(bgSettings.maskThreshold * 100)}%
                      </span>
                    </div>
                    <input
                      type="range"
                      min={0.25}
                      max={0.75}
                      step={0.05}
                      disabled={isCompositing}
                      value={bgSettings.maskThreshold}
                      onChange={(e) =>
                        onChangeBgSettings({
                          ...bgSettings,
                          maskThreshold: Number(e.target.value),
                        })
                      }
                      className="mt-1.5 w-full accent-amber-500 cursor-pointer"
                    />
                  </label>
                </div>
              </div>
            )}

            {mode === "image-overlay" && (
              <div className="mt-4 space-y-4">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="text-xs text-zinc-400">합성 레이어 위치</span>
                  <div className="flex items-center gap-1 rounded-lg border border-white/[0.08] bg-[#09090B] p-1">
                    <button
                      type="button"
                      disabled={isCompositing}
                      onClick={() =>
                        onChangeOverlaySettings({
                          ...overlaySettings,
                          layerOrder: "in-front",
                        })
                      }
                      className={`rounded-md px-3 py-1 text-xs font-medium whitespace-nowrap cursor-pointer ${
                        overlaySettings.layerOrder === "in-front"
                          ? "bg-[#22222A] text-zinc-100"
                          : "text-zinc-400 hover:text-zinc-200"
                      }`}
                    >
                      영상 앞 배치
                    </button>
                    <button
                      type="button"
                      disabled={isCompositing}
                      onClick={() =>
                        onChangeOverlaySettings({
                          ...overlaySettings,
                          layerOrder: "behind-subject",
                        })
                      }
                      className={`rounded-md px-3 py-1 text-xs font-medium whitespace-nowrap cursor-pointer ${
                        overlaySettings.layerOrder === "behind-subject"
                          ? "bg-[#22222A] text-zinc-100"
                          : "text-zinc-400 hover:text-zinc-200"
                      }`}
                    >
                      인물 뒤 배치 (AI 매팅)
                    </button>
                  </div>
                </div>

                <div className="grid grid-cols-2 gap-3.5">
                  <label className="block text-xs text-zinc-400">
                    <div className="flex justify-between">
                      <span>가로 위치 (X)</span>
                      <span className="font-mono-tabular text-zinc-200">
                        {overlaySettings.xPct}%
                      </span>
                    </div>
                    <input
                      type="range"
                      min={0}
                      max={100}
                      disabled={isCompositing}
                      value={overlaySettings.xPct}
                      onChange={(e) =>
                        onChangeOverlaySettings({
                          ...overlaySettings,
                          xPct: Number(e.target.value),
                        })
                      }
                      className="mt-1.5 w-full accent-amber-500 cursor-pointer"
                    />
                  </label>

                  <label className="block text-xs text-zinc-400">
                    <div className="flex justify-between">
                      <span>세로 위치 (Y)</span>
                      <span className="font-mono-tabular text-zinc-200">
                        {overlaySettings.yPct}%
                      </span>
                    </div>
                    <input
                      type="range"
                      min={0}
                      max={100}
                      disabled={isCompositing}
                      value={overlaySettings.yPct}
                      onChange={(e) =>
                        onChangeOverlaySettings({
                          ...overlaySettings,
                          yPct: Number(e.target.value),
                        })
                      }
                      className="mt-1.5 w-full accent-amber-500 cursor-pointer"
                    />
                  </label>

                  <label className="block text-xs text-zinc-400">
                    <div className="flex justify-between">
                      <span>이미지 크기</span>
                      <span className="font-mono-tabular text-zinc-200">
                        {overlaySettings.scalePct}%
                      </span>
                    </div>
                    <input
                      type="range"
                      min={10}
                      max={150}
                      disabled={isCompositing}
                      value={overlaySettings.scalePct}
                      onChange={(e) =>
                        onChangeOverlaySettings({
                          ...overlaySettings,
                          scalePct: Number(e.target.value),
                        })
                      }
                      className="mt-1.5 w-full accent-amber-500 cursor-pointer"
                    />
                  </label>

                  <label className="block text-xs text-zinc-400">
                    <div className="flex justify-between">
                      <span>투명도</span>
                      <span className="font-mono-tabular text-zinc-200">
                        {overlaySettings.opacityPct}%
                      </span>
                    </div>
                    <input
                      type="range"
                      min={10}
                      max={100}
                      disabled={isCompositing}
                      value={overlaySettings.opacityPct}
                      onChange={(e) =>
                        onChangeOverlaySettings({
                          ...overlaySettings,
                          opacityPct: Number(e.target.value),
                        })
                      }
                      className="mt-1.5 w-full accent-amber-500 cursor-pointer"
                    />
                  </label>

                  <label className="block text-xs text-zinc-400">
                    <div className="flex justify-between">
                      <span>회전 각도</span>
                      <span className="font-mono-tabular text-zinc-200">
                        {overlaySettings.rotationDeg}°
                      </span>
                    </div>
                    <input
                      type="range"
                      min={-180}
                      max={180}
                      disabled={isCompositing}
                      value={overlaySettings.rotationDeg}
                      onChange={(e) =>
                        onChangeOverlaySettings({
                          ...overlaySettings,
                          rotationDeg: Number(e.target.value),
                        })
                      }
                      className="mt-1.5 w-full accent-amber-500 cursor-pointer"
                    />
                  </label>

                  <label className="block text-xs text-zinc-400">
                    <span>블렌드 모드</span>
                    <select
                      disabled={isCompositing}
                      value={overlaySettings.blendMode}
                      onChange={(e) =>
                        onChangeOverlaySettings({
                          ...overlaySettings,
                          blendMode: e.target.value as OverlayBlendMode,
                        })
                      }
                      className="mt-1 w-full rounded-md border border-white/[0.1] bg-[#09090B] px-2.5 py-1.5 text-xs text-zinc-100 focus:border-amber-500 focus:outline-none"
                    >
                      {BLEND_MODES.map((bm) => (
                        <option key={bm.id} value={bm.id}>
                          {bm.label}
                        </option>
                      ))}
                    </select>
                  </label>
                </div>

                <div className="grid grid-cols-2 gap-3.5 border-t border-white/[0.06] pt-3">
                  <label className="block text-xs text-zinc-400">
                    등장 시작 (초)
                    <input
                      type="number"
                      min={0}
                      max={maxVidSec}
                      step={0.5}
                      disabled={isCompositing}
                      value={overlaySettings.startSec}
                      onChange={(e) =>
                        onChangeOverlaySettings({
                          ...overlaySettings,
                          startSec: Math.max(0, Number(e.target.value) || 0),
                        })
                      }
                      className="mt-1 w-full rounded-md border border-white/[0.1] bg-[#09090B] px-2.5 py-1.5 text-xs font-mono-tabular text-zinc-100 focus:border-amber-500 focus:outline-none"
                    />
                  </label>
                  <label className="block text-xs text-zinc-400">
                    등장 종료 (초)
                    <input
                      type="number"
                      min={0.5}
                      max={maxVidSec}
                      step={0.5}
                      disabled={isCompositing}
                      value={overlaySettings.endSec}
                      onChange={(e) =>
                        onChangeOverlaySettings({
                          ...overlaySettings,
                          endSec: Math.max(0.5, Number(e.target.value) || maxVidSec),
                        })
                      }
                      className="mt-1 w-full rounded-md border border-white/[0.1] bg-[#09090B] px-2.5 py-1.5 text-xs font-mono-tabular text-zinc-100 focus:border-amber-500 focus:outline-none"
                    />
                  </label>
                </div>
              </div>
            )}

            {mode === "face-track-mask" && (
              <div className="mt-4 space-y-4">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="text-xs text-zinc-400">최대 추적 얼굴 수</span>
                  <div className="flex items-center gap-1 rounded-lg border border-white/[0.08] bg-[#09090B] p-1">
                    <button
                      type="button"
                      disabled={isCompositing}
                      onClick={() =>
                        onChangeFaceMaskSettings({
                          ...faceMaskSettings,
                          maxFaces: 1,
                        })
                      }
                      className={`rounded-md px-3 py-1 text-xs font-medium whitespace-nowrap cursor-pointer ${
                        faceMaskSettings.maxFaces === 1
                          ? "bg-[#22222A] text-zinc-100"
                          : "text-zinc-400 hover:text-zinc-200"
                      }`}
                    >
                      주 인물 1명
                    </button>
                    <button
                      type="button"
                      disabled={isCompositing}
                      onClick={() =>
                        onChangeFaceMaskSettings({
                          ...faceMaskSettings,
                          maxFaces: 3,
                        })
                      }
                      className={`rounded-md px-3 py-1 text-xs font-medium whitespace-nowrap cursor-pointer ${
                        faceMaskSettings.maxFaces === 3
                          ? "bg-[#22222A] text-zinc-100"
                          : "text-zinc-400 hover:text-zinc-200"
                      }`}
                    >
                      최대 3명 동시 추적
                    </button>
                  </div>
                </div>

                <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
                  <label className="block text-xs text-zinc-400">
                    <div className="flex justify-between">
                      <span>마스크 · 스티커 크기</span>
                      <span className="font-mono-tabular text-zinc-200">
                        {faceMaskSettings.scalePct}%
                      </span>
                    </div>
                    <input
                      type="range"
                      min={60}
                      max={180}
                      step={2}
                      disabled={isCompositing}
                      value={faceMaskSettings.scalePct}
                      onChange={(e) =>
                        onChangeFaceMaskSettings({
                          ...faceMaskSettings,
                          scalePct: Number(e.target.value),
                        })
                      }
                      className="mt-1.5 w-full accent-amber-500 cursor-pointer"
                    />
                  </label>

                  <label className="block text-xs text-zinc-400">
                    <div className="flex justify-between">
                      <span>세로 위치 보정</span>
                      <span className="font-mono-tabular text-zinc-200">
                        {faceMaskSettings.offsetYPct > 0 ? "+" : ""}
                        {faceMaskSettings.offsetYPct}%
                      </span>
                    </div>
                    <input
                      type="range"
                      min={-50}
                      max={40}
                      step={2}
                      disabled={isCompositing}
                      value={faceMaskSettings.offsetYPct}
                      onChange={(e) =>
                        onChangeFaceMaskSettings({
                          ...faceMaskSettings,
                          offsetYPct: Number(e.target.value),
                        })
                      }
                      className="mt-1.5 w-full accent-amber-500 cursor-pointer"
                    />
                  </label>

                  <label className="block text-xs text-zinc-400">
                    <div className="flex justify-between">
                      <span>투명도</span>
                      <span className="font-mono-tabular text-zinc-200">
                        {faceMaskSettings.opacityPct}%
                      </span>
                    </div>
                    <input
                      type="range"
                      min={30}
                      max={100}
                      step={5}
                      disabled={isCompositing}
                      value={faceMaskSettings.opacityPct}
                      onChange={(e) =>
                        onChangeFaceMaskSettings({
                          ...faceMaskSettings,
                          opacityPct: Number(e.target.value),
                        })
                      }
                      className="mt-1.5 w-full accent-amber-500 cursor-pointer"
                    />
                  </label>

                  <label className="block text-xs text-zinc-400">
                    <div className="flex justify-between">
                      <span>움직임 추적 부드러움</span>
                      <span className="font-mono-tabular text-zinc-200">
                        {faceMaskSettings.smoothingPct}%
                      </span>
                    </div>
                    <input
                      type="range"
                      min={0}
                      max={85}
                      step={5}
                      disabled={isCompositing}
                      value={faceMaskSettings.smoothingPct}
                      onChange={(e) =>
                        onChangeFaceMaskSettings({
                          ...faceMaskSettings,
                          smoothingPct: Number(e.target.value),
                        })
                      }
                      className="mt-1.5 w-full accent-amber-500 cursor-pointer"
                    />
                  </label>
                </div>
              </div>
            )}

            {mode === "ai-style-fusion" && (
              <div className="mt-4 space-y-4">
                <div>
                  <div className="flex items-center justify-between gap-2">
                    <label
                      htmlFor="composite-style-prompt"
                      className="text-xs font-medium text-zinc-300"
                    >
                      합성 스타일 · 장면 연출 프롬프트
                    </label>
                    <span className="text-[11px] text-zinc-400">
                      한국어 입력 시 영어 V2V 프롬프트로 자동 최적화
                    </span>
                  </div>
                  <textarea
                    id="composite-style-prompt"
                    rows={3}
                    disabled={isCompositing}
                    value={styleSettings.prompt}
                    onChange={(e) =>
                      onChangeStyleSettings({
                        ...styleSettings,
                        prompt: e.target.value,
                      })
                    }
                    placeholder="예: 원본 영상 속 인물의 동작은 그대로 유지하면서, 업로드한 참조 이미지의 야경 조명과 시네마틱 색감으로 배경과 전체 장면을 자연스럽게 재합성한다."
                    className="mt-1.5 w-full resize-y rounded-lg border border-white/[0.1] bg-[#09090B] px-3 py-2 text-xs leading-relaxed text-zinc-100 placeholder:text-zinc-600 focus:border-amber-500 focus:outline-none"
                  />

                  <div className="mt-2 flex flex-wrap gap-1.5">
                    {STYLE_PROMPT_CUES.map((cue) => (
                      <button
                        key={cue}
                        type="button"
                        disabled={isCompositing}
                        onClick={() =>
                          onChangeStyleSettings({
                            ...styleSettings,
                            prompt: cue,
                          })
                        }
                        className="rounded-md border border-white/[0.08] bg-[#18181D] px-2.5 py-1 text-[11px] text-zinc-300 hover:border-amber-500/50 hover:text-zinc-100 transition-colors cursor-pointer text-left"
                      >
                        + {cue}
                      </button>
                    ))}
                  </div>
                </div>

                <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
                  <div>
                    <div className="mb-1.5 text-xs text-zinc-400">출력 길이</div>
                    <div className="grid grid-cols-3 gap-1 rounded-lg border border-white/[0.08] bg-[#09090B] p-1">
                      {([2, 4, 6] as const).map((sec) => (
                        <button
                          key={sec}
                          type="button"
                          disabled={isCompositing}
                          onClick={() =>
                            onChangeStyleSettings({
                              ...styleSettings,
                              durationSec: sec,
                            })
                          }
                          className={`rounded-md py-1.5 text-xs font-mono-tabular font-medium cursor-pointer ${
                            styleSettings.durationSec === sec
                              ? "bg-[#22222A] text-zinc-100"
                              : "text-zinc-400 hover:text-zinc-200"
                          }`}
                        >
                          {sec}초
                        </button>
                      ))}
                    </div>
                  </div>

                  <label className="block text-xs text-zinc-400">
                    <div className="flex justify-between">
                      <span>참조 스타일 반영 강도</span>
                      <span className="font-mono-tabular text-zinc-200">
                        {Math.round(styleSettings.fusionStrength * 100)}%
                      </span>
                    </div>
                    <input
                      type="range"
                      min={0.2}
                      max={0.9}
                      step={0.05}
                      disabled={isCompositing}
                      value={styleSettings.fusionStrength}
                      onChange={(e) =>
                        onChangeStyleSettings({
                          ...styleSettings,
                          fusionStrength: Number(e.target.value),
                        })
                      }
                      className="mt-2.5 w-full accent-amber-500 cursor-pointer"
                    />
                  </label>
                </div>
              </div>
            )}
          </div>

          {/* 4. Primary Composite CTA */}
          <div className="border-t border-white/[0.08] pt-5">
            {isCompositing ? (
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  disabled
                  className="inline-flex flex-1 items-center justify-center gap-2 rounded-lg bg-amber-500/75 px-5 py-3 text-sm font-semibold text-zinc-950 cursor-wait"
                >
                  <Loader2 className="h-4 w-4 animate-spin" />
                  AI 영상 합성 중 ({progress?.percent ?? 0}% ·{" "}
                  {elapsedSec.toFixed(0)}초)
                </button>
                <button
                  type="button"
                  onClick={onCancelComposite}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-white/[0.14] bg-[#18181D] px-4 py-3 text-xs font-medium text-zinc-200 hover:border-rose-500/40 hover:text-rose-300 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
                >
                  <Square className="h-3.5 w-3.5" />
                  취소
                </button>
              </div>
            ) : (
              <button
                type="button"
                onClick={triggerComposite}
                className="inline-flex w-full items-center justify-center gap-2 rounded-lg bg-amber-500 px-5 py-3 text-sm font-semibold text-zinc-950 hover:bg-amber-400 active:scale-[0.99] transition-all cursor-pointer"
              >
                <Layers className="h-4 w-4" />
                AI 영상 합성 시작
                <span className="font-mono-tabular text-xs font-semibold text-zinc-900/80">
                  (예상 {estimatedCost.toLocaleString()} 토큰)
                </span>
              </button>
            )}
          </div>
        </section>

        {/* Right Column: Live Composite Preview / Comparison Player + History */}
        <section className="flex flex-col gap-5">
          <div className="rounded-xl border border-white/[0.08] bg-[#121216] p-5">
            <div className="flex items-center justify-between gap-2">
              <h2 className="font-display text-sm font-semibold text-zinc-100">
                {activeClip && !isCompositing
                  ? "원본 vs AI 합성 결과 비교"
                  : "실시간 합성 미리보기 및 결과 모니터"}
              </h2>
              {activeClip &&
                !isCompositing &&
                sourceVideo &&
                (mode === "face-track-mask" ||
                  (compositeImage && mode !== "ai-style-fusion")) && (
                  <button
                    type="button"
                    onClick={() => onSelectClip("")}
                    className="text-xs text-zinc-400 hover:text-zinc-200 cursor-pointer whitespace-nowrap"
                  >
                    실시간 설정 미리보기 보기
                  </button>
                )}
            </div>

            <div className="mt-4">
              {isCompositing ? (
                <div className="flex aspect-video w-full flex-col items-center justify-center rounded-lg border border-white/[0.08] bg-[#09090B] px-6 text-center">
                  <Loader2 className="h-8 w-8 animate-spin text-amber-400" />
                  <div className="mt-4 text-sm font-semibold text-zinc-100">
                    {progress?.stageLabel || "AI 영상 합성을 진행 중입니다..."}
                  </div>
                  <div className="mt-1.5 flex items-center gap-2 text-xs font-mono-tabular text-zinc-400">
                    <span>{activePlugin.name}</span>
                    <span className="text-zinc-600">·</span>
                    <span>경과 {elapsedSec.toFixed(1)}초</span>
                  </div>
                  {typeof progress?.percent === "number" && (
                    <div className="mt-4 w-full max-w-sm">
                      <div className="h-1.5 w-full overflow-hidden rounded-full bg-zinc-800">
                        <div
                          className="h-full bg-amber-500 transition-all duration-200"
                          style={{ width: `${Math.min(100, Math.max(4, progress.percent))}%` }}
                        />
                      </div>
                      <div className="mt-1 text-right font-mono-tabular text-[11px] text-zinc-400">
                        {progress.percent}%
                      </div>
                    </div>
                  )}
                  {progress?.optimizedPrompt && (
                    <div className="mt-4 w-full max-w-md rounded-lg border border-white/[0.08] bg-[#121216] p-3 text-left">
                      <div className="text-[11px] font-medium text-zinc-400">
                        AI 모델로 전달된 영어 합성 프롬프트
                      </div>
                      <p className="mt-1 text-xs leading-relaxed text-zinc-300">
                        {progress.optimizedPrompt}
                      </p>
                    </div>
                  )}
                </div>
              ) : errorMsg ? (
                <div className="flex aspect-video w-full flex-col items-center justify-center rounded-lg border border-rose-500/30 bg-[#09090B] px-6 py-8 text-center">
                  <AlertTriangle className="h-8 w-8 text-rose-400" />
                  <div className="mt-3 text-sm font-semibold text-zinc-100">
                    AI 영상 합성을 완료할 수 없습니다
                  </div>
                  <p className="mt-2 max-w-md text-xs leading-relaxed text-rose-300">
                    {errorMsg}
                  </p>
                  <div className="mt-5 flex flex-wrap items-center justify-center gap-2">
                    {mode === "ai-style-fusion" && (
                      <button
                        type="button"
                        onClick={() => onChangeMode("background-replace")}
                        className="inline-flex items-center gap-1.5 rounded-lg bg-amber-500 px-3.5 py-2 text-xs font-semibold text-zinc-950 hover:bg-amber-400 cursor-pointer"
                      >
                        <Play className="h-3.5 w-3.5" />
                        즉시 실행 가능한 AI 배경 교체로 전환
                      </button>
                    )}
                    <button
                      type="button"
                      onClick={triggerComposite}
                      className="inline-flex items-center gap-1.5 rounded-lg border border-white/[0.14] bg-[#18181D] px-3.5 py-2 text-xs font-medium text-zinc-200 hover:bg-[#22222A] cursor-pointer"
                    >
                      <RotateCcw className="h-3.5 w-3.5" />
                      다시 시도
                    </button>
                    <button
                      type="button"
                      onClick={onGoToEngineSelect}
                      className="inline-flex items-center gap-1.5 rounded-lg border border-white/[0.12] bg-[#18181D] px-3.5 py-2 text-xs font-medium text-zinc-200 hover:bg-[#22222A] cursor-pointer"
                    >
                      엔진 변경
                    </button>
                  </div>
                </div>
              ) : activeClip ? (
                <VideoCompareMonitor clip={activeClip} />
              ) : canShowLivePreview ? (
                <div className="space-y-3">
                  <div className="relative overflow-hidden rounded-lg border border-white/[0.08] bg-[#09090B]">
                    <div className="relative flex aspect-video w-full items-center justify-center bg-black">
                      <canvas
                        ref={previewCanvasRef}
                        className="max-h-full max-w-full object-contain"
                      />
                      {isPreviewRendering && (
                        <div className="absolute inset-0 flex items-center justify-center bg-black/55">
                          <div className="inline-flex items-center gap-2 rounded-lg border border-white/[0.1] bg-[#121216] px-3 py-2 text-xs text-zinc-200">
                            <Loader2 className="h-3.5 w-3.5 animate-spin text-amber-400" />
                            {mode === "face-track-mask"
                              ? "AI 얼굴 위치·각도 추적 미리보기 중..."
                              : "AI 매팅 미리보기 적용 중..."}
                          </div>
                        </div>
                      )}
                    </div>
                  </div>
                  {previewError ? (
                    <p className="text-xs text-rose-400">{previewError}</p>
                  ) : mode === "face-track-mask" ? (
                    <p className="text-xs text-zinc-400">
                      {detectedFaceCount === null
                        ? "첫 프레임의 얼굴 랜드마크를 분석 중입니다..."
                        : detectedFaceCount > 0
                        ? `첫 프레임에서 얼굴 ${detectedFaceCount}개 감지됨 · '${getFaceMaskPreset(faceMaskSettings.presetId).nameKo}' 위치와 기울기가 자동 추적 적용되었습니다.`
                        : "첫 프레임에서는 얼굴이 감지되지 않았습니다. 전체 영상 합성 시 얼굴이 등장하는 구간부터 자동으로 위치·각도를 추적합니다."}
                    </p>
                  ) : (
                    <p className="text-xs text-zinc-400">
                      슬라이더를 조절하면 첫 프레임에 AI 인물 매팅·오버레이 합성 결과가 실시간 반영됩니다. 만족스러우면 왼쪽의 <strong>AI 영상 합성 시작</strong>을 눌러 전체 영상을 렌더링하세요.
                    </p>
                  )}
                </div>
              ) : (
                <div className="flex aspect-video w-full flex-col items-center justify-center rounded-lg border border-white/[0.08] bg-[#09090B] px-6 text-center">
                  <Film className="h-7 w-7 text-zinc-500" />
                  <div className="mt-3 text-sm font-medium text-zinc-300">
                    원본 영상과 합성 이미지를 업로드하세요
                  </div>
                  <p className="mt-1 max-w-md text-xs leading-relaxed text-zinc-500">
                    배경 교체와 이미지 오버레이는 업로드 즉시 실시간 미리보기를 제공하며, 합성 완료 후 원본과 결과를 나란히 비교 재생하고 다운로드할 수 있습니다.
                  </p>
                </div>
              )}
            </div>
          </div>

          {/* Session Composite Clips History */}
          {clips.length > 0 && (
            <div className="rounded-xl border border-white/[0.08] bg-[#121216] p-5">
              <div className="flex items-center justify-between">
                <h3 className="font-display text-sm font-semibold text-zinc-100">
                  이번 세션 합성 영상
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
                        <div className="flex flex-wrap items-center gap-2 text-xs">
                          <span
                            className={`font-semibold ${
                              selected ? "text-amber-400" : "text-zinc-200"
                            }`}
                          >
                            {clip.modeLabel}
                          </span>
                          <span className="text-zinc-600">·</span>
                          <span>{clip.pluginName}</span>
                          <span className="text-zinc-600">·</span>
                          <span className="font-mono-tabular">
                            {clip.durationSec}초
                          </span>
                        </div>
                        <p className="mt-0.5 truncate text-xs text-zinc-400">
                          {clip.sourceFileName} + {clip.imageFileName || "프롬프트"}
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
