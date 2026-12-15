import { useEffect, useRef, useState } from "react";
import {
  AlertTriangle,
  Film,
  ImagePlus,
  Loader2,
  Play,
  RotateCcw,
  SlidersHorizontal,
  Sparkles,
  Square,
  Upload,
  UserRound,
  X,
} from "lucide-react";
import { renderFaceSwapPreviewSnapshot } from "../lib/faceSwapRenderer";
import { applyPromptGradeToImageDataUrl } from "../lib/promptVideoGrader";
import {
  generateDeepFaceSwapPreview,
  interpretFaceSwapPrompt,
} from "../lib/videoApi";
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
import {
  DEFAULT_FACE_SWAP_SETTINGS,
  NEUTRAL_PROMPT_RECIPE,
  type CompositeMode,
  type CompositeProgress,
  type CompositeVideoClip,
  type FaceSwapSettings,
  type PromptVisualRecipe,
  type UploadedSourceVideo,
} from "../types/composite";
import type { AiPlugin } from "../types/plugin";
import type { UploadedSourceImage } from "../types/video";
import { VideoCompareMonitor } from "./VideoCompareMonitor";

export interface VideoCompositeRequest {
  mode: CompositeMode;
  sourceVideo: UploadedSourceVideo;
  compositeImage: UploadedSourceImage;
  faceSwapSettings: FaceSwapSettings;
  promptRecipe: PromptVisualRecipe;
  multiplier: number;
}

const STYLE_PROMPT_PRESETS = [
  "따뜻한 골든아워 시네마틱 조명과 자연스러운 피부톤",
  "차가운 네온 블루 사이버펑크 야경 분위기",
  "화사하고 부드러운 파스텔 뷰티 스튜디오 조명",
  "클래식 흑백 필름 느와르 스타일",
  "빈티지 아날로그 필름 감성",
];

const SCENE_EDIT_PROMPT_PRESETS = [
  "우아한 빨간 이브닝 드레스로 바꾸고 배경을 석양 해변으로 변경",
  "화이트 정장 스타일로 바꾸고 배경을 밝은 모던 카페로 변경",
  "블랙 가죽 재킷과 야경 네온 도시 루프탑 배경으로 변경",
  "화사한 봄날 벚꽃 공원 배경과 파스텔 원피스로 변경",
];

interface VideoCompositeWorkspaceProps {
  activePlugin: AiPlugin;
  sourceVideo: UploadedSourceVideo | null;
  compositeImage: UploadedSourceImage | null;
  faceSwapSettings: FaceSwapSettings;
  isCompositing: boolean;
  progress: CompositeProgress | null;
  errorMsg: string | null;
  clips: CompositeVideoClip[];
  activeClipId: string | null;
  onChangeSourceVideo: (next: UploadedSourceVideo | null) => void;
  onChangeCompositeImage: (next: UploadedSourceImage | null) => void;
  onChangeFaceSwapSettings: (next: FaceSwapSettings) => void;
  onSelectClip: (clipId: string) => void;
  onGoToEngineSelect: () => void;
  onAutoConnectCompositeEngine: () => void;
  onRequestComposite: (req: VideoCompositeRequest) => void;
  onCancelComposite: () => void;
  onNotify: (msg: string) => void;
}

function formatClipTime(ts: number): string {
  return new Date(ts).toLocaleTimeString("ko-KR", {
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
  });
}

export function VideoCompositeWorkspace({
  activePlugin,
  sourceVideo,
  compositeImage,
  faceSwapSettings,
  isCompositing,
  progress,
  errorMsg,
  clips,
  activeClipId,
  onChangeSourceVideo,
  onChangeCompositeImage,
  onChangeFaceSwapSettings,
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
  const [isPreviewLoading, setIsPreviewLoading] = useState(false);
  const [previewError, setPreviewError] = useState<string | null>(null);
  const [rawDeepPreviewUrl, setRawDeepPreviewUrl] = useState<string | null>(
    null
  );
  const [deepPreviewUrl, setDeepPreviewUrl] = useState<string | null>(null);
  const [deepPreviewRefreshKey, setDeepPreviewRefreshKey] = useState(0);
  const [promptRecipe, setPromptRecipe] = useState<PromptVisualRecipe>(
    NEUTRAL_PROMPT_RECIPE
  );
  const [isInterpretingPrompt, setIsInterpretingPrompt] = useState(false);
  const [detectedVideoFaces, setDetectedVideoFaces] = useState<number | null>(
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

  const activeClip = clips.find((c) => c.id === activeClipId) ?? null;

  // Interpret user prompt into a structured PromptVisualRecipe via Gemini (debounced)
  useEffect(() => {
    const trimmed = faceSwapSettings.prompt.trim();
    if (!trimmed) {
      setPromptRecipe(NEUTRAL_PROMPT_RECIPE);
      setIsInterpretingPrompt(false);
      return;
    }

    const controller = new AbortController();
    let cancelled = false;
    setIsInterpretingPrompt(true);

    const timer = window.setTimeout(async () => {
      try {
        const { recipe } = await interpretFaceSwapPrompt(
          trimmed,
          controller.signal
        );
        if (!cancelled) {
          setPromptRecipe(recipe);
        }
      } catch {
        // ignore abort/transient errors
      } finally {
        if (!cancelled) {
          setIsInterpretingPrompt(false);
        }
      }
    }, 450);

    return () => {
      cancelled = true;
      controller.abort();
      window.clearTimeout(timer);
    };
  }, [faceSwapSettings.prompt]);

  // 1) Fetch raw deep-learning InsightFace preview only when source video or face photo changes
  useEffect(() => {
    if (activeClip) return;
    if (
      !sourceVideo ||
      !compositeImage ||
      faceSwapSettings.engineMode !== "deep-gpu"
    ) {
      setRawDeepPreviewUrl(null);
      return;
    }

    const controller = new AbortController();
    let cancelled = false;
    setIsPreviewLoading(true);
    setPreviewError(null);
    setDetectedVideoFaces(null);

    const timer = window.setTimeout(async () => {
      try {
        const res = await generateDeepFaceSwapPreview({
          sourceFaceBase64: compositeImage.aiBase64Data,
          sourceFaceMimeType: compositeImage.aiMimeType,
          targetFrameBase64: sourceVideo.keyframeBase64,
          targetFrameMimeType: sourceVideo.keyframeMimeType,
          signal: controller.signal,
        });
        if (!cancelled) {
          setRawDeepPreviewUrl(res.previewDataUrl);
        }
      } catch (err) {
        if (
          cancelled ||
          (err instanceof DOMException && err.name === "AbortError")
        ) {
          return;
        }
        setRawDeepPreviewUrl(null);
        setDeepPreviewUrl(null);
        setPreviewError(
          err instanceof Error
            ? err.message
            : "딥러닝 얼굴 합성 미리보기를 생성하지 못했습니다."
        );
      } finally {
        if (!cancelled) {
          setIsPreviewLoading(false);
        }
      }
    }, 250);

    return () => {
      cancelled = true;
      controller.abort();
      window.clearTimeout(timer);
    };
  }, [
    sourceVideo,
    compositeImage,
    faceSwapSettings.engineMode,
    activeClip,
    deepPreviewRefreshKey,
  ]);

  // 2) Apply prompt grading instantaneously on top of the cached deep-learning preview
  useEffect(() => {
    if (!rawDeepPreviewUrl) {
      setDeepPreviewUrl(null);
      return;
    }
    let cancelled = false;
    void applyPromptGradeToImageDataUrl(rawDeepPreviewUrl, promptRecipe).then(
      (graded) => {
        if (!cancelled) setDeepPreviewUrl(graded);
      }
    );
    return () => {
      cancelled = true;
    };
  }, [rawDeepPreviewUrl, promptRecipe]);

  // 3) Fast local MediaPipe 2D preview (with live prompt grading)
  useEffect(() => {
    if (activeClip) return;
    if (faceSwapSettings.engineMode !== "fast-local") return;
    if (!sourceVideo || !compositeImage || !previewCanvasRef.current) {
      setDetectedVideoFaces(null);
      setPreviewError(null);
      return;
    }

    let cancelled = false;
    setIsPreviewLoading(true);
    setPreviewError(null);

    const timer = window.setTimeout(async () => {
      try {
        if (!previewCanvasRef.current) return;
        const result = await renderFaceSwapPreviewSnapshot({
          canvas: previewCanvasRef.current,
          keyframeDataUrl: sourceVideo.keyframeDataUrl,
          faceImageUrl: compositeImage.previewUrl,
          settings: faceSwapSettings,
          promptRecipe,
        });
        if (!cancelled) {
          setDetectedVideoFaces(result.detectedVideoFaces);
        }
      } catch (err) {
        if (!cancelled) {
          setDetectedVideoFaces(null);
          setPreviewError(
            err instanceof Error
              ? err.message
              : "미리보기 얼굴 합성을 생성하지 못했습니다."
          );
        }
      } finally {
        if (!cancelled) {
          setIsPreviewLoading(false);
        }
      }
    }, 180);

    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
  }, [sourceVideo, compositeImage, faceSwapSettings, promptRecipe, activeClip]);

  const conn = getPluginConnectionInfo(activePlugin);
  const engineReady = isPluginReadyForComposite(activePlugin, "face-swap");
  const health = getHealthStatus(activePlugin);
  const multiplier = sourceVideo
    ? Math.max(1, Math.min(3, Math.ceil(sourceVideo.durationSec / 8)))
    : 1;
  const estimatedCost = calculateRunCost(activePlugin, multiplier, null);

  async function handleSelectVideo(files: FileList | null) {
    if (!files || files.length === 0) return;
    try {
      const processed = await processUploadedVideoFile(files[0]);
      onChangeSourceVideo(processed);
      onSelectClip("");
      onNotify(
        `원본 영상 로드 완료 (${processed.width}×${processed.height} · ${formatDurationKo(processed.durationSec)})`
      );
    } catch (err) {
      onNotify(
        err instanceof Error
          ? err.message
          : "영상 파일을 처리하지 못했습니다."
      );
    }
  }

  async function handleSelectFaceImage(files: FileList | null) {
    if (!files || files.length === 0) return;
    try {
      const { added, skippedInvalid } = await processUploadedImageFiles(files, 0);
      if (skippedInvalid > 0 && added.length === 0) {
        onNotify("지원하지 않는 이미지 형식이거나 손상된 파일입니다. JPG·PNG·WebP 사진을 선택해 주세요.");
      }
      if (added.length > 0) {
        onChangeCompositeImage(added[0]);
        onSelectClip("");
        onNotify(`합성할 인물 사진 적용 완료: ${added[0].fileName}`);
      }
    } catch (err) {
      onNotify(
        err instanceof Error
          ? err.message
          : "인물 사진 파일을 처리하지 못했습니다."
      );
    }
  }

  function handleRunFaceSwap() {
    if (!sourceVideo) {
      onNotify("먼저 원본 영상을 업로드해 주세요.");
      return;
    }
    if (!compositeImage) {
      onNotify("합성할 인물(얼굴) 사진을 업로드해 주세요.");
      return;
    }
    onRequestComposite({
      mode: "face-swap",
      sourceVideo,
      compositeImage,
      faceSwapSettings,
      promptRecipe,
      multiplier,
    });
  }

  return (
    <div className="space-y-6">
      {/* Page Heading */}
      <header className="border-b border-white/[0.08] pb-5">
        <div className="flex flex-wrap items-center gap-2">
          <h1 className="font-display text-2xl font-semibold tracking-tight text-zinc-100">
            AI 영상 얼굴 합성
          </h1>
          <span className="rounded-full border border-emerald-500/30 bg-emerald-500/10 px-2.5 py-0.5 text-[11px] font-medium text-emerald-300">
            Face Swap 전용
          </span>
        </div>
        <p className="mt-1.5 text-sm text-zinc-400">
          원본 영상에 등장하는 인물의 얼굴을 첨부한 사진의 얼굴로 실시간 468포인트 랜드마크 추적·메쉬 워핑 합성합니다.
        </p>
      </header>

      {/* Engine Connection Banner */}
      <section
        aria-label="선택된 합성 엔진 상태"
        className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-white/[0.08] bg-[#121216] px-5 py-3.5"
      >
        <div className="flex flex-wrap items-center gap-2.5 text-xs">
          <span className="font-medium text-zinc-200">{activePlugin.name}</span>
          <span className="rounded-md bg-white/[0.06] px-2 py-0.5 text-[11px] text-zinc-300">
            {conn.shortTagKo}
          </span>
          <span className="text-zinc-700">·</span>
          <span
            className={
              health.status === "exhausted" || health.status === "disabled"
                ? "font-medium text-rose-400"
                : health.status === "warning"
                  ? "font-medium text-amber-400"
                  : "font-medium text-emerald-400"
            }
          >
            {health.labelKo}
          </span>
          <span className="text-zinc-700">·</span>
          <span className="text-zinc-400">
            예상 소모:{" "}
            <strong className="font-mono-tabular text-zinc-200">
              {estimatedCost.toLocaleString()}
            </strong>{" "}
            토큰 (온디바이스 무료 처리)
          </span>
        </div>

        <div className="flex items-center gap-2">
          {!engineReady && (
            <button
              type="button"
              onClick={onAutoConnectCompositeEngine}
              className="rounded-lg bg-amber-500 px-3 py-1.5 text-xs font-semibold text-zinc-950 transition hover:bg-amber-400 cursor-pointer"
            >
              무료 AI 얼굴 합성 엔진 연결
            </button>
          )}
          <button
            type="button"
            onClick={onGoToEngineSelect}
            className="rounded-lg border border-white/[0.12] px-3 py-1.5 text-xs text-zinc-300 transition hover:bg-white/[0.05] cursor-pointer"
          >
            엔진 설정
          </button>
        </div>
      </section>

      {/* Main 2-Column Workspace */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        {/* Left Column: Uploads + Settings + Action */}
        <div className="space-y-5 lg:col-span-5">
          {/* 1. Source Video Upload */}
          <section className="rounded-xl border border-white/[0.08] bg-[#121216] p-5 space-y-3">
            <div className="flex items-center justify-between">
              <h2 className="flex items-center gap-2 text-sm font-semibold text-zinc-100">
                <Film className="h-4 w-4 text-amber-400" />
                1. 원본 영상 업로드
              </h2>
              {sourceVideo && (
                <button
                  type="button"
                  disabled={isCompositing}
                  onClick={() => {
                    onChangeSourceVideo(null);
                    onSelectClip("");
                  }}
                  className="inline-flex items-center gap-1 rounded-md px-2 py-1 text-xs text-zinc-400 hover:bg-white/[0.06] hover:text-zinc-200 disabled:opacity-50 cursor-pointer"
                >
                  <X className="h-3.5 w-3.5" />
                  제거
                </button>
              )}
            </div>

            <input
              ref={videoInputRef}
              type="file"
              accept="video/mp4,video/webm,video/quicktime,video/*"
              className="hidden"
              onChange={(e) => {
                void handleSelectVideo(e.target.files);
                e.target.value = "";
              }}
            />

            {!sourceVideo ? (
              <div
                onClick={() => !isCompositing && videoInputRef.current?.click()}
                onDragOver={(e) => {
                  e.preventDefault();
                  setIsDraggingVideo(true);
                }}
                onDragLeave={() => setIsDraggingVideo(false)}
                onDrop={(e) => {
                  e.preventDefault();
                  setIsDraggingVideo(false);
                  if (!isCompositing) {
                    void handleSelectVideo(e.dataTransfer.files);
                  }
                }}
                className={`flex flex-col items-center justify-center rounded-xl border border-dashed px-4 py-8 text-center transition cursor-pointer ${
                  isDraggingVideo
                    ? "border-amber-400 bg-amber-500/10"
                    : "border-white/[0.14] bg-[#09090B]/60 hover:border-white/[0.28]"
                }`}
              >
                <Upload className="h-7 w-7 text-zinc-400" />
                <p className="mt-2.5 text-xs font-medium text-zinc-200">
                  얼굴을 바꿀 원본 영상을 드래그하거나 클릭해서 선택
                </p>
                <p className="mt-1 text-[11px] text-zinc-500">
                  MP4 · WebM · MOV (최대 45초 처리, 원본 오디오 유지)
                </p>
              </div>
            ) : (
              <div className="space-y-2.5">
                <div className="relative overflow-hidden rounded-lg border border-white/[0.1] bg-black">
                  <video
                    src={sourceVideo.previewUrl}
                    controls
                    playsInline
                    muted
                    className="max-h-48 w-full object-contain"
                  />
                </div>
                <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] text-zinc-400">
                  <span className="truncate max-w-[200px] font-medium text-zinc-200">
                    {sourceVideo.fileName}
                  </span>
                  <span className="font-mono-tabular">
                    {sourceVideo.width}×{sourceVideo.height} ·{" "}
                    {formatDurationKo(sourceVideo.durationSec)} ·{" "}
                    {formatFileSize(sourceVideo.sizeBytes)}
                  </span>
                </div>
              </div>
            )}
          </section>

          {/* 2. Target Face Photo Upload */}
          <section className="rounded-xl border border-white/[0.08] bg-[#121216] p-5 space-y-3">
            <div className="flex items-center justify-between">
              <h2 className="flex items-center gap-2 text-sm font-semibold text-zinc-100">
                <UserRound className="h-4 w-4 text-sky-400" />
                2. 합성할 인물(얼굴) 사진 첨부
              </h2>
              {compositeImage && (
                <button
                  type="button"
                  disabled={isCompositing}
                  onClick={() => {
                    onChangeCompositeImage(null);
                    onSelectClip("");
                  }}
                  className="inline-flex items-center gap-1 rounded-md px-2 py-1 text-xs text-zinc-400 hover:bg-white/[0.06] hover:text-zinc-200 disabled:opacity-50 cursor-pointer"
                >
                  <X className="h-3.5 w-3.5" />
                  제거
                </button>
              )}
            </div>

            <input
              ref={imageInputRef}
              type="file"
              accept="image/jpeg,image/png,image/webp"
              className="hidden"
              onChange={(e) => {
                void handleSelectFaceImage(e.target.files);
                e.target.value = "";
              }}
            />

            {!compositeImage ? (
              <div
                onClick={() => !isCompositing && imageInputRef.current?.click()}
                onDragOver={(e) => {
                  e.preventDefault();
                  setIsDraggingImage(true);
                }}
                onDragLeave={() => setIsDraggingImage(false)}
                onDrop={(e) => {
                  e.preventDefault();
                  setIsDraggingImage(false);
                  if (!isCompositing) {
                    void handleSelectFaceImage(e.dataTransfer.files);
                  }
                }}
                className={`flex flex-col items-center justify-center rounded-xl border border-dashed px-4 py-7 text-center transition cursor-pointer ${
                  isDraggingImage
                    ? "border-sky-400 bg-sky-500/10"
                    : "border-white/[0.14] bg-[#09090B]/60 hover:border-white/[0.28]"
                }`}
              >
                <ImagePlus className="h-7 w-7 text-zinc-400" />
                <p className="mt-2.5 text-xs font-medium text-zinc-200">
                  영상에 합성할 인물 사진을 드래그하거나 클릭해서 첨부
                </p>
                <p className="mt-1 text-[11px] text-zinc-500">
                  정면에 가깝고 얼굴이 선명한 JPG · PNG · WebP 사진 권장
                </p>
              </div>
            ) : (
              <div className="flex items-center gap-3.5 rounded-lg border border-white/[0.1] bg-[#09090B] p-3">
                <img
                  src={compositeImage.previewUrl}
                  alt={compositeImage.fileName}
                  className="h-20 w-20 shrink-0 rounded-lg border border-white/[0.1] object-cover"
                />
                <div className="min-w-0 flex-1 space-y-1">
                  <p className="truncate text-xs font-medium text-zinc-100">
                    {compositeImage.fileName}
                  </p>
                  <p className="font-mono-tabular text-[11px] text-zinc-400">
                    {compositeImage.width}×{compositeImage.height} ·{" "}
                    {formatFileSize(compositeImage.sizeBytes)}
                  </p>
                  <button
                    type="button"
                    disabled={isCompositing}
                    onClick={() => imageInputRef.current?.click()}
                    className="mt-1 text-[11px] font-medium text-sky-400 hover:text-sky-300 disabled:opacity-50 cursor-pointer"
                  >
                    다른 인물 사진으로 교체
                  </button>
                </div>
              </div>
            )}
          </section>

          {/* 3. Split Prompt Section: A) Lighting/Color Style + B) Clothes/Background Scene Edit */}
          <section className="rounded-xl border border-white/[0.08] bg-[#121216] p-5 space-y-5">
            {/* 3-A: Lighting / Color / Mood Prompt */}
            <div className="space-y-2.5">
              <div className="flex items-center justify-between gap-2">
                <h2 className="flex items-center gap-2 text-sm font-semibold text-zinc-100">
                  <Sparkles className="h-4 w-4 text-amber-400" />
                  3-A. 조명 · 색감 · 분위기 프롬프트
                  <span className="rounded bg-amber-500/15 px-1.5 py-0.5 text-[10px] font-medium text-amber-300">
                    미리보기 즉시 반영
                  </span>
                </h2>
                {faceSwapSettings.prompt.trim() && (
                  <button
                    type="button"
                    disabled={isCompositing}
                    onClick={() =>
                      onChangeFaceSwapSettings({
                        ...faceSwapSettings,
                        prompt: "",
                      })
                    }
                    className="text-[11px] text-zinc-400 hover:text-zinc-200 disabled:opacity-50 cursor-pointer"
                  >
                    지우기
                  </button>
                )}
              </div>
              <p className="text-[11px] text-zinc-400">
                조명, 색감, 흑백·빈티지, 밝기·대비, 부드러운 글로우, 비네팅 등 영상 톤 보정
              </p>

              <textarea
                rows={2}
                disabled={isCompositing}
                value={faceSwapSettings.prompt}
                onChange={(e) =>
                  onChangeFaceSwapSettings({
                    ...faceSwapSettings,
                    prompt: e.target.value,
                  })
                }
                placeholder="예: 따뜻한 골든아워 시네마틱 조명과 화사한 피부톤 (비워두면 원본 색감 유지)"
                className="w-full resize-none rounded-lg border border-white/[0.12] bg-[#09090B] px-3 py-2 text-xs leading-relaxed text-zinc-100 placeholder:text-zinc-500 focus:border-amber-500 focus:outline-none disabled:opacity-50"
              />

              <div className="flex flex-wrap gap-1.5">
                {STYLE_PROMPT_PRESETS.map((preset) => (
                  <button
                    key={preset}
                    type="button"
                    disabled={isCompositing}
                    onClick={() =>
                      onChangeFaceSwapSettings({
                        ...faceSwapSettings,
                        prompt: preset,
                      })
                    }
                    className="rounded-full border border-white/[0.1] bg-[#09090B] px-2.5 py-1 text-[11px] text-zinc-300 transition hover:border-amber-500/50 hover:text-amber-200 disabled:opacity-50 cursor-pointer"
                  >
                    {preset}
                  </button>
                ))}
              </div>

              {faceSwapSettings.prompt.trim() && (
                <div className="flex items-center gap-2 rounded-lg border border-amber-500/25 bg-amber-500/[0.06] px-3 py-2 text-[11px] text-amber-200">
                  {isInterpretingPrompt ? (
                    <>
                      <Loader2 className="h-3.5 w-3.5 animate-spin text-amber-400" />
                      <span>Gemini AI가 조명·색감 스타일을 분석 중...</span>
                    </>
                  ) : (
                    <>
                      <Sparkles className="h-3.5 w-3.5 shrink-0 text-amber-400" />
                      <span>
                        적용 스타일: <strong>{promptRecipe.summaryKo}</strong>
                      </span>
                    </>
                  )}
                </div>
              )}
            </div>

            <div className="border-t border-white/[0.08]" />

            {/* 3-B: Clothes / Background / Scene Edit Prompt (AI V2V + RTX Face Re-lock) */}
            <div className="space-y-2.5">
              <div className="flex items-center justify-between gap-2">
                <h2 className="flex items-center gap-2 text-sm font-semibold text-zinc-100">
                  <Film className="h-4 w-4 text-sky-400" />
                  3-B. 옷 · 배경 · 장면 변경 프롬프트
                  <span className="rounded bg-sky-500/15 px-1.5 py-0.5 text-[10px] font-medium text-sky-300">
                    AI V2V + 얼굴 재고정
                  </span>
                </h2>
                {faceSwapSettings.sceneEditPrompt.trim() && (
                  <button
                    type="button"
                    disabled={isCompositing}
                    onClick={() =>
                      onChangeFaceSwapSettings({
                        ...faceSwapSettings,
                        sceneEditPrompt: "",
                      })
                    }
                    className="text-[11px] text-zinc-400 hover:text-zinc-200 disabled:opacity-50 cursor-pointer"
                  >
                    지우기
                  </button>
                )}
              </div>
              <p className="text-[11px] text-zinc-400">
                옷·배경·피사체 자체를 새로 바꿀 때 입력 (비워두면 원본 옷·배경 유지 및 초고속 얼굴 합성만 실행)
              </p>

              <textarea
                rows={2}
                disabled={isCompositing}
                value={faceSwapSettings.sceneEditPrompt}
                onChange={(e) =>
                  onChangeFaceSwapSettings({
                    ...faceSwapSettings,
                    sceneEditPrompt: e.target.value,
                  })
                }
                placeholder="예: 우아한 빨간 드레스로 바꾸고 배경을 석양 해변으로 변경 (생성 버튼 클릭 시 2단계 AI 재합성 실행)"
                className="w-full resize-none rounded-lg border border-white/[0.12] bg-[#09090B] px-3 py-2 text-xs leading-relaxed text-zinc-100 placeholder:text-zinc-500 focus:border-sky-500 focus:outline-none disabled:opacity-50"
              />

              <div className="flex flex-wrap gap-1.5">
                {SCENE_EDIT_PROMPT_PRESETS.map((preset) => (
                  <button
                    key={preset}
                    type="button"
                    disabled={isCompositing}
                    onClick={() =>
                      onChangeFaceSwapSettings({
                        ...faceSwapSettings,
                        sceneEditPrompt: preset,
                      })
                    }
                    className="rounded-full border border-white/[0.1] bg-[#09090B] px-2.5 py-1 text-[11px] text-zinc-300 transition hover:border-sky-500/50 hover:text-sky-200 disabled:opacity-50 cursor-pointer"
                  >
                    {preset}
                  </button>
                ))}
              </div>

              {faceSwapSettings.sceneEditPrompt.trim() && (
                <div className="rounded-lg border border-sky-500/25 bg-sky-500/[0.06] px-3 py-2 text-[11px] leading-relaxed text-sky-200">
                  <strong>2단계 AI 파이프라인 활성화:</strong> 1단계 AI V2V로 옷·배경을 프롬프트대로 새로 생성한 뒤 → 2단계 RTX GPU 얼굴 합성으로 첨부 인물 얼굴을 선명하게 재고정합니다.
                </div>
              )}
            </div>
          </section>

          {/* 4. Face Swap Engine & Fine-Tuning Controls */}
          <section className="rounded-xl border border-white/[0.08] bg-[#121216] p-5 space-y-4">
            <div className="flex items-center justify-between">
              <h2 className="flex items-center gap-2 text-sm font-semibold text-zinc-100">
                <SlidersHorizontal className="h-4 w-4 text-zinc-400" />
                4. 합성 엔진 및 옵션
              </h2>
              <button
                type="button"
                disabled={isCompositing}
                onClick={() =>
                  onChangeFaceSwapSettings(DEFAULT_FACE_SWAP_SETTINGS)
                }
                className="inline-flex items-center gap-1 rounded-md px-2 py-1 text-[11px] text-zinc-400 hover:bg-white/[0.06] hover:text-zinc-200 disabled:opacity-50 cursor-pointer"
              >
                <RotateCcw className="h-3 w-3" />
                초기화
              </button>
            </div>

            {/* Engine Mode Selector */}
            <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
              <button
                type="button"
                disabled={isCompositing}
                onClick={() =>
                  onChangeFaceSwapSettings({
                    ...faceSwapSettings,
                    engineMode: "deep-gpu",
                  })
                }
                className={`flex flex-col items-start rounded-lg border p-3 text-left transition cursor-pointer ${
                  faceSwapSettings.engineMode === "deep-gpu"
                    ? "border-amber-500/70 bg-amber-500/15 text-amber-100"
                    : "border-white/[0.1] bg-[#09090B] text-zinc-400 hover:text-zinc-200"
                }`}
              >
                <span className="flex items-center gap-1.5 text-xs font-semibold">
                  <Sparkles className="h-3.5 w-3.5 text-amber-400" />
                  딥러닝 GPU (추천)
                </span>
                <span className="mt-1 text-[11px] leading-snug opacity-80">
                  InsightFace + GFPGAN 신경망으로 표정·각도·피부 질감까지 자연스럽게 합성
                </span>
              </button>
              <button
                type="button"
                disabled={isCompositing}
                onClick={() =>
                  onChangeFaceSwapSettings({
                    ...faceSwapSettings,
                    engineMode: "fast-local",
                  })
                }
                className={`flex flex-col items-start rounded-lg border p-3 text-left transition cursor-pointer ${
                  faceSwapSettings.engineMode === "fast-local"
                    ? "border-sky-500/70 bg-sky-500/15 text-sky-100"
                    : "border-white/[0.1] bg-[#09090B] text-zinc-400 hover:text-zinc-200"
                }`}
              >
                <span className="text-xs font-semibold">로컬 즉시 합성</span>
                <span className="mt-1 text-[11px] leading-snug opacity-80">
                  서버 대기 없이 브라우저 2D로 초고속 테스트
                </span>
              </button>
            </div>

            {faceSwapSettings.engineMode === "deep-gpu" ? (
              <label className="flex items-center justify-between gap-3 rounded-lg border border-white/[0.08] bg-[#09090B] px-3.5 py-3 cursor-pointer">
                <div className="space-y-0.5">
                  <p className="text-xs font-medium text-zinc-100">
                    HD 얼굴 복원 & 피부 질감 보정 (GFPGAN)
                  </p>
                  <p className="text-[11px] text-zinc-400">
                    합성된 얼굴의 해상도와 모공·조명 디테일을 선명하게 복원합니다.
                  </p>
                </div>
                <input
                  type="checkbox"
                  disabled={isCompositing}
                  checked={faceSwapSettings.enableFaceEnhancer}
                  onChange={(e) =>
                    onChangeFaceSwapSettings({
                      ...faceSwapSettings,
                      enableFaceEnhancer: e.target.checked,
                    })
                  }
                  className="h-4 w-4 accent-amber-500"
                />
              </label>
            ) : (
              <>
                {/* Max Faces */}
                <div className="space-y-1.5">
                  <div className="flex items-center justify-between text-xs">
                    <span className="text-zinc-300">합성 대상 얼굴 수</span>
                  </div>
                  <div className="grid grid-cols-2 gap-2">
                    {([1, 3] as const).map((count) => (
                      <button
                        key={count}
                        type="button"
                        disabled={isCompositing}
                        onClick={() =>
                          onChangeFaceSwapSettings({
                            ...faceSwapSettings,
                            maxFaces: count,
                          })
                        }
                        className={`rounded-lg border px-3 py-1.5 text-xs font-medium transition cursor-pointer ${
                          faceSwapSettings.maxFaces === count
                            ? "border-amber-500/60 bg-amber-500/15 text-amber-200"
                            : "border-white/[0.1] bg-[#09090B] text-zinc-400 hover:text-zinc-200"
                        }`}
                      >
                        {count === 1 ? "대표 인물 1명" : "최대 3명 동시"}
                      </button>
                    ))}
                  </div>
                </div>

                {/* Blend Opacity */}
                <div className="space-y-1">
                  <div className="flex items-center justify-between text-xs">
                    <span className="text-zinc-300">얼굴 합성 강도 (불투명도)</span>
                    <span className="font-mono-tabular text-zinc-400">
                      {faceSwapSettings.blendOpacityPct}%
                    </span>
                  </div>
                  <input
                    type="range"
                    min={50}
                    max={100}
                    step={1}
                    disabled={isCompositing}
                    value={faceSwapSettings.blendOpacityPct}
                    onChange={(e) =>
                      onChangeFaceSwapSettings({
                        ...faceSwapSettings,
                        blendOpacityPct: Number(e.target.value),
                      })
                    }
                    className="w-full accent-amber-500"
                  />
                </div>

                {/* Color Match */}
                <div className="space-y-1">
                  <div className="flex items-center justify-between text-xs">
                    <span className="text-zinc-300">피부톤 · 조명 자동 맞춤</span>
                    <span className="font-mono-tabular text-zinc-400">
                      {faceSwapSettings.colorMatchPct}%
                    </span>
                  </div>
                  <input
                    type="range"
                    min={0}
                    max={100}
                    step={5}
                    disabled={isCompositing}
                    value={faceSwapSettings.colorMatchPct}
                    onChange={(e) =>
                      onChangeFaceSwapSettings({
                        ...faceSwapSettings,
                        colorMatchPct: Number(e.target.value),
                      })
                    }
                    className="w-full accent-amber-500"
                  />
                </div>

                {/* Edge Feather */}
                <div className="space-y-1">
                  <div className="flex items-center justify-between text-xs">
                    <span className="text-zinc-300">얼굴 경계 부드러움 (페더링)</span>
                    <span className="font-mono-tabular text-zinc-400">
                      {faceSwapSettings.edgeFeatherPx}px
                    </span>
                  </div>
                  <input
                    type="range"
                    min={2}
                    max={24}
                    step={1}
                    disabled={isCompositing}
                    value={faceSwapSettings.edgeFeatherPx}
                    onChange={(e) =>
                      onChangeFaceSwapSettings({
                        ...faceSwapSettings,
                        edgeFeatherPx: Number(e.target.value),
                      })
                    }
                    className="w-full accent-amber-500"
                  />
                </div>

                {/* Tracking Smoothing */}
                <div className="space-y-1">
                  <div className="flex items-center justify-between text-xs">
                    <span className="text-zinc-300">프레임 추적 떨림 방지</span>
                    <span className="font-mono-tabular text-zinc-400">
                      {faceSwapSettings.smoothingPct}%
                    </span>
                  </div>
                  <input
                    type="range"
                    min={0}
                    max={85}
                    step={5}
                    disabled={isCompositing}
                    value={faceSwapSettings.smoothingPct}
                    onChange={(e) =>
                      onChangeFaceSwapSettings({
                        ...faceSwapSettings,
                        smoothingPct: Number(e.target.value),
                      })
                    }
                    className="w-full accent-amber-500"
                  />
                </div>
              </>
            )}
          </section>

          {/* Execute / Cancel Button */}
          <div className="flex items-center gap-2.5">
            {!isCompositing ? (
              <button
                type="button"
                disabled={!sourceVideo || !compositeImage}
                onClick={handleRunFaceSwap}
                className="flex flex-1 items-center justify-center gap-2 rounded-xl bg-amber-500 px-5 py-3.5 text-sm font-semibold text-zinc-950 shadow-lg shadow-amber-500/10 transition hover:bg-amber-400 disabled:cursor-not-allowed disabled:opacity-40 cursor-pointer"
              >
                <Play className="h-4 w-4 fill-current" />
                AI 얼굴 합성 영상 생성
              </button>
            ) : (
              <button
                type="button"
                onClick={onCancelComposite}
                className="flex flex-1 items-center justify-center gap-2 rounded-xl border border-rose-500/40 bg-rose-500/15 px-5 py-3.5 text-sm font-semibold text-rose-200 transition hover:bg-rose-500/25 cursor-pointer"
              >
                <Square className="h-4 w-4 fill-current" />
                합성 중지 ({elapsedSec.toFixed(1)}초)
              </button>
            )}
          </div>
        </div>

        {/* Right Column: Preview / Progress / Result Comparison */}
        <div className="space-y-5 lg:col-span-7">
          <section className="rounded-xl border border-white/[0.08] bg-[#121216] p-5 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h2 className="text-sm font-semibold text-zinc-100">
                {activeClip
                  ? "합성 완료 영상 비교 및 다운로드"
                  : "실시간 얼굴 합성 미리보기 (첫 프레임)"}
              </h2>
              {activeClip && (
                <button
                  type="button"
                  onClick={() => onSelectClip("")}
                  className="rounded-lg border border-white/[0.12] px-2.5 py-1 text-xs text-zinc-300 hover:bg-white/[0.05] cursor-pointer"
                >
                  미리보기로 돌아가기
                </button>
              )}
            </div>

            {/* Error Banner */}
            {errorMsg && (
              <div className="flex items-start gap-2.5 rounded-xl border border-rose-500/30 bg-rose-500/10 p-4 text-xs text-rose-200">
                <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-rose-400" />
                <div className="space-y-1">
                  <p className="font-semibold text-rose-100">
                    AI 얼굴 합성 오류
                  </p>
                  <p className="leading-relaxed text-rose-200/90">{errorMsg}</p>
                </div>
              </div>
            )}

            {/* Progress Bar while Compositing */}
            {isCompositing && progress && (
              <div className="space-y-2.5 rounded-xl border border-amber-500/25 bg-amber-500/[0.06] p-4">
                <div className="flex items-center justify-between gap-2 text-xs">
                  <span className="flex items-center gap-2 font-medium text-amber-200">
                    <Loader2 className="h-4 w-4 animate-spin text-amber-400" />
                    {progress.stageLabel}
                  </span>
                  {typeof progress.percent === "number" && (
                    <span className="font-mono-tabular font-semibold text-amber-300">
                      {progress.percent}%
                    </span>
                  )}
                </div>
                <div className="h-2 overflow-hidden rounded-full bg-white/[0.08]">
                  <div
                    className="h-full rounded-full bg-amber-500 transition-all duration-300"
                    style={{ width: `${progress.percent ?? 15}%` }}
                  />
                </div>
              </div>
            )}

            {/* Result Video Compare Monitor OR Live Keyframe Preview */}
            {activeClip ? (
              <VideoCompareMonitor clip={activeClip} />
            ) : !sourceVideo || !compositeImage ? (
              <div className="flex min-h-[340px] flex-col items-center justify-center rounded-xl border border-dashed border-white/[0.1] bg-[#09090B]/70 p-8 text-center">
                <UserRound className="h-10 w-10 text-zinc-600" />
                <p className="mt-3 text-sm font-medium text-zinc-300">
                  원본 영상과 합성할 인물 사진을 모두 올려주세요
                </p>
                <p className="mt-1.5 max-w-md text-xs leading-relaxed text-zinc-500">
                  두 파일이 준비되면 첫 프레임 얼굴 합성 결과가 여기에 즉시 미리보기로 표시됩니다. 슬라이더로 피부톤과 경계를 맞춘 뒤 전체 영상 합성을 실행하세요.
                </p>
              </div>
            ) : (
              <div className="space-y-3">
                <div className="relative flex min-h-[300px] items-center justify-center overflow-hidden rounded-xl border border-white/[0.1] bg-black">
                  {faceSwapSettings.engineMode === "deep-gpu" ? (
                    deepPreviewUrl ? (
                      <img
                        src={deepPreviewUrl}
                        alt="딥러닝 얼굴 합성 미리보기"
                        className="max-h-[440px] max-w-full object-contain"
                      />
                    ) : (
                      <img
                        src={sourceVideo.keyframeDataUrl}
                        alt="원본 첫 프레임"
                        className="max-h-[440px] max-w-full object-contain opacity-60"
                      />
                    )
                  ) : (
                    <canvas
                      ref={previewCanvasRef}
                      className="max-h-[440px] max-w-full object-contain"
                    />
                  )}
                  {isPreviewLoading && (
                    <div className="absolute inset-0 flex items-center justify-center bg-black/55 backdrop-blur-[1px]">
                      <div className="flex items-center gap-2 rounded-lg bg-[#121216]/95 px-3.5 py-2 text-xs text-zinc-200">
                        <Loader2 className="h-4 w-4 animate-spin text-amber-400" />
                        {faceSwapSettings.engineMode === "deep-gpu"
                          ? "딥러닝 신경망(InsightFace) 첫 프레임 얼굴 합성 미리보기 생성 중..."
                          : "얼굴 랜드마크 분석 및 미리보기 합성 중..."}
                      </div>
                    </div>
                  )}
                </div>

                {previewError ? (
                  <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-rose-300">
                    <span className="flex items-center gap-1.5">
                      <AlertTriangle className="h-3.5 w-3.5 shrink-0" />
                      {previewError}
                    </span>
                    {faceSwapSettings.engineMode === "deep-gpu" && (
                      <button
                        type="button"
                        onClick={() => setDeepPreviewRefreshKey((k) => k + 1)}
                        className="rounded-md border border-white/[0.14] px-2.5 py-1 text-[11px] text-zinc-200 hover:bg-white/[0.06] cursor-pointer"
                      >
                        미리보기 재시도
                      </button>
                    )}
                  </div>
                ) : faceSwapSettings.engineMode === "deep-gpu" ? (
                  <p className="text-xs text-emerald-300/90">
                    {deepPreviewUrl
                      ? "딥러닝 InsightFace 첫 프레임 미리보기 완료 · 마음에 드시면 왼쪽 'AI 얼굴 합성 영상 생성' 버튼으로 전체 영상을 합성하세요."
                      : "딥러닝 미리보기를 준비 중입니다..."}
                  </p>
                ) : detectedVideoFaces !== null ? (
                  <p className="text-xs text-zinc-400">
                    {detectedVideoFaces > 0
                      ? `첫 프레임에서 얼굴 ${detectedVideoFaces}개 감지됨 · 로컬 2D 비율 보존 + 조명 전이 적용됨`
                      : "첫 프레임에서 얼굴이 감지되지 않았습니다. 영상 중간에 얼굴이 등장하면 전체 합성 시 자동으로 추적·합성됩니다."}
                  </p>
                ) : null}
              </div>
            )}
          </section>

          {/* Generated Clips History */}
          {clips.length > 0 && (
            <section className="rounded-xl border border-white/[0.08] bg-[#121216] p-5 space-y-3">
              <h3 className="text-xs font-semibold uppercase tracking-wider text-zinc-400">
                최근 얼굴 합성 결과 ({clips.length})
              </h3>
              <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
                {clips.map((clip) => {
                  const selected = clip.id === activeClipId;
                  return (
                    <button
                      key={clip.id}
                      type="button"
                      onClick={() => onSelectClip(clip.id)}
                      className={`flex flex-col items-start rounded-lg border p-3 text-left transition cursor-pointer ${
                        selected
                          ? "border-amber-500/50 bg-amber-500/10"
                          : "border-white/[0.08] bg-[#09090B] hover:border-white/[0.2]"
                      }`}
                    >
                      <span className="w-full truncate text-xs font-medium text-zinc-100">
                        {clip.sourceFileName} ← {clip.imageFileName}
                      </span>
                      <span className="mt-1 font-mono-tabular text-[11px] text-zinc-400">
                        {clip.width}×{clip.height} ·{" "}
                        {formatDurationKo(clip.durationSec)} ·{" "}
                        {formatClipTime(clip.createdAt)}
                      </span>
                    </button>
                  );
                })}
              </div>
            </section>
          )}
        </div>
      </div>
    </div>
  );
}
