import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Sidebar } from "./components/Sidebar";
import { ContextHeader } from "./components/ContextHeader";
import { VideoCreatePlaceholder } from "./components/VideoCreatePlaceholder";
import {
  ImageToVideoWorkspace,
  type VideoGenerationRequest,
} from "./components/ImageToVideoWorkspace";
import {
  VideoCompositeWorkspace,
  type VideoCompositeRequest,
} from "./components/VideoCompositeWorkspace";
import type { AppMenuId } from "./data/navigation";
import { PluginRegistry } from "./components/PluginRegistry";
import { RoutingTestPanel } from "./components/RoutingTestPanel";
import { UsageLogTable } from "./components/UsageLogTable";
import { SwitchPluginModal } from "./components/SwitchPluginModal";
import {
  DEFAULT_AI_PLUGINS,
  INITIAL_RUN_LOGS,
  TEST_WORKLOAD_PRESETS,
} from "./data/defaultPlugins";
import { getFaceMaskPreset } from "./data/faceMaskPresets";
import { renderCompositeVideoWithAiMatting } from "./lib/aiMattingCompositor";
import { renderFaceMaskTrackedVideo } from "./lib/faceMaskTracker";
import {
  getIndependentAlternativePlugins,
  getPluginConnectionInfo,
  isPluginReadyForComposite,
  pickBestCompositePluginId,
  pickBestUsablePluginId,
} from "./lib/pluginCapabilities";
import {
  loadActivePluginId,
  loadPlugins,
  loadRunLogs,
  saveActivePluginId,
  savePlugins,
  saveRunLogs,
} from "./lib/pluginStorage";
import {
  calculateRunCost,
  evaluateTokenGuard,
  getHealthStatus,
} from "./lib/tokenGuard";
import {
  VideoApiError,
  fetchServerHealth,
  generateExternalApiVideo,
  generateExternalCompositeVideo,
  generateFreeHfCompositeV2V,
  generateFreeHfVideo,
  generateGeminiRealVideo,
} from "./lib/videoApi";
import { fileToBase64 } from "./lib/videoFileUtils";
import {
  DEFAULT_BACKGROUND_SETTINGS,
  DEFAULT_FACE_MASK_SETTINGS,
  DEFAULT_OVERLAY_SETTINGS,
  DEFAULT_STYLE_FUSION_SETTINGS,
  getCompositeModeLabel,
  type BackgroundReplaceSettings,
  type CompositeMode,
  type CompositeProgress,
  type CompositeVideoClip,
  type FaceMaskSettings,
  type ImageOverlaySettings,
  type StyleFusionSettings,
  type UploadedSourceVideo,
} from "./types/composite";
import type { AiPlugin, PluginRunLog, TokenGuardResult } from "./types/plugin";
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
} from "./types/video";

interface PendingSwitchModal {
  kind: "routing-test" | "image-to-video" | "video-composite";
  currentPlugin: AiPlugin;
  guardResult: TokenGuardResult;
  jobLabel: string;
  multiplier: number;
  customCost: number | null;
  videoRequest?: VideoGenerationRequest;
  compositeRequest?: VideoCompositeRequest;
}

export default function App() {
  const [plugins, setPlugins] = useState<AiPlugin[]>(() =>
    loadPlugins(DEFAULT_AI_PLUGINS)
  );
  const [logs, setLogs] = useState<PluginRunLog[]>(() =>
    loadRunLogs(INITIAL_RUN_LOGS)
  );

  const [activePluginId, setActivePluginId] = useState<string>(() => {
    const initialPlugins = loadPlugins(DEFAULT_AI_PLUGINS);
    const bestUsableId = pickBestUsablePluginId(initialPlugins);
    const saved = loadActivePluginId(bestUsableId);
    const savedPlugin = initialPlugins.find((p) => p.id === saved);
    // Respect the user's saved engine choice if it still exists
    if (savedPlugin) {
      return savedPlugin.id;
    }
    return bestUsableId;
  });

  const [serverHealth, setServerHealth] = useState<ServerEngineHealth | null>(
    null
  );

  const [workloadPresetId, setWorkloadPresetId] = useState<string>(
    TEST_WORKLOAD_PRESETS[0].id
  );
  const [customCostInput, setCustomCostInput] = useState<string>("");
  const [activeMenu, setActiveMenu] = useState<AppMenuId>("plugins");
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);

  const [showAddForm, setShowAddForm] = useState(false);

  // Lifted Image -> Video Workspace State (preserved across menu navigation)
  const [uploadedImages, setUploadedImages] = useState<UploadedSourceImage[]>(
    []
  );
  const [videoPrompt, setVideoPrompt] = useState<string>("");
  const [imageMode, setImageMode] = useState<ImageSequenceMode>("sequence");
  const [aspectRatio, setAspectRatio] = useState<VideoAspectRatio>("16:9");
  const [durationSec, setDurationSec] = useState<VideoDurationSec>(4);
  const [resolution, setResolution] = useState<VideoResolution>("720p");

  const [isGeneratingVideo, setIsGeneratingVideo] = useState(false);
  const [videoProgress, setVideoProgress] =
    useState<VideoGenerationProgress | null>(null);
  const [videoError, setVideoError] = useState<VideoGenerationError | null>(
    null
  );
  const [generatedClips, setGeneratedClips] = useState<GeneratedVideoClip[]>(
    []
  );
  const [activeClipId, setActiveClipId] = useState<string | null>(null);

  const abortControllerRef = useRef<AbortController | null>(null);

  // Lifted AI Video Compositing Workspace State (preserved across menu navigation)
  const [compositeMode, setCompositeMode] =
    useState<CompositeMode>("background-replace");
  const [compositeSourceVideo, setCompositeSourceVideo] =
    useState<UploadedSourceVideo | null>(null);
  const [compositeImage, setCompositeImage] =
    useState<UploadedSourceImage | null>(null);
  const [bgSettings, setBgSettings] = useState<BackgroundReplaceSettings>(
    DEFAULT_BACKGROUND_SETTINGS
  );
  const [overlaySettings, setOverlaySettings] = useState<ImageOverlaySettings>(
    DEFAULT_OVERLAY_SETTINGS
  );
  const [faceMaskSettings, setFaceMaskSettings] = useState<FaceMaskSettings>(
    DEFAULT_FACE_MASK_SETTINGS
  );
  const [styleSettings, setStyleSettings] = useState<StyleFusionSettings>(
    DEFAULT_STYLE_FUSION_SETTINGS
  );
  const [isCompositing, setIsCompositing] = useState(false);
  const [compositeProgress, setCompositeProgress] =
    useState<CompositeProgress | null>(null);
  const [compositeError, setCompositeError] = useState<string | null>(null);
  const [compositeClips, setCompositeClips] = useState<CompositeVideoClip[]>(
    []
  );
  const [activeCompositeClipId, setActiveCompositeClipId] = useState<
    string | null
  >(null);

  const compositeAbortRef = useRef<AbortController | null>(null);

  const [switchModal, setSwitchModal] = useState<PendingSwitchModal | null>(
    null
  );
  const [toastMsg, setToastMsg] = useState<string | null>(null);

  useEffect(() => {
    savePlugins(plugins);
  }, [plugins]);

  useEffect(() => {
    saveActivePluginId(activePluginId);
  }, [activePluginId]);

  useEffect(() => {
    saveRunLogs(logs);
  }, [logs]);

  useEffect(() => {
    if (!toastMsg) return;
    const t = setTimeout(() => setToastMsg(null), 4000);
    return () => clearTimeout(t);
  }, [toastMsg]);

  useEffect(() => {
    let mounted = true;
    void fetchServerHealth()
      .then((health) => {
        if (mounted) setServerHealth(health);
      })
      .catch(() => {
        if (mounted) {
          setServerHealth({
            ok: false,
            hasGeminiKey: false,
            hasHfToken: false,
            hfTokenValidPrefix: false,
          });
        }
      });
    return () => {
      mounted = false;
    };
  }, []);

  const activePlugin = useMemo(() => {
    return plugins.find((p) => p.id === activePluginId) ?? plugins[0];
  }, [plugins, activePluginId]);

  const independentAlternatives = useMemo(() => {
    if (!activePlugin) return [];
    return getIndependentAlternativePlugins(plugins, activePlugin);
  }, [plugins, activePlugin]);

  const kpi = useMemo(() => {
    let enabledCount = 0;
    let freeRemaining = 0;
    let paidRemaining = 0;
    let alertCount = 0;

    for (const p of plugins) {
      const rem = Math.max(0, p.quotaLimit - p.usedTokens);
      if (p.enabled) {
        enabledCount += 1;
        if (p.tier === "free") freeRemaining += rem;
        else paidRemaining += rem;
      }
      const h = getHealthStatus(p);
      if (h.status === "warning" || h.status === "exhausted") {
        alertCount += 1;
      }
    }
    return { enabledCount, freeRemaining, paidRemaining, alertCount };
  }, [plugins]);

  const ensureUsableCompositePluginSelected = useCallback(
    (mode: CompositeMode, showNotice: boolean): AiPlugin | undefined => {
      const current = plugins.find((p) => p.id === activePluginId) ?? plugins[0];
      if (isPluginReadyForComposite(current, mode)) {
        return current;
      }
      const bestId = pickBestCompositePluginId(plugins, mode);
      const best = plugins.find((p) => p.id === bestId);
      if (best) {
        if (!best.enabled) {
          setPlugins((prev) =>
            prev.map((p) => (p.id === best.id ? { ...p, enabled: true } : p))
          );
        }
        setActivePluginId(best.id);
        setCompositeError(null);
        if (showNotice && best.id !== current?.id) {
          setToastMsg(
            `${getCompositeModeLabel(mode)}에 최적화된 무료 AI 엔진(${best.name})이 자동 연결되었습니다.`
          );
        }
        return { ...best, enabled: true };
      }
      return current;
    },
    [plugins, activePluginId]
  );

  const handleChangeCompositeMode = useCallback(
    (nextMode: CompositeMode) => {
      setCompositeMode(nextMode);
      setCompositeError(null);
      ensureUsableCompositePluginSelected(nextMode, true);
    },
    [ensureUsableCompositePluginSelected]
  );

  const handleSelectMenu = useCallback(
    (menu: AppMenuId) => {
      if (menu === "video-image-to-video") {
        // Only switch if the current selection is compositing-only (MediaPipe) or missing; never override between video engines
        const current = plugins.find((p) => p.id === activePluginId);
        const currentConn = current ? getPluginConnectionInfo(current) : null;
        if (!current || !currentConn?.supportsImageToVideo) {
          const fallbackId = pickBestUsablePluginId(plugins);
          setActivePluginId(fallbackId);
          setVideoError(null);
        }
      } else if (menu === "video-composite") {
        ensureUsableCompositePluginSelected(compositeMode, true);
      }
      setActiveMenu(menu);
    },
    [plugins, activePluginId, ensureUsableCompositePluginSelected, compositeMode]
  );

  const handleSelectVideoEngine = useCallback(
    (pluginId: string) => {
      const target = plugins.find((p) => p.id === pluginId);
      if (!target) return;
      setActivePluginId(target.id);
      setVideoError(null);
      setToastMsg(`생성 엔진이 "${target.name}"(으)로 전환되었습니다.`);
    },
    [plugins]
  );

  const commitPluginExecution = useCallback(
    (
      pluginId: string,
      multiplier: number,
      customCost: number | null,
      jobLabel: string,
      status: PluginRunLog["status"],
      switchedFromPluginName?: string,
      suppressToast?: boolean
    ): number => {
      const target = plugins.find((p) => p.id === pluginId);
      if (!target) return 0;
      const spent = calculateRunCost(target, multiplier, customCost);

      setPlugins((prev) =>
        prev.map((p) =>
          p.id === target.id
            ? { ...p, usedTokens: p.usedTokens + spent }
            : p
        )
      );

      const newLog: PluginRunLog = {
        id: `log-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
        timestamp: Date.now(),
        pluginId: target.id,
        pluginName: target.name,
        tier: target.tier,
        jobLabel,
        tokensSpent: spent,
        status,
        switchedFromPluginName,
      };
      setLogs((prev) => [newLog, ...prev]);

      if (status === "switched" && switchedFromPluginName) {
        setActivePluginId(target.id);
        if (!suppressToast) {
          setToastMsg(
            `${switchedFromPluginName} → ${target.name} 전환 완료 (-${spent.toLocaleString()} 토큰)`
          );
        }
      } else if (status === "forced") {
        if (!suppressToast) {
          setToastMsg(
            `${target.name} 경고 무시 강제 실행 완료 (-${spent.toLocaleString()} 토큰)`
          );
        }
      } else if (!suppressToast) {
        setToastMsg(
          `${target.name} 정상 실행 완료 (-${spent.toLocaleString()} 토큰)`
        );
      }

      return spent;
    },
    [plugins]
  );

  const handleCancelVideoGeneration = useCallback(() => {
    abortControllerRef.current?.abort();
    abortControllerRef.current = null;
    setIsGeneratingVideo(false);
    setVideoProgress(null);
    setToastMsg("AI 영상 생성 요청을 취소했습니다.");
  }, []);

  const executeImageToVideo = useCallback(
    async (
      pluginId: string,
      request: VideoGenerationRequest,
      logStatus: PluginRunLog["status"],
      switchedFromPluginName?: string
    ) => {
      const target = plugins.find((p) => p.id === pluginId);
      if (!target) return;

      const conn = getPluginConnectionInfo(target);
      if (!conn.supportsImageToVideo) {
        setVideoError({
          summary: `${target.name}은(는) AI 영상 합성 전용 온디바이스 엔진입니다. 이미지 → 영상 변환을 실행하려면 상단 엔진 선택기에서 Wan 2.1, LTX-Video, Gemini Omni 또는 외부 AI 영상 API를 선택해 주세요.`,
          diagnostics: {
            executedEngine: target.name,
            providerTarget: "온디바이스 MediaPipe (합성 전용)",
            authMode: "이미지 → 영상 미지원",
            rawDetail:
              "Selected plugin is specialized for local video compositing (matting / face mask tracking) and does not run Image-to-Video generation.",
          },
        });
        return;
      }

      if (!conn.isConnected) {
        setVideoError({
          summary:
            conn.kind === "local-only"
              ? `${target.name}에 입력된 주소(${target.endpointUrl?.trim()})는 내 PC 로컬 전용 주소여서 클라우드 서버에서 접속할 수 없습니다. 원격 HTTPS URL(Cloudflare Tunnel·ngrok 또는 외부 클라우드 API)로 변경하거나 상단에서 다른 엔진을 선택해 주세요.`
              : `${target.name}에는 아직 외부 API 엔드포인트 URL이 입력되지 않았습니다. 메뉴 1에서 URL을 입력하거나 상단 엔진 선택기에서 다른 엔진을 선택해 주세요.`,
          diagnostics: {
            executedEngine: target.name,
            providerTarget: target.endpointUrl?.trim() || "미설정",
            authMode:
              conn.kind === "local-only"
                ? "로컬 루프백 주소 (클라우드 접속 불가)"
                : "외부 API URL 미설정",
            rawDetail: conn.detailKo,
          },
        });
        return;
      }

      if (logStatus === "switched") {
        setActivePluginId(target.id);
      }

      abortControllerRef.current?.abort();
      const controller = new AbortController();
      abortControllerRef.current = controller;

      setIsGeneratingVideo(true);
      setVideoError(null);
      setVideoProgress({
        stageLabel: `${target.name} 실제 AI 영상 생성 준비 중...`,
      });

      const jobLabel = `이미지 → 영상 (${request.images.length}장 · ${request.durationSec}초)`;

      try {
        let result: {
          videoUrl: string;
          mimeType: string;
          fileExtension: "mp4" | "webm";
          optimizedPrompt?: string;
          engineDetailLabel?: string;
        };

        if (conn.kind === "free-hf") {
          result = await generateFreeHfVideo({
            pluginId: target.id,
            pluginName: target.name,
            images: request.images,
            prompt: request.prompt,
            mode: request.mode,
            aspectRatio: request.aspectRatio,
            durationSec: request.durationSec,
            signal: controller.signal,
            onProgress: (prog) => setVideoProgress(prog),
          });
        } else if (conn.kind === "gemini-real") {
          result = await generateGeminiRealVideo({
            images: request.images,
            prompt: request.prompt,
            mode: request.mode,
            aspectRatio: request.aspectRatio,
            durationSec: request.durationSec,
            resolution: request.resolution,
            signal: controller.signal,
            onProgress: (prog) => setVideoProgress(prog),
          });
        } else {
          result = await generateExternalApiVideo({
            endpointUrl: target.endpointUrl?.trim() || "",
            pluginName: target.name,
            images: request.images,
            prompt: request.prompt,
            mode: request.mode,
            aspectRatio: request.aspectRatio,
            durationSec: request.durationSec,
            resolution: request.resolution,
            signal: controller.signal,
            onProgress: (prog) => setVideoProgress(prog),
          });
        }

        const spent = commitPluginExecution(
          target.id,
          request.multiplier,
          null,
          jobLabel,
          logStatus,
          switchedFromPluginName,
          true
        );

        const newClip: GeneratedVideoClip = {
          id: `clip-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
          videoUrl: result.videoUrl,
          mimeType: result.mimeType,
          fileExtension: result.fileExtension,
          prompt: request.prompt,
          optimizedPrompt: result.optimizedPrompt,
          pluginId: target.id,
          pluginName: target.name,
          engineSourceLabel: result.engineDetailLabel || conn.labelKo,
          aspectRatio: request.aspectRatio,
          durationSec: request.durationSec,
          resolution: request.resolution,
          mode: request.mode,
          imageCount: request.images.length,
          tokensSpent: spent,
          createdAt: Date.now(),
        };

        setGeneratedClips((prev) => [newClip, ...prev]);
        setActiveClipId(newClip.id);
        setToastMsg(
          `${target.name} 실제 AI 영상 생성 완료 (-${spent.toLocaleString()} 토큰)`
        );
      } catch (err) {
        if (err instanceof DOMException && err.name === "AbortError") {
          return;
        }
        if (err instanceof VideoApiError) {
          setVideoError({
            summary: err.message,
            diagnostics: err.diagnostics ?? {
              executedEngine: target.name,
              providerTarget: conn.labelKo,
              authMode: "실행 오류",
              rawDetail: err.message,
            },
          });
        } else {
          const message =
            err instanceof Error
              ? err.message
              : "실제 AI 영상 생성 중 알 수 없는 오류가 발생했습니다.";
          setVideoError({
            summary: message,
            diagnostics: {
              executedEngine: target.name,
              providerTarget: conn.labelKo,
              authMode: "네트워크/클라이언트 오류",
              rawDetail: message,
            },
          });
        }
      } finally {
        if (abortControllerRef.current === controller) {
          abortControllerRef.current = null;
        }
        setIsGeneratingVideo(false);
        setVideoProgress(null);
      }
    },
    [plugins, commitPluginExecution]
  );

  const handleRequestImageToVideo = useCallback(
    (request: VideoGenerationRequest) => {
      // Strictly respect the user's selected engine (NEVER silently revert to Wan 2.1)
      const chosen = activePlugin;
      if (!chosen) return;

      const conn = getPluginConnectionInfo(chosen);
      if (!conn.supportsImageToVideo || !conn.isConnected) {
        void executeImageToVideo(chosen.id, request, "completed");
        return;
      }

      const jobLabel = `이미지 → 영상 (${request.images.length}장 · ${request.durationSec}초)`;

      const guard = evaluateTokenGuard(
        chosen,
        plugins,
        request.multiplier,
        null,
        true
      );

      if (!guard.allowedWithoutPrompt) {
        setSwitchModal({
          kind: "image-to-video",
          currentPlugin: chosen,
          guardResult: guard,
          jobLabel,
          multiplier: request.multiplier,
          customCost: null,
          videoRequest: request,
        });
        return;
      }

      void executeImageToVideo(chosen.id, request, "completed");
    },
    [activePlugin, plugins, executeImageToVideo]
  );

  const handleCancelComposite = useCallback(() => {
    compositeAbortRef.current?.abort();
    compositeAbortRef.current = null;
    setIsCompositing(false);
    setCompositeProgress(null);
    setToastMsg("AI 영상 합성을 취소했습니다.");
  }, []);

  const executeVideoComposite = useCallback(
    async (
      pluginId: string,
      request: VideoCompositeRequest,
      logStatus: PluginRunLog["status"],
      switchedFromPluginName?: string
    ) => {
      const target = plugins.find((p) => p.id === pluginId);
      if (!target) return;

      const conn = getPluginConnectionInfo(target);
      if (!conn.isConnected) {
        setCompositeError(
          `${target.name}에는 아직 연결된 API가 없습니다. 무료 AI 합성 엔진으로 자동 전환해 주세요.`
        );
        return;
      }

      if (logStatus === "switched") {
        setActivePluginId(target.id);
      }

      compositeAbortRef.current?.abort();
      const controller = new AbortController();
      compositeAbortRef.current = controller;

      setIsCompositing(true);
      setCompositeError(null);
      setCompositeProgress({
        stageLabel: `${target.name}으로 ${getCompositeModeLabel(request.mode)} 준비 중...`,
        percent: 5,
      });

      const modeLabel = getCompositeModeLabel(request.mode);
      const jobLabel = `AI 영상 합성 · ${modeLabel}`;

      try {
        let resultUrl: string;
        let mimeType: string;
        let fileExtension: "webm" | "mp4";
        let width = request.sourceVideo.width;
        let height = request.sourceVideo.height;
        let durationSec = request.sourceVideo.durationSec;
        let optimizedPrompt: string | undefined;
        let engineDetailLabel = conn.labelKo;

        if (conn.kind === "external-api") {
          setCompositeProgress({
            stageLabel: "원본 영상 인코딩 및 외부 AI 합성 API 전송 준비 중...",
            percent: 12,
          });
          const videoBase64 = await fileToBase64(request.sourceVideo.file);
          const extResult = await generateExternalCompositeVideo({
            endpointUrl: target.endpointUrl?.trim() || "",
            pluginName: target.name,
            compositeMode: request.mode,
            sourceVideoBase64: videoBase64,
            sourceVideoMimeType: request.sourceVideo.mimeType,
            sourceKeyframe: {
              mimeType: request.sourceVideo.keyframeMimeType,
              base64Data: request.sourceVideo.keyframeBase64,
              fileName: request.sourceVideo.fileName,
            },
            referenceImage: request.compositeImage
              ? {
                  mimeType: request.compositeImage.aiMimeType,
                  base64Data: request.compositeImage.aiBase64Data,
                  fileName: request.compositeImage.fileName,
                }
              : null,
            prompt:
              request.mode === "ai-style-fusion"
                ? request.styleSettings.prompt.trim()
                : modeLabel,
            blendSettings:
              request.mode === "background-replace"
                ? ({ ...request.bgSettings } as Record<string, unknown>)
                : request.mode === "image-overlay"
                ? ({ ...request.overlaySettings } as Record<string, unknown>)
                : request.mode === "face-track-mask"
                ? ({ ...request.faceMaskSettings } as Record<string, unknown>)
                : ({ ...request.styleSettings } as Record<string, unknown>),
            signal: controller.signal,
            onProgress: (p) => setCompositeProgress(p),
          });
          resultUrl = extResult.videoUrl;
          mimeType = extResult.mimeType;
          fileExtension = extResult.fileExtension;
          optimizedPrompt = extResult.optimizedPrompt;
          engineDetailLabel = extResult.engineDetailLabel || conn.labelKo;
        } else if (request.mode === "face-track-mask") {
          const trackedResult = await renderFaceMaskTrackedVideo({
            sourceVideoUrl: request.sourceVideo.previewUrl,
            settings: request.faceMaskSettings,
            signal: controller.signal,
            onProgress: (p) => setCompositeProgress(p),
          });
          resultUrl = trackedResult.videoUrl;
          mimeType = trackedResult.mimeType;
          fileExtension = trackedResult.fileExtension;
          width = trackedResult.width;
          height = trackedResult.height;
          durationSec = trackedResult.durationSec;
          engineDetailLabel = trackedResult.engineDetailLabel;
        } else if (request.mode === "ai-style-fusion") {
          if (request.sourceVideo.sizeBytes > 35 * 1024 * 1024) {
            throw new Error(
              "AI 스타일 재합성(무료 GPU V2V)은 35MB 이하 영상 클립을 권장합니다. 더 짧은 클립을 업로드하거나 즉시 처리되는 AI 배경 교체 모드를 사용해 주세요."
            );
          }
          setCompositeProgress({
            stageLabel: "원본 영상 인코딩 및 무료 AI V2V 서버 전송 준비 중...",
            percent: 8,
          });
          const videoBase64 = await fileToBase64(request.sourceVideo.file);
          const aspectRatio: VideoAspectRatio =
            request.sourceVideo.height > request.sourceVideo.width
              ? "9:16"
              : "16:9";
          const v2vResult = await generateFreeHfCompositeV2V({
            sourceVideoBase64: videoBase64,
            sourceVideoMimeType: request.sourceVideo.mimeType,
            sourceKeyframe: {
              mimeType: request.sourceVideo.keyframeMimeType,
              base64Data: request.sourceVideo.keyframeBase64,
              fileName: request.sourceVideo.fileName,
            },
            referenceImage: request.compositeImage
              ? {
                  mimeType: request.compositeImage.aiMimeType,
                  base64Data: request.compositeImage.aiBase64Data,
                  fileName: request.compositeImage.fileName,
                }
              : null,
            prompt: request.styleSettings.prompt.trim(),
            aspectRatio,
            durationSec: request.styleSettings.durationSec,
            fusionStrength: request.styleSettings.fusionStrength,
            signal: controller.signal,
            onProgress: (p) => setCompositeProgress(p),
          });
          resultUrl = v2vResult.videoUrl;
          mimeType = v2vResult.mimeType;
          fileExtension = v2vResult.fileExtension;
          durationSec = request.styleSettings.durationSec;
          optimizedPrompt = v2vResult.optimizedPrompt;
          engineDetailLabel = v2vResult.engineDetailLabel || conn.labelKo;
        } else {
          if (!request.compositeImage) {
            throw new Error("합성에 사용할 이미지를 업로드해 주세요.");
          }
          const matteResult = await renderCompositeVideoWithAiMatting({
            sourceVideoUrl: request.sourceVideo.previewUrl,
            compositeImageUrl: request.compositeImage.previewUrl,
            mode: request.mode,
            bgSettings: request.bgSettings,
            overlaySettings: request.overlaySettings,
            signal: controller.signal,
            onProgress: (p) => setCompositeProgress(p),
          });
          resultUrl = matteResult.videoUrl;
          mimeType = matteResult.mimeType;
          fileExtension = matteResult.fileExtension;
          width = matteResult.width;
          height = matteResult.height;
          durationSec = matteResult.durationSec;
          engineDetailLabel = matteResult.engineDetailLabel;
        }

        const spent = commitPluginExecution(
          target.id,
          request.multiplier,
          null,
          jobLabel,
          logStatus,
          switchedFromPluginName,
          true
        );

        const newClip: CompositeVideoClip = {
          id: `comp-clip-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
          sourceVideoUrl: request.sourceVideo.previewUrl,
          resultVideoUrl: resultUrl,
          mimeType,
          fileExtension,
          mode: request.mode,
          modeLabel,
          pluginId: target.id,
          pluginName: target.name,
          engineSourceLabel: engineDetailLabel,
          sourceFileName: request.sourceVideo.fileName,
          imageFileName:
            request.mode === "face-track-mask"
              ? getFaceMaskPreset(request.faceMaskSettings.presetId).nameKo
              : request.compositeImage?.fileName || "",
          durationSec,
          width,
          height,
          prompt:
            request.mode === "ai-style-fusion"
              ? request.styleSettings.prompt.trim()
              : undefined,
          optimizedPrompt,
          tokensSpent: spent,
          createdAt: Date.now(),
        };

        setCompositeClips((prev) => [newClip, ...prev]);
        setActiveCompositeClipId(newClip.id);
        setToastMsg(
          `${modeLabel} 완료! 원본과 나란히 비교하고 다운로드할 수 있습니다 (-${spent.toLocaleString()} 토큰).`
        );
      } catch (err) {
        if (err instanceof DOMException && err.name === "AbortError") {
          return;
        }
        const message =
          err instanceof Error
            ? err.message
            : "AI 영상 합성 중 알 수 없는 오류가 발생했습니다.";
        setCompositeError(message);
      } finally {
        if (compositeAbortRef.current === controller) {
          compositeAbortRef.current = null;
        }
        setIsCompositing(false);
        setCompositeProgress(null);
      }
    },
    [plugins, commitPluginExecution]
  );

  const handleRequestVideoComposite = useCallback(
    (request: VideoCompositeRequest) => {
      const chosen = ensureUsableCompositePluginSelected(request.mode, true);
      if (!chosen) return;

      const jobLabel = `AI 영상 합성 · ${getCompositeModeLabel(request.mode)}`;
      const guard = evaluateTokenGuard(
        chosen,
        plugins,
        request.multiplier,
        null,
        true
      );

      if (!guard.allowedWithoutPrompt) {
        setSwitchModal({
          kind: "video-composite",
          currentPlugin: chosen,
          guardResult: guard,
          jobLabel,
          multiplier: request.multiplier,
          customCost: null,
          compositeRequest: request,
        });
        return;
      }

      void executeVideoComposite(chosen.id, request, "completed");
    },
    [ensureUsableCompositePluginSelected, plugins, executeVideoComposite]
  );

  const handleRunRoutingTest = useCallback(() => {
    if (!activePlugin) return;
    const preset =
      TEST_WORKLOAD_PRESETS.find((w) => w.id === workloadPresetId) ??
      TEST_WORKLOAD_PRESETS[0];
    const parsedCustom = customCostInput.trim()
      ? Number(customCostInput)
      : null;
    const validCustom =
      parsedCustom && Number.isFinite(parsedCustom) && parsedCustom > 0
        ? Math.round(parsedCustom)
        : null;

    const jobLabel = validCustom
      ? `직접 지정 (${validCustom.toLocaleString()} 토큰)`
      : `${preset.label} 테스트`;

    const guard = evaluateTokenGuard(
      activePlugin,
      plugins,
      preset.multiplier,
      validCustom
    );

    if (!guard.allowedWithoutPrompt) {
      setSwitchModal({
        kind: "routing-test",
        currentPlugin: activePlugin,
        guardResult: guard,
        jobLabel,
        multiplier: preset.multiplier,
        customCost: validCustom,
      });
      return;
    }

    commitPluginExecution(
      activePlugin.id,
      preset.multiplier,
      validCustom,
      jobLabel,
      "completed"
    );
  }, [
    activePlugin,
    workloadPresetId,
    customCostInput,
    plugins,
    commitPluginExecution,
  ]);

  const handleUpdatePlugin = useCallback(
    (pluginId: string, patch: Partial<AiPlugin>) => {
      setPlugins((prev) =>
        prev.map((p) => (p.id === pluginId ? { ...p, ...patch } : p))
      );
    },
    []
  );

  const handleAddPlugin = useCallback((plugin: AiPlugin) => {
    setPlugins((prev) => [plugin, ...prev]);
    setActivePluginId(plugin.id);
    setToastMsg(`${plugin.name} 플러그인이 등록되고 활성 엔진으로 선택되었습니다.`);
  }, []);

  const handleDeletePlugin = useCallback(
    (pluginId: string) => {
      setPlugins((prev) => {
        if (prev.length <= 1) return prev;
        const next = prev.filter((p) => p.id !== pluginId);
        if (activePluginId === pluginId) {
          setActivePluginId(pickBestUsablePluginId(next));
        }
        return next;
      });
      setToastMsg("플러그인을 삭제했습니다.");
    },
    [activePluginId]
  );

  const handleResetSingleUsage = useCallback((pluginId: string) => {
    setPlugins((prev) =>
      prev.map((p) => (p.id === pluginId ? { ...p, usedTokens: 0 } : p))
    );
    setToastMsg("플러그인 토큰 사용량을 0으로 리셋했습니다.");
  }, []);

  const handleResetFreeQuotas = useCallback(() => {
    setPlugins((prev) =>
      prev.map((p) => (p.tier === "free" ? { ...p, usedTokens: 0 } : p))
    );
    setToastMsg("모든 무료 풀 플러그인의 사용량을 초기화했습니다.");
  }, []);

  const handleRestoreDefaults = useCallback(() => {
    setPlugins(DEFAULT_AI_PLUGINS);
    setActivePluginId(pickBestUsablePluginId(DEFAULT_AI_PLUGINS));
    setToastMsg("실제 연동된 핵심 AI 엔진 4종 기본 설정으로 복원했습니다.");
  }, []);

  return (
    <div id="top" className="flex min-h-screen bg-[#09090B] text-zinc-100">
      {/* Left Fixed Navigation Sidebar */}
      <Sidebar
        activeMenu={activeMenu}
        mobileOpen={mobileMenuOpen}
        onSelectMenu={handleSelectMenu}
        onCloseMobile={() => setMobileMenuOpen(false)}
      />

      {/* Right Workspace Column */}
      <div className="flex min-w-0 flex-1 flex-col">
        <ContextHeader
          activeMenu={activeMenu}
          onOpenMobileMenu={() => setMobileMenuOpen(true)}
          onOpenAddPlugin={() => {
            setActiveMenu("plugins");
            setShowAddForm(true);
            requestAnimationFrame(() => {
              document
                .getElementById("plugins-section")
                ?.scrollIntoView({ behavior: "smooth" });
            });
          }}
        />

        <main className="mx-auto w-full max-w-[1360px] flex-1 px-5 py-6 sm:px-6">
          {activeMenu === "plugins" ? (
            <div className="space-y-6">
              {/* Page Heading */}
              <header className="border-b border-white/[0.08] pb-5">
                <h1 className="font-display text-2xl font-semibold tracking-tight text-zinc-100">
                  AI 생성 플러그인 및 토큰 가드
                </h1>
                <p className="mt-1 text-sm text-zinc-400">
                  무료 오픈소스 AI 영상 생성(Wan 2.1 · LTX-Video) 및 온디바이스 AI 매팅 합성 엔진이 기본 자동 연결되어 있으며, 토큰 한도 설정 및 외부 API 연동을 관리할 수 있습니다.
                </p>
              </header>

              {/* 4-Column Flat KPI Summary Strip */}
              <section
                aria-label="토큰 예산 요약"
                className="grid grid-cols-2 gap-4 md:grid-cols-4"
              >
                <div className="rounded-xl border border-white/[0.08] bg-[#121216] p-4">
                  <div className="text-xs text-zinc-400">활성 AI 플러그인</div>
                  <div className="mt-1.5 font-mono-tabular text-2xl font-semibold text-zinc-100">
                    {kpi.enabledCount}{" "}
                    <span className="text-sm font-normal text-zinc-500">
                      / {plugins.length}개
                    </span>
                  </div>
                </div>

                <div className="rounded-xl border border-white/[0.08] bg-[#121216] p-4">
                  <div className="text-xs text-zinc-400">무료 풀 잔여 토큰</div>
                  <div className="mt-1.5 font-mono-tabular text-2xl font-semibold text-emerald-400">
                    {kpi.freeRemaining.toLocaleString()}
                  </div>
                </div>

                <div className="rounded-xl border border-white/[0.08] bg-[#121216] p-4">
                  <div className="text-xs text-zinc-400">
                    유료 플랜 잔여 토큰
                  </div>
                  <div className="mt-1.5 font-mono-tabular text-2xl font-semibold text-amber-400">
                    {kpi.paidRemaining.toLocaleString()}
                  </div>
                </div>

                <div className="rounded-xl border border-white/[0.08] bg-[#121216] p-4">
                  <div className="text-xs text-zinc-400">임계치 임박 · 소진</div>
                  <div className="mt-1.5 font-mono-tabular text-2xl font-semibold">
                    <span
                      className={
                        kpi.alertCount > 0
                          ? "text-amber-400"
                          : "text-emerald-400"
                      }
                    >
                      {kpi.alertCount}개
                    </span>
                  </div>
                </div>
              </section>

              {/* Main 2-Column Workspace: Plugin Registry + Routing Test Panel */}
              <div className="grid grid-cols-1 gap-6 xl:grid-cols-[minmax(0,1fr)_360px]">
                <PluginRegistry
                  plugins={plugins}
                  selectedTestPluginId={activePlugin?.id ?? ""}
                  showAddForm={showAddForm}
                  onToggleAddForm={setShowAddForm}
                  onSelectForTest={setActivePluginId}
                  onUpdatePlugin={handleUpdatePlugin}
                  onAddPlugin={handleAddPlugin}
                  onDeletePlugin={handleDeletePlugin}
                  onResetSingleUsage={handleResetSingleUsage}
                  onResetFreeQuotas={handleResetFreeQuotas}
                  onRestoreDefaults={handleRestoreDefaults}
                  onOpenImageToVideo={(pluginId) => {
                    // Always preserve the chosen engine without silently reverting
                    setActivePluginId(pluginId);
                    setVideoError(null);
                    setActiveMenu("video-image-to-video");
                  }}
                  onOpenVideoComposite={(pluginId) => {
                    setActivePluginId(pluginId);
                    setCompositeError(null);
                    setActiveMenu("video-composite");
                  }}
                />

                {activePlugin && (
                  <RoutingTestPanel
                    plugins={plugins}
                    selectedPlugin={activePlugin}
                    workloadPresetId={workloadPresetId}
                    customCostInput={customCostInput}
                    onSelectPlugin={setActivePluginId}
                    onSelectWorkload={setWorkloadPresetId}
                    onChangeCustomCost={setCustomCostInput}
                    onRunRoutingTest={handleRunRoutingTest}
                  />
                )}
              </div>

              {/* Bottom Usage & Switch Ledger */}
              <UsageLogTable
                logs={logs}
                onClearLogs={() => {
                  setLogs([]);
                  setToastMsg("사용 이력을 모두 비웠습니다.");
                }}
              />
            </div>
          ) : activeMenu === "video-image-to-video" && activePlugin ? (
            <ImageToVideoWorkspace
              plugins={plugins}
              activePlugin={activePlugin}
              independentAlternatives={independentAlternatives}
              serverHealth={serverHealth}
              images={uploadedImages}
              prompt={videoPrompt}
              mode={imageMode}
              aspectRatio={aspectRatio}
              durationSec={durationSec}
              resolution={resolution}
              isGenerating={isGeneratingVideo}
              progress={videoProgress}
              errorInfo={videoError}
              clips={generatedClips}
              activeClipId={activeClipId}
              onSelectEngine={handleSelectVideoEngine}
              onChangeImages={setUploadedImages}
              onChangePrompt={setVideoPrompt}
              onChangeMode={setImageMode}
              onChangeAspectRatio={setAspectRatio}
              onChangeDurationSec={setDurationSec}
              onChangeResolution={setResolution}
              onSelectClip={setActiveClipId}
              onGoToEngineSelect={() => setActiveMenu("plugins")}
              onSwitchToPluginAndRetry={(nextPluginId, req) => {
                const prevName = activePlugin.name;
                setActivePluginId(nextPluginId);
                setVideoError(null);
                void executeImageToVideo(nextPluginId, req, "switched", prevName);
              }}
              onRequestGenerate={handleRequestImageToVideo}
              onCancelGenerate={handleCancelVideoGeneration}
              onNotify={setToastMsg}
            />
          ) : activeMenu === "video-composite" && activePlugin ? (
            <VideoCompositeWorkspace
              activePlugin={activePlugin}
              mode={compositeMode}
              sourceVideo={compositeSourceVideo}
              compositeImage={compositeImage}
              bgSettings={bgSettings}
              overlaySettings={overlaySettings}
              faceMaskSettings={faceMaskSettings}
              styleSettings={styleSettings}
              isCompositing={isCompositing}
              progress={compositeProgress}
              errorMsg={compositeError}
              clips={compositeClips}
              activeClipId={activeCompositeClipId}
              onChangeMode={handleChangeCompositeMode}
              onChangeSourceVideo={setCompositeSourceVideo}
              onChangeCompositeImage={setCompositeImage}
              onChangeBgSettings={setBgSettings}
              onChangeOverlaySettings={setOverlaySettings}
              onChangeFaceMaskSettings={setFaceMaskSettings}
              onChangeStyleSettings={setStyleSettings}
              onSelectClip={(id) => setActiveCompositeClipId(id || null)}
              onGoToEngineSelect={() => setActiveMenu("plugins")}
              onAutoConnectCompositeEngine={(m) => {
                ensureUsableCompositePluginSelected(m, true);
              }}
              onRequestComposite={handleRequestVideoComposite}
              onCancelComposite={handleCancelComposite}
              onNotify={setToastMsg}
            />
          ) : (
            <VideoCreatePlaceholder
              subMenuId={activeMenu}
              onGoToPlugins={() => setActiveMenu("plugins")}
            />
          )}
        </main>
      </div>

      {/* Failover / Switch Plugin Modal */}
      {switchModal && (
        <SwitchPluginModal
          isOpen={true}
          currentPlugin={switchModal.currentPlugin}
          guardResult={switchModal.guardResult}
          jobLabel={switchModal.jobLabel}
          onClose={() => setSwitchModal(null)}
          onSelectAlternative={(nextPluginId) => {
            const snap = switchModal;
            setSwitchModal(null);
            if (snap.kind === "image-to-video" && snap.videoRequest) {
              void executeImageToVideo(
                nextPluginId,
                snap.videoRequest,
                "switched",
                snap.currentPlugin.name
              );
              return;
            }
            if (snap.kind === "video-composite" && snap.compositeRequest) {
              void executeVideoComposite(
                nextPluginId,
                snap.compositeRequest,
                "switched",
                snap.currentPlugin.name
              );
              return;
            }
            commitPluginExecution(
              nextPluginId,
              snap.multiplier,
              snap.customCost,
              snap.jobLabel,
              "switched",
              snap.currentPlugin.name
            );
          }}
          onProceedAnyway={() => {
            const snap = switchModal;
            setSwitchModal(null);
            if (snap.kind === "image-to-video" && snap.videoRequest) {
              void executeImageToVideo(
                snap.currentPlugin.id,
                snap.videoRequest,
                "forced"
              );
              return;
            }
            if (snap.kind === "video-composite" && snap.compositeRequest) {
              void executeVideoComposite(
                snap.currentPlugin.id,
                snap.compositeRequest,
                "forced"
              );
              return;
            }
            commitPluginExecution(
              snap.currentPlugin.id,
              snap.multiplier,
              snap.customCost,
              snap.jobLabel,
              "forced"
            );
          }}
        />
      )}

      {/* Subtle Toast */}
      {toastMsg && (
        <div
          role="status"
          className="fixed right-5 bottom-5 z-40 rounded-lg border border-amber-500/35 bg-[#18181D] px-4 py-3 text-xs font-medium text-zinc-100 shadow-2xl"
        >
          {toastMsg}
        </div>
      )}
    </div>
  );
}
