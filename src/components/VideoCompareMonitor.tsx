import { useEffect, useRef, useState } from "react";
import {
  Columns2,
  Download,
  Maximize2,
  Pause,
  Play,
  RotateCcw,
  Volume2,
  VolumeX,
} from "lucide-react";
import type { CompositeVideoClip } from "../types/composite";

interface VideoCompareMonitorProps {
  clip: CompositeVideoClip;
}

function formatClock(sec: number): string {
  if (!Number.isFinite(sec) || sec < 0) return "0:00.0";
  const m = Math.floor(sec / 60);
  const s = (sec % 60).toFixed(1).padStart(4, "0");
  return `${m}:${s}`;
}

export function VideoCompareMonitor({ clip }: VideoCompareMonitorProps) {
  const [viewLayout, setViewLayout] = useState<"side-by-side" | "result-only">(
    "side-by-side"
  );
  const [isPlaying, setIsPlaying] = useState(false);
  const [isMuted, setIsMuted] = useState(true);
  const [currentTime, setCurrentTime] = useState(0);
  const [duration, setDuration] = useState(clip.durationSec || 4);

  const origRef = useRef<HTMLVideoElement | null>(null);
  const resultRef = useRef<HTMLVideoElement | null>(null);

  useEffect(() => {
    setIsPlaying(false);
    setCurrentTime(0);
    setDuration(clip.durationSec || 4);
  }, [clip.id, clip.durationSec]);

  useEffect(() => {
    const resVid = resultRef.current;
    const origVid = origRef.current;
    if (!resVid) return;

    const handleTimeUpdate = () => {
      setCurrentTime(resVid.currentTime);
      if (
        origVid &&
        viewLayout === "side-by-side" &&
        Math.abs(origVid.currentTime - resVid.currentTime) > 0.25
      ) {
        try {
          origVid.currentTime = Math.min(
            origVid.duration || resVid.currentTime,
            resVid.currentTime
          );
        } catch {
          // ignore seek error while loading
        }
      }
    };

    const handleLoadedMeta = () => {
      if (Number.isFinite(resVid.duration) && resVid.duration > 0) {
        setDuration(resVid.duration);
      }
    };

    const handlePlay = () => setIsPlaying(true);
    const handlePause = () => setIsPlaying(false);

    resVid.addEventListener("timeupdate", handleTimeUpdate);
    resVid.addEventListener("loadedmetadata", handleLoadedMeta);
    resVid.addEventListener("play", handlePlay);
    resVid.addEventListener("pause", handlePause);

    return () => {
      resVid.removeEventListener("timeupdate", handleTimeUpdate);
      resVid.removeEventListener("loadedmetadata", handleLoadedMeta);
      resVid.removeEventListener("play", handlePlay);
      resVid.removeEventListener("pause", handlePause);
    };
  }, [clip.id, viewLayout]);

  function togglePlayBoth() {
    const resVid = resultRef.current;
    const origVid = origRef.current;
    if (!resVid) return;

    if (resVid.paused) {
      if (origVid && viewLayout === "side-by-side") {
        origVid.currentTime = Math.min(
          origVid.duration || resVid.currentTime,
          resVid.currentTime
        );
        void origVid.play().catch(() => {});
      }
      void resVid.play().catch(() => {});
      setIsPlaying(true);
    } else {
      resVid.pause();
      origVid?.pause();
      setIsPlaying(false);
    }
  }

  function handleRestart() {
    const resVid = resultRef.current;
    const origVid = origRef.current;
    if (resVid) resVid.currentTime = 0;
    if (origVid) origVid.currentTime = 0;
    setCurrentTime(0);
    if (isPlaying) {
      if (origVid && viewLayout === "side-by-side") {
        void origVid.play().catch(() => {});
      }
      void resVid?.play().catch(() => {});
    }
  }

  function handleSeek(nextSec: number) {
    setCurrentTime(nextSec);
    const resVid = resultRef.current;
    const origVid = origRef.current;
    if (resVid) resVid.currentTime = nextSec;
    if (origVid) {
      origVid.currentTime = Math.min(origVid.duration || nextSec, nextSec);
    }
  }

  function toggleMute() {
    const next = !isMuted;
    setIsMuted(next);
    if (resultRef.current) resultRef.current.muted = next;
  }

  return (
    <div className="space-y-4">
      {/* Top Action Bar: View Toggle + Download */}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-1 rounded-lg border border-white/[0.08] bg-[#09090B] p-1">
          <button
            type="button"
            onClick={() => setViewLayout("side-by-side")}
            className={`inline-flex items-center gap-1.5 rounded-md px-2.5 py-1 text-xs font-medium whitespace-nowrap transition-colors cursor-pointer ${
              viewLayout === "side-by-side"
                ? "bg-[#22222A] text-zinc-100"
                : "text-zinc-400 hover:text-zinc-200"
            }`}
          >
            <Columns2 className="h-3.5 w-3.5" />
            원본 vs 합성 비교
          </button>
          <button
            type="button"
            onClick={() => setViewLayout("result-only")}
            className={`inline-flex items-center gap-1.5 rounded-md px-2.5 py-1 text-xs font-medium whitespace-nowrap transition-colors cursor-pointer ${
              viewLayout === "result-only"
                ? "bg-[#22222A] text-zinc-100"
                : "text-zinc-400 hover:text-zinc-200"
            }`}
          >
            <Maximize2 className="h-3.5 w-3.5" />
            합성 결과 단독
          </button>
        </div>

        <a
          href={clip.resultVideoUrl}
          download={`kinomesh-composite-${clip.id}.${clip.fileExtension}`}
          className="inline-flex items-center gap-1.5 rounded-lg bg-amber-500 px-3.5 py-1.5 text-xs font-semibold text-zinc-950 hover:bg-amber-400 transition-colors whitespace-nowrap shrink-0"
        >
          <Download className="h-3.5 w-3.5" />
          합성 영상 다운로드
        </a>
      </div>

      {/* Video Stage */}
      {viewLayout === "side-by-side" ? (
        <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
          <div className="overflow-hidden rounded-lg border border-white/[0.08] bg-[#09090B]">
            <div className="flex items-center justify-between border-b border-white/[0.06] px-3 py-1.5 text-[11px] text-zinc-400">
              <span className="font-medium text-zinc-300">원본 영상</span>
              <span className="truncate max-w-[140px]">{clip.sourceFileName}</span>
            </div>
            <div className="aspect-video w-full bg-black">
              <video
                ref={origRef}
                key={`orig-${clip.id}`}
                src={clip.sourceVideoUrl}
                muted
                loop
                playsInline
                className="h-full w-full object-contain"
              />
            </div>
          </div>

          <div className="overflow-hidden rounded-lg border border-amber-500/35 bg-[#09090B]">
            <div className="flex items-center justify-between border-b border-white/[0.06] px-3 py-1.5 text-[11px] text-zinc-400">
              <span className="font-semibold text-amber-400">AI 합성 결과</span>
              <span className="truncate max-w-[140px]">{clip.modeLabel}</span>
            </div>
            <div className="aspect-video w-full bg-black">
              <video
                ref={resultRef}
                key={`res-${clip.id}`}
                src={clip.resultVideoUrl}
                muted={isMuted}
                loop
                playsInline
                className="h-full w-full object-contain"
              />
            </div>
          </div>
        </div>
      ) : (
        <div className="overflow-hidden rounded-lg border border-amber-500/35 bg-[#09090B]">
          <div className="aspect-video w-full bg-black">
            <video
              ref={resultRef}
              key={`res-solo-${clip.id}`}
              src={clip.resultVideoUrl}
              muted={isMuted}
              controls
              loop
              playsInline
              className="h-full w-full object-contain"
            />
          </div>
        </div>
      )}

      {/* Synchronized Transport Controls */}
      <div className="flex flex-wrap items-center gap-3 rounded-lg border border-white/[0.08] bg-[#09090B] px-3.5 py-2.5">
        <button
          type="button"
          onClick={togglePlayBoth}
          className="inline-flex items-center gap-1.5 rounded-md bg-[#22222A] px-3 py-1.5 text-xs font-medium text-zinc-100 hover:bg-[#2C2C36] whitespace-nowrap cursor-pointer"
        >
          {isPlaying ? (
            <>
              <Pause className="h-3.5 w-3.5" />
              일시정지
            </>
          ) : (
            <>
              <Play className="h-3.5 w-3.5" />
              동기화 재생
            </>
          )}
        </button>

        <button
          type="button"
          onClick={handleRestart}
          title="처음부터 재생"
          className="flex h-8 w-8 items-center justify-center rounded-md border border-white/[0.1] text-zinc-300 hover:bg-white/[0.05] cursor-pointer"
        >
          <RotateCcw className="h-3.5 w-3.5" />
        </button>

        <button
          type="button"
          onClick={toggleMute}
          title={isMuted ? "음소거 해제" : "음소거"}
          className="flex h-8 w-8 items-center justify-center rounded-md border border-white/[0.1] text-zinc-300 hover:bg-white/[0.05] cursor-pointer"
        >
          {isMuted ? (
            <VolumeX className="h-3.5 w-3.5 text-zinc-500" />
          ) : (
            <Volume2 className="h-3.5 w-3.5 text-amber-400" />
          )}
        </button>

        <input
          type="range"
          min={0}
          max={Math.max(0.1, duration)}
          step={0.05}
          value={Math.min(currentTime, duration)}
          onChange={(e) => handleSeek(Number(e.target.value))}
          aria-label="동기화 재생 타임라인"
          className="h-1.5 flex-1 accent-amber-500 cursor-pointer"
        />

        <span className="font-mono-tabular text-xs text-zinc-400 whitespace-nowrap">
          {formatClock(currentTime)} / {formatClock(duration)}
        </span>
      </div>

      {/* Unboxed Metadata */}
      <div className="space-y-1.5 border-t border-white/[0.06] pt-3">
        <div className="flex flex-wrap items-center gap-2 text-xs text-zinc-400">
          <span className="font-medium text-zinc-200">{clip.pluginName}</span>
          <span className="text-zinc-600">·</span>
          <span>{clip.engineSourceLabel}</span>
          <span className="text-zinc-600">·</span>
          <span className="font-mono-tabular">
            {clip.width}×{clip.height}
          </span>
          <span className="text-zinc-600">·</span>
          <span className="font-mono-tabular">{clip.durationSec}초</span>
          <span className="text-zinc-600">·</span>
          <span className="font-mono-tabular text-amber-400">
            -{clip.tokensSpent.toLocaleString()} 토큰
          </span>
        </div>

        {clip.prompt && (
          <p className="text-xs leading-relaxed text-zinc-300">
            합성 프롬프트: {clip.prompt}
          </p>
        )}
        {clip.optimizedPrompt && clip.optimizedPrompt !== clip.prompt && (
          <p className="text-xs leading-relaxed text-zinc-400">
            AI 최적화 영어 프롬프트: {clip.optimizedPrompt}
          </p>
        )}
      </div>
    </div>
  );
}
