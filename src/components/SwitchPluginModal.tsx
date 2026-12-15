import { AlertTriangle, ArrowRightLeft, Check, X } from "lucide-react";
import { getUsagePct } from "../lib/tokenGuard";
import type { AiPlugin, TokenGuardResult } from "../types/plugin";

interface SwitchPluginModalProps {
  isOpen: boolean;
  currentPlugin: AiPlugin;
  guardResult: TokenGuardResult;
  jobLabel: string;
  onClose: () => void;
  onSelectAlternative: (pluginId: string) => void;
  onProceedAnyway: () => void;
}

export function SwitchPluginModal({
  isOpen,
  currentPlugin,
  guardResult,
  jobLabel,
  onClose,
  onSelectAlternative,
  onProceedAnyway,
}: SwitchPluginModalProps) {
  if (!isOpen) return null;

  const isHardBlocked =
    guardResult.reason === "insufficient" || guardResult.reason === "disabled";
  const currentPct = getUsagePct(currentPlugin);

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4 backdrop-blur-sm"
      role="dialog"
      aria-modal="true"
      aria-labelledby="switch-plugin-modal-title"
    >
      <div className="w-full max-w-2xl rounded-xl border border-white/[0.1] bg-[#121216] shadow-2xl">
        {/* Header */}
        <div className="flex items-start justify-between gap-4 border-b border-white/[0.08] px-6 py-5">
          <div className="flex items-start gap-3">
            <div className="mt-0.5 flex h-9 w-9 shrink-0 items-center justify-center rounded-lg bg-amber-500/15 text-amber-400">
              <AlertTriangle className="h-5 w-5" />
            </div>
            <div>
              <h2
                id="switch-plugin-modal-title"
                className="font-display text-lg font-semibold text-zinc-100"
              >
                {guardResult.reason === "insufficient"
                  ? "토큰 잔량 부족 — 대체 AI 플러그인을 선택하세요"
                  : guardResult.reason === "disabled"
                  ? "비활성 플러그인 — 대체 AI 플러그인 선택"
                  : "토큰 한도 임박 경고 — 대체 AI 플러그인 전환 권장"}
              </h2>
              <p className="mt-1 text-xs text-zinc-400">
                요청 작업: <span className="text-zinc-200">{jobLabel}</span>
              </p>
            </div>
          </div>

          <button
            type="button"
            onClick={onClose}
            aria-label="닫기"
            className="flex h-9 w-9 items-center justify-center rounded-lg text-zinc-400 hover:bg-white/[0.06] hover:text-zinc-100 transition-colors cursor-pointer"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        {/* Body */}
        <div className="max-h-[70vh] space-y-5 overflow-y-auto px-6 py-5">
          {/* Current Plugin Status */}
          <div className="rounded-lg border border-white/[0.08] bg-[#18181D] p-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <div className="text-xs text-zinc-400">현재 선택된 플러그인</div>
                <div className="mt-0.5 flex items-center gap-2 text-sm font-semibold text-zinc-100">
                  <span>{currentPlugin.name}</span>
                  <span className="text-zinc-600">·</span>
                  <span
                    className={`text-xs font-medium ${
                      currentPlugin.tier === "free"
                        ? "text-emerald-400"
                        : "text-amber-400"
                    }`}
                  >
                    {currentPlugin.tier === "free" ? "무료 풀" : "유료 플랜"}
                  </span>
                </div>
              </div>

              <div className="text-right font-mono-tabular">
                <div className="text-xs text-zinc-400">예상 소모 / 잔여 토큰</div>
                <div className="mt-0.5 text-sm font-semibold text-amber-400">
                  {guardResult.estimatedCost.toLocaleString()} /{" "}
                  {guardResult.remainingBefore.toLocaleString()}
                </div>
              </div>
            </div>

            <div className="mt-3">
              <div className="flex items-center justify-between text-xs font-mono-tabular text-zinc-400">
                <span>
                  현재 {currentPct}% (임계치 {currentPlugin.warningThresholdPct}%)
                </span>
                <span
                  className={
                    guardResult.projectedUsagePct > 100
                      ? "font-medium text-rose-400"
                      : "font-medium text-amber-400"
                  }
                >
                  실행 시 {guardResult.projectedUsagePct}% 도달
                </span>
              </div>
              <div className="relative mt-1.5 h-2 w-full overflow-hidden rounded-full bg-zinc-800">
                <div
                  className={`h-full transition-all ${
                    guardResult.projectedUsagePct > 100
                      ? "bg-rose-500"
                      : "bg-amber-500"
                  }`}
                  style={{ width: `${Math.min(100, guardResult.projectedUsagePct)}%` }}
                />
                <div
                  aria-hidden="true"
                  className="absolute top-0 bottom-0 w-[2px] bg-zinc-200/80"
                  style={{ left: `${currentPlugin.warningThresholdPct}%` }}
                />
              </div>
            </div>
          </div>

          {/* Alternatives */}
          <div>
            <div className="mb-3 flex items-center justify-between">
              <h3 className="text-sm font-semibold text-zinc-200">
                전환 가능한 대체 플러그인 ({guardResult.alternatives.length}개)
              </h3>
              <span className="text-xs text-zinc-400">
                여유 한도 · 무료 우선 · 최저 단가 순
              </span>
            </div>

            {guardResult.alternatives.length === 0 ? (
              <div className="rounded-lg border border-white/[0.08] bg-[#18181D] p-5 text-center text-sm text-zinc-400">
                잔여 토큰이 충분한 대체 플러그인이 없습니다. 플러그인 한도를 늘리거나 무료 풀을 리셋해 주세요.
              </div>
            ) : (
              <div className="divide-y divide-white/[0.06] rounded-lg border border-white/[0.08] bg-[#18181D]">
                {guardResult.alternatives.map((alt, idx) => (
                  <div
                    key={alt.plugin.id}
                    className="flex flex-col gap-3 p-4 sm:flex-row sm:items-center sm:justify-between hover:bg-white/[0.02] transition-colors"
                  >
                    <div className="min-w-0">
                      <div className="flex flex-wrap items-center gap-2 text-sm font-semibold text-zinc-100">
                        <span>{alt.plugin.name}</span>
                        <span className="text-zinc-600">·</span>
                        <span
                          className={`text-xs font-medium ${
                            alt.plugin.tier === "free"
                              ? "text-emerald-400"
                              : "text-amber-400"
                          }`}
                        >
                          {alt.plugin.tier === "free" ? "무료 풀" : "유료 플랜"}
                        </span>
                        <span className="text-zinc-600">·</span>
                        <span className="text-xs font-normal text-zinc-400">
                          {alt.recommendationLabel}
                        </span>
                      </div>
                      <div className="mt-1 flex flex-wrap items-center gap-2 text-xs font-mono-tabular text-zinc-400">
                        <span>예상 {alt.estimatedCost.toLocaleString()} 토큰</span>
                        <span aria-hidden="true">·</span>
                        <span>
                          실행 후 잔여 {alt.remainingAfter.toLocaleString()} ({alt.projectedUsagePct}%)
                        </span>
                      </div>
                    </div>

                    <button
                      type="button"
                      onClick={() => onSelectAlternative(alt.plugin.id)}
                      className={`inline-flex items-center justify-center gap-1.5 rounded-lg px-4 py-2 text-xs font-semibold whitespace-nowrap shrink-0 transition-colors cursor-pointer ${
                        idx === 0
                          ? "bg-amber-500 text-zinc-950 hover:bg-amber-400"
                          : "bg-zinc-100 text-zinc-950 hover:bg-white"
                      }`}
                    >
                      <ArrowRightLeft className="h-3.5 w-3.5" />
                      이 툴로 전환 실행
                    </button>
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>

        {/* Footer */}
        <div className="flex flex-wrap items-center justify-end gap-2.5 border-t border-white/[0.08] px-6 py-4">
          <button
            type="button"
            onClick={onClose}
            className="rounded-lg border border-white/[0.12] px-4 py-2 text-xs font-medium text-zinc-300 hover:bg-white/[0.05] transition-colors whitespace-nowrap cursor-pointer"
          >
            취소
          </button>
          {!isHardBlocked && (
            <button
              type="button"
              onClick={onProceedAnyway}
              className="inline-flex items-center gap-1.5 rounded-lg bg-zinc-800 px-4 py-2 text-xs font-semibold text-zinc-100 hover:bg-zinc-700 transition-colors whitespace-nowrap cursor-pointer"
            >
              <Check className="h-3.5 w-3.5" />
              현재 플러그인으로 강제 진행
            </button>
          )}
        </div>
      </div>
    </div>
  );
}
