import { AlertTriangle, CheckCircle2, Play, ShieldAlert } from "lucide-react";
import { TEST_WORKLOAD_PRESETS } from "../data/defaultPlugins";
import { evaluateTokenGuard, getUsagePct } from "../lib/tokenGuard";
import type { AiPlugin } from "../types/plugin";

interface RoutingTestPanelProps {
  plugins: AiPlugin[];
  selectedPlugin: AiPlugin;
  workloadPresetId: string;
  customCostInput: string;
  onSelectPlugin: (pluginId: string) => void;
  onSelectWorkload: (presetId: string) => void;
  onChangeCustomCost: (value: string) => void;
  onRunRoutingTest: () => void;
}

export function RoutingTestPanel({
  plugins,
  selectedPlugin,
  workloadPresetId,
  customCostInput,
  onSelectPlugin,
  onSelectWorkload,
  onChangeCustomCost,
  onRunRoutingTest,
}: RoutingTestPanelProps) {
  const preset =
    TEST_WORKLOAD_PRESETS.find((w) => w.id === workloadPresetId) ??
    TEST_WORKLOAD_PRESETS[0];
  const parsedCustomCost = customCostInput.trim() ? Number(customCostInput) : null;
  const validCustomCost =
    parsedCustomCost && Number.isFinite(parsedCustomCost) && parsedCustomCost > 0
      ? parsedCustomCost
      : null;

  const previewGuard = evaluateTokenGuard(
    selectedPlugin,
    plugins,
    preset.multiplier,
    validCustomCost
  );
  const currentPct = getUsagePct(selectedPlugin);

  return (
    <aside
      id="routing-test-section"
      className="h-fit rounded-xl border border-white/[0.08] bg-[#121216] p-5 xl:sticky xl:top-20"
    >
      <div>
        <h2 className="font-display text-base font-semibold text-zinc-100">
          토큰 가드 & 대체 툴 전환 테스트
        </h2>
        <p className="mt-1 text-xs leading-relaxed text-zinc-400">
          플러그인과 작업 크기를 고른 뒤 실행해 보세요. 한도 임박 또는 잔량 부족 조건에 걸리면 대체 플러그인 선택 창이 자동으로 열립니다.
        </p>
      </div>

      {/* Plugin Select */}
      <div className="mt-4">
        <label
          htmlFor="test-plugin-select"
          className="mb-1.5 block text-xs font-medium text-zinc-400"
        >
          테스트할 AI 플러그인
        </label>
        <select
          id="test-plugin-select"
          value={selectedPlugin.id}
          onChange={(e) => onSelectPlugin(e.target.value)}
          className="w-full rounded-lg border border-white/[0.1] bg-[#18181D] px-3 py-2.5 text-sm font-medium text-zinc-100 focus:border-amber-500 focus:outline-none"
        >
          {plugins.map((p) => {
            const rem = Math.max(0, p.quotaLimit - p.usedTokens);
            return (
              <option key={p.id} value={p.id}>
                [{p.tier === "free" ? "무료" : "유료"}] {p.name} — 잔여 {rem.toLocaleString()}
                {!p.enabled ? " (비활성)" : ""}
              </option>
            );
          })}
        </select>
      </div>

      {/* Workload Preset */}
      <div className="mt-4">
        <div className="mb-1.5 text-xs font-medium text-zinc-400">
          가상 영상 생성 작업 규모
        </div>
        <div className="grid grid-cols-3 gap-1.5">
          {TEST_WORKLOAD_PRESETS.map((item) => {
            const active = item.id === workloadPresetId && !validCustomCost;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => {
                  onChangeCustomCost("");
                  onSelectWorkload(item.id);
                }}
                className={`rounded-lg border px-2.5 py-2 text-left transition-colors cursor-pointer ${
                  active
                    ? "border-amber-500 bg-amber-500/10 text-zinc-100"
                    : "border-white/[0.08] bg-[#18181D] text-zinc-400 hover:text-zinc-200"
                }`}
              >
                <div className="text-xs font-semibold">{item.label}</div>
                <div className="mt-0.5 text-[10px] font-mono-tabular text-zinc-400">
                  ×{item.multiplier.toFixed(1)}
                </div>
              </button>
            );
          })}
        </div>
      </div>

      {/* Optional Direct Token Override */}
      <div className="mt-3.5">
        <label
          htmlFor="custom-token-cost"
          className="mb-1 block text-xs text-zinc-400"
        >
          소모 토큰 직접 입력 (선택 · 비우면 규모 배율 적용)
        </label>
        <input
          id="custom-token-cost"
          type="number"
          min={1}
          value={customCostInput}
          onChange={(e) => onChangeCustomCost(e.target.value)}
          placeholder={`자동 계산: ${previewGuard.estimatedCost.toLocaleString()} 토큰`}
          className="w-full rounded-lg border border-white/[0.1] bg-[#09090B] px-3 py-2 text-xs font-mono-tabular text-zinc-100 placeholder:text-zinc-500 focus:border-amber-500 focus:outline-none"
        />
      </div>

      {/* Live Pre-flight Verdict */}
      <div className="mt-4 rounded-lg border border-white/[0.08] bg-[#0F0F13] p-4 space-y-2.5">
        <div className="flex items-center justify-between text-xs font-mono-tabular">
          <span className="text-zinc-400">현재 잔여 토큰</span>
          <span className="text-zinc-100">
            {previewGuard.remainingBefore.toLocaleString()} ({currentPct}%)
          </span>
        </div>
        <div className="flex items-center justify-between text-xs font-mono-tabular">
          <span className="text-zinc-400">이번 테스트 소모 예정</span>
          <span className="font-semibold text-amber-400">
            -{previewGuard.estimatedCost.toLocaleString()} 토큰
          </span>
        </div>
        <div className="flex items-center justify-between text-xs font-mono-tabular">
          <span className="text-zinc-400">실행 후 예상 사용률</span>
          <span
            className={
              previewGuard.reason === "insufficient" || previewGuard.reason === "disabled"
                ? "font-semibold text-rose-400"
                : previewGuard.reason === "threshold_warning"
                ? "font-semibold text-amber-400"
                : "font-semibold text-emerald-400"
            }
          >
            {previewGuard.projectedUsagePct}% (임계치 {selectedPlugin.warningThresholdPct}%)
          </span>
        </div>

        <div className="border-t border-white/[0.06] pt-2.5">
          {previewGuard.reason === "ok" ? (
            <div className="flex items-start gap-2 text-xs text-emerald-400">
              <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0" />
              <span>여유 한도 내입니다. 즉시 실행되며 토큰이 차감됩니다.</span>
            </div>
          ) : previewGuard.reason === "threshold_warning" ? (
            <div className="flex items-start gap-2 text-xs text-amber-300">
              <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
              <span>
                한도 임박 경고 발동 예정 — 실행 시 대체 플러그인({previewGuard.alternatives.length}개) 선택 창이 열립니다.
              </span>
            </div>
          ) : (
            <div className="flex items-start gap-2 text-xs text-rose-300">
              <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0" />
              <span>
                {previewGuard.reason === "disabled"
                  ? "비활성 플러그인입니다."
                  : "잔여 토큰이 부족합니다."}{" "}
                실행 시 대체 플러그인({previewGuard.alternatives.length}개) 전환 창이 열립니다.
              </span>
            </div>
          )}
        </div>
      </div>

      {/* Primary Test Trigger */}
      <button
        type="button"
        onClick={onRunRoutingTest}
        className="mt-4 inline-flex w-full items-center justify-center gap-2 rounded-lg bg-amber-500 px-4 py-2.5 text-sm font-semibold text-zinc-950 hover:bg-amber-400 active:scale-[0.98] transition-all cursor-pointer"
      >
        <Play className="h-4 w-4" />
        라우팅 테스트 실행
      </button>
    </aside>
  );
}
