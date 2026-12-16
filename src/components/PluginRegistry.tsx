import { useMemo, useState } from "react";
import {
  ArrowRight,
  CheckCircle2,
  Loader2,
  Play,
  Plus,
  RotateCcw,
  Search,
  Trash2,
  Wifi,
} from "lucide-react";
import { getHealthStatus, getUsagePct } from "../lib/tokenGuard";
import { getPluginConnectionInfo } from "../lib/pluginCapabilities";
import { testExternalEndpoint } from "../lib/videoApi";
import type { AiPlugin, PluginTier } from "../types/plugin";

interface PluginRegistryProps {
  plugins: AiPlugin[];
  selectedTestPluginId: string;
  showAddForm: boolean;
  onToggleAddForm: (open: boolean) => void;
  onSelectForTest: (pluginId: string) => void;
  onUpdatePlugin: (pluginId: string, patch: Partial<AiPlugin>) => void;
  onAddPlugin: (plugin: AiPlugin) => void;
  onDeletePlugin: (pluginId: string) => void;
  onResetSingleUsage: (pluginId: string) => void;
  onResetFreeQuotas: () => void;
  onRestoreDefaults: () => void;
  onOpenImageToVideo?: (pluginId: string) => void;
  onOpenVideoComposite?: (pluginId: string) => void;
}

type FilterMode = "all" | "free" | "paid" | "warning";

export function PluginRegistry({
  plugins,
  selectedTestPluginId,
  showAddForm,
  onToggleAddForm,
  onSelectForTest,
  onUpdatePlugin,
  onAddPlugin,
  onDeletePlugin,
  onResetSingleUsage,
  onResetFreeQuotas,
  onRestoreDefaults,
  onOpenImageToVideo,
  onOpenVideoComposite,
}: PluginRegistryProps) {
  const [filter, setFilter] = useState<FilterMode>("all");
  const [query, setQuery] = useState("");

  // Add form state
  const [name, setName] = useState("");
  const [provider, setProvider] = useState("");
  const [description, setDescription] = useState("");
  const [tier, setTier] = useState<PluginTier>("free");
  const [quotaLimit, setQuotaLimit] = useState(1000);
  const [warningThresholdPct, setWarningThresholdPct] = useState(80);
  const [costPerRun, setCostPerRun] = useState(80);
  const [endpointUrl, setEndpointUrl] = useState("");

  // Per-plugin external URL test status
  const [testingPluginId, setTestingPluginId] = useState<string | null>(null);
  const [testResults, setTestResults] = useState<
    Record<string, { ok: boolean; message: string }>
  >({});

  async function handleTestEndpoint(pluginId: string, url: string) {
    setTestingPluginId(pluginId);
    try {
      const res = await testExternalEndpoint(url);
      setTestResults((prev) => ({
        ...prev,
        [pluginId]: { ok: res.ok, message: res.message },
      }));
    } catch (err) {
      setTestResults((prev) => ({
        ...prev,
        [pluginId]: {
          ok: false,
          message:
            err instanceof Error
              ? err.message
              : "연결 테스트 요청 중 오류가 발생했습니다.",
        },
      }));
    } finally {
      setTestingPluginId((prev) => (prev === pluginId ? null : prev));
    }
  }

  const filteredPlugins = useMemo(() => {
    return plugins.filter((p) => {
      if (filter === "free" && p.tier !== "free") return false;
      if (filter === "paid" && p.tier !== "paid") return false;
      if (filter === "warning") {
        const h = getHealthStatus(p);
        if (h.status !== "warning" && h.status !== "exhausted") return false;
      }
      if (query.trim()) {
        const q = query.trim().toLowerCase();
        return (
          p.name.toLowerCase().includes(q) ||
          p.provider.toLowerCase().includes(q) ||
          p.description.toLowerCase().includes(q)
        );
      }
      return true;
    });
  }, [plugins, filter, query]);

  function handleSubmitNewPlugin(e: React.FormEvent) {
    e.preventDefault();
    if (!name.trim()) return;
    const created: AiPlugin = {
      id: `plugin-${Date.now()}`,
      name: name.trim(),
      provider: provider.trim() || "사용자 커스텀",
      description:
        description.trim() ||
        "직접 등록한 AI 생성 플러그인입니다. 한도와 임계치에 따라 자동 라우팅 대상에 포함됩니다.",
      tier,
      enabled: true,
      quotaLimit: Math.max(10, Number(quotaLimit) || 1000),
      usedTokens: 0,
      warningThresholdPct: Math.max(40, Math.min(99, Number(warningThresholdPct) || 80)),
      costPerRun: Math.max(1, Number(costPerRun) || 80),
      endpointUrl: endpointUrl.trim(),
      priority: plugins.length + 1,
    };
    onAddPlugin(created);
    setName("");
    setProvider("");
    setDescription("");
    setEndpointUrl("");
    onToggleAddForm(false);
  }

  return (
    <section id="plugins-section" className="space-y-4">
      {/* Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-1 rounded-lg border border-white/[0.08] bg-[#121216] p-1">
          {(
            [
              { id: "all", label: "전체" },
              { id: "free", label: "무료 풀" },
              { id: "paid", label: "유료 플랜" },
              { id: "warning", label: "한도 임박" },
            ] as Array<{ id: FilterMode; label: string }>
          ).map((tab) => (
            <button
              key={tab.id}
              type="button"
              onClick={() => setFilter(tab.id)}
              className={`rounded-md px-3 py-1.5 text-xs font-medium whitespace-nowrap transition-colors cursor-pointer ${
                filter === tab.id
                  ? "bg-[#22222A] text-zinc-100"
                  : "text-zinc-400 hover:text-zinc-200"
              }`}
            >
              {tab.label}
            </button>
          ))}
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <div className="relative w-52">
            <Search className="pointer-events-none absolute top-1/2 left-3 h-3.5 w-3.5 -translate-y-1/2 text-zinc-500" />
            <input
              type="text"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="플러그인 검색..."
              className="w-full rounded-lg border border-white/[0.1] bg-[#121216] py-1.5 pr-3 pl-8 text-xs text-zinc-100 placeholder:text-zinc-500 focus:border-amber-500 focus:outline-none"
            />
          </div>

          <button
            type="button"
            onClick={onResetFreeQuotas}
            className="inline-flex items-center gap-1.5 rounded-lg border border-white/[0.1] bg-[#121216] px-3 py-1.5 text-xs font-medium text-zinc-300 hover:bg-[#18181D] whitespace-nowrap cursor-pointer"
          >
            <RotateCcw className="h-3.5 w-3.5" />
            무료 풀 리셋
          </button>

          <button
            type="button"
            onClick={onRestoreDefaults}
            className="rounded-lg border border-white/[0.1] bg-[#121216] px-3 py-1.5 text-xs font-medium text-zinc-400 hover:text-zinc-200 hover:bg-[#18181D] whitespace-nowrap cursor-pointer"
          >
            기본값 복원
          </button>
        </div>
      </div>

      {/* Add Plugin Form */}
      {showAddForm && (
        <form
          onSubmit={handleSubmitNewPlugin}
          className="rounded-xl border border-amber-500/35 bg-[#121216] p-5"
        >
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-semibold text-zinc-100">
              새 AI 생성 플러그인 등록
            </h2>
            <button
              type="button"
              onClick={() => onToggleAddForm(false)}
              className="text-xs text-zinc-400 hover:text-zinc-200 cursor-pointer"
            >
              닫기
            </button>
          </div>

          <div className="mt-4 grid grid-cols-1 gap-3.5 sm:grid-cols-2 lg:grid-cols-3">
            <div>
              <label className="mb-1 block text-xs text-zinc-400">플러그인 이름 *</label>
              <input
                type="text"
                required
                value={name}
                onChange={(e) => setName(e.target.value)}
                placeholder="예: Runway Gen-4 Turbo"
                className="w-full rounded-lg border border-white/[0.1] bg-[#09090B] px-3 py-2 text-xs text-zinc-100 placeholder:text-zinc-600 focus:border-amber-500 focus:outline-none"
              />
            </div>

            <div>
              <label className="mb-1 block text-xs text-zinc-400">공급자</label>
              <input
                type="text"
                value={provider}
                onChange={(e) => setProvider(e.target.value)}
                placeholder="예: Runway / Luma / 로컬"
                className="w-full rounded-lg border border-white/[0.1] bg-[#09090B] px-3 py-2 text-xs text-zinc-100 placeholder:text-zinc-600 focus:border-amber-500 focus:outline-none"
              />
            </div>

            <div>
              <label className="mb-1 block text-xs text-zinc-400">요금제 구분</label>
              <select
                value={tier}
                onChange={(e) => setTier(e.target.value as PluginTier)}
                className="w-full rounded-lg border border-white/[0.1] bg-[#09090B] px-3 py-2 text-xs text-zinc-100 focus:border-amber-500 focus:outline-none"
              >
                <option value="free">무료 풀 (Free)</option>
                <option value="paid">유료 플랜 (Paid)</option>
              </select>
            </div>

            <div>
              <label className="mb-1 block text-xs text-zinc-400">토큰 한도</label>
              <input
                type="number"
                min={10}
                value={quotaLimit}
                onChange={(e) => setQuotaLimit(Number(e.target.value))}
                className="w-full rounded-lg border border-white/[0.1] bg-[#09090B] px-3 py-2 text-xs font-mono-tabular text-zinc-100 focus:border-amber-500 focus:outline-none"
              />
            </div>

            <div>
              <label className="mb-1 block text-xs text-zinc-400">경고 임계치 (%)</label>
              <input
                type="number"
                min={40}
                max={99}
                value={warningThresholdPct}
                onChange={(e) => setWarningThresholdPct(Number(e.target.value))}
                className="w-full rounded-lg border border-white/[0.1] bg-[#09090B] px-3 py-2 text-xs font-mono-tabular text-zinc-100 focus:border-amber-500 focus:outline-none"
              />
            </div>

            <div>
              <label className="mb-1 block text-xs text-zinc-400">1회 기본 단가 (토큰)</label>
              <input
                type="number"
                min={1}
                value={costPerRun}
                onChange={(e) => setCostPerRun(Number(e.target.value))}
                className="w-full rounded-lg border border-white/[0.1] bg-[#09090B] px-3 py-2 text-xs font-mono-tabular text-zinc-100 focus:border-amber-500 focus:outline-none"
              />
            </div>

            <div className="sm:col-span-2 lg:col-span-3">
              <label className="mb-1 block text-xs text-zinc-400">
                설명 및 외부 엔드포인트 URL (선택)
              </label>
              <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
                <input
                  type="text"
                  value={description}
                  onChange={(e) => setDescription(e.target.value)}
                  placeholder="플러그인 용도 메모 (예: 초안 컷 생성용 무료 풀)"
                  className="w-full rounded-lg border border-white/[0.1] bg-[#09090B] px-3 py-2 text-xs text-zinc-100 placeholder:text-zinc-600 focus:border-amber-500 focus:outline-none"
                />
                <input
                  type="url"
                  value={endpointUrl}
                  onChange={(e) => setEndpointUrl(e.target.value)}
                  placeholder="https://... 또는 http://127.0.0.1:8188/prompt"
                  className="w-full rounded-lg border border-white/[0.1] bg-[#09090B] px-3 py-2 text-xs font-mono-tabular text-zinc-100 placeholder:text-zinc-600 focus:border-amber-500 focus:outline-none"
                />
              </div>
            </div>
          </div>

          <div className="mt-3 flex flex-wrap items-center gap-2 border-t border-white/[0.06] pt-3">
            <span className="text-[11px] text-zinc-500">빠른 외부 API 프리셋:</span>
            {[
              {
                label: "로컬 PC ComfyUI (IDE 실행용)",
                name: "로컬 ComfyUI GPU 서버",
                provider: "로컬 PC",
                desc: "내 PC에서 npm run dev로 실행 시 127.0.0.1:8188 로컬 ComfyUI에 직접 연결되는 엔드포인트",
                url: "http://127.0.0.1:8188/prompt",
              },
              {
                label: "Fal / Replicate 프록시 웹훅",
                name: "Fal · Replicate 영상 API",
                provider: "외부 클라우드 웹훅",
                desc: "Fal.ai 또는 Replicate 이미지→영상 API를 감싼 HTTPS 웹훅 엔드포인트",
                url: "https://your-video-proxy.example.com/generate",
              },
              {
                label: "원격 ComfyUI (Cloudflare Tunnel)",
                name: "원격 ComfyUI GPU 서버",
                provider: "ComfyUI Tunnel",
                desc: "로컬 PC ComfyUI를 Cloudflare Tunnel/ngrok 공개 HTTPS로 노출한 엔드포인트",
                url: "https://your-comfyui.trycloudflare.com/generate",
              },
            ].map((preset) => (
              <button
                key={preset.label}
                type="button"
                onClick={() => {
                  setName(preset.name);
                  setProvider(preset.provider);
                  setDescription(preset.desc);
                  setEndpointUrl(preset.url);
                }}
                className="rounded-md border border-white/[0.1] bg-[#18181D] px-2.5 py-1 text-[11px] text-zinc-300 hover:border-amber-500/40 hover:text-amber-300 cursor-pointer"
              >
                {preset.label}
              </button>
            ))}
          </div>

          <div className="mt-4 flex justify-end gap-2">
            <button
              type="button"
              onClick={() => onToggleAddForm(false)}
              className="rounded-lg border border-white/[0.1] px-4 py-2 text-xs text-zinc-300 hover:bg-white/[0.05] cursor-pointer"
            >
              취소
            </button>
            <button
              type="submit"
              className="inline-flex items-center gap-1.5 rounded-lg bg-amber-500 px-4 py-2 text-xs font-semibold text-zinc-950 hover:bg-amber-400 cursor-pointer"
            >
              <Plus className="h-3.5 w-3.5" />
              등록 완료
            </button>
          </div>
        </form>
      )}

      {/* Plugin List */}
      {filteredPlugins.length === 0 ? (
        <div className="rounded-xl border border-white/[0.08] bg-[#121216] px-6 py-12 text-center">
          <p className="text-sm text-zinc-300">조건에 맞는 AI 플러그인이 없습니다.</p>
          <button
            type="button"
            onClick={() => onToggleAddForm(true)}
            className="mt-3 rounded-lg bg-amber-500 px-4 py-2 text-xs font-semibold text-zinc-950 hover:bg-amber-400 cursor-pointer"
          >
            새 플러그인 등록하기
          </button>
        </div>
      ) : (
        <div className="divide-y divide-white/[0.08] overflow-hidden rounded-xl border border-white/[0.08] bg-[#121216]">
          {filteredPlugins.map((plugin) => {
            const pct = getUsagePct(plugin);
            const health = getHealthStatus(plugin);
            const conn = getPluginConnectionInfo(plugin);
            const remaining = Math.max(0, plugin.quotaLimit - plugin.usedTokens);
            const isSelected = plugin.id === selectedTestPluginId;

            return (
              <div
                key={plugin.id}
                className={`p-5 transition-colors ${
                  isSelected ? "bg-[#17171D]" : "hover:bg-white/[0.015]"
                }`}
              >
                {/* Row Top: Title + Metadata + Actions */}
                <div className="flex flex-wrap items-start justify-between gap-3">
                  <div className="min-w-0 flex-1">
                    <div className="flex flex-wrap items-center gap-2">
                      <input
                        type="checkbox"
                        checked={plugin.enabled}
                        onChange={(e) =>
                          onUpdatePlugin(plugin.id, { enabled: e.target.checked })
                        }
                        aria-label={`${plugin.name} 활성 토글`}
                        className="h-4 w-4 accent-amber-500 cursor-pointer"
                      />
                      <span className="text-sm font-semibold text-zinc-100">
                        {plugin.name}
                      </span>
                      <span className="text-zinc-600">·</span>
                      <span
                        className={`text-xs font-medium ${
                          plugin.tier === "free"
                            ? "text-emerald-400"
                            : "text-amber-400"
                        }`}
                      >
                        {plugin.tier === "free" ? "무료 풀" : "유료 플랜"}
                      </span>
                      <span className="text-zinc-600">·</span>
                      <span
                        className={`text-xs font-medium ${
                          conn.kind === "local-gpu" ||
                          conn.kind === "free-hf" ||
                          conn.kind === "free-local-ai" ||
                          conn.kind === "external-api"
                            ? "text-emerald-400"
                            : conn.kind === "gemini-real"
                            ? "text-sky-400"
                            : conn.kind === "local-only"
                            ? "text-amber-400"
                            : "text-zinc-500"
                        }`}
                      >
                        {conn.labelKo}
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
                    <p className="mt-1.5 text-xs leading-relaxed text-zinc-400">
                      {plugin.description}
                    </p>
                  </div>

                  <div className="flex items-center gap-1.5 shrink-0">
                    <button
                      type="button"
                      onClick={() => onSelectForTest(plugin.id)}
                      className={`inline-flex items-center gap-1 rounded-md px-3 py-1.5 text-xs font-medium whitespace-nowrap transition-colors cursor-pointer ${
                        isSelected
                          ? "bg-amber-500 text-zinc-950 font-semibold"
                          : "border border-white/[0.12] text-zinc-200 hover:bg-white/[0.06]"
                      }`}
                    >
                      <Play className="h-3 w-3" />
                      {isSelected ? "활성 생성 엔진" : "생성 엔진 선택"}
                    </button>
                    {isSelected &&
                      (conn.kind === "free-local-ai" ? (
                        onOpenVideoComposite && (
                          <button
                            type="button"
                            onClick={() => onOpenVideoComposite(plugin.id)}
                            className="inline-flex items-center gap-1 rounded-md border border-amber-500/40 bg-amber-500/10 px-2.5 py-1.5 text-xs font-medium text-amber-300 hover:bg-amber-500/20 whitespace-nowrap transition-colors cursor-pointer"
                          >
                            AI 영상 합성
                            <ArrowRight className="h-3 w-3" />
                          </button>
                        )
                      ) : (
                        onOpenImageToVideo && (
                          <button
                            type="button"
                            onClick={() => onOpenImageToVideo(plugin.id)}
                            className="inline-flex items-center gap-1 rounded-md border border-amber-500/40 bg-amber-500/10 px-2.5 py-1.5 text-xs font-medium text-amber-300 hover:bg-amber-500/20 whitespace-nowrap transition-colors cursor-pointer"
                          >
                            영상 만들기
                            <ArrowRight className="h-3 w-3" />
                          </button>
                        )
                      ))}
                    <button
                      type="button"
                      title="사용량 0으로 리셋"
                      onClick={() => onResetSingleUsage(plugin.id)}
                      className="flex h-8 w-8 items-center justify-center rounded-md border border-white/[0.1] text-zinc-400 hover:bg-white/[0.05] hover:text-zinc-100 cursor-pointer"
                    >
                      <RotateCcw className="h-3.5 w-3.5" />
                    </button>
                    <button
                      type="button"
                      title="플러그인 삭제"
                      disabled={plugins.length <= 1}
                      onClick={() => onDeletePlugin(plugin.id)}
                      className="flex h-8 w-8 items-center justify-center rounded-md border border-white/[0.1] text-zinc-400 hover:border-rose-500/40 hover:text-rose-400 disabled:opacity-30 cursor-pointer"
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                    </button>
                  </div>
                </div>

                {/* Progress Bar with Warning Threshold Marker */}
                <div className="mt-4">
                  <div className="flex items-center justify-between text-xs font-mono-tabular">
                    <span className="text-zinc-400">
                      사용 {plugin.usedTokens.toLocaleString()} / 한도{" "}
                      {plugin.quotaLimit.toLocaleString()} (잔여 {remaining.toLocaleString()})
                    </span>
                    <span className="text-zinc-200">
                      {pct}% (경고선 {plugin.warningThresholdPct}%)
                    </span>
                  </div>
                  <div className="relative mt-1.5 h-2 w-full overflow-hidden rounded-full bg-zinc-800">
                    <div
                      className={`h-full transition-all ${
                        health.status === "exhausted"
                          ? "bg-rose-500"
                          : health.status === "warning"
                          ? "bg-amber-500"
                          : health.status === "disabled"
                          ? "bg-zinc-600"
                          : "bg-emerald-500"
                      }`}
                      style={{ width: `${pct}%` }}
                    />
                    <div
                      aria-hidden="true"
                      className="absolute top-0 bottom-0 w-[2px] bg-zinc-200/80"
                      style={{ left: `${plugin.warningThresholdPct}%` }}
                    />
                  </div>
                </div>

                {/* Inline Numeric Controls */}
                <div className="mt-4 grid grid-cols-2 gap-2.5 sm:grid-cols-5">
                  <label className="text-[11px] text-zinc-400">
                    요금제
                    <select
                      value={plugin.tier}
                      onChange={(e) =>
                        onUpdatePlugin(plugin.id, { tier: e.target.value as PluginTier })
                      }
                      className="mt-1 w-full rounded-md border border-white/[0.08] bg-[#09090B] px-2 py-1.5 text-xs text-zinc-100 focus:border-amber-500 focus:outline-none"
                    >
                      <option value="free">무료 풀</option>
                      <option value="paid">유료 플랜</option>
                    </select>
                  </label>

                  <label className="text-[11px] text-zinc-400">
                    토큰 한도
                    <input
                      type="number"
                      min={10}
                      value={plugin.quotaLimit}
                      onChange={(e) =>
                        onUpdatePlugin(plugin.id, {
                          quotaLimit: Math.max(10, Number(e.target.value) || 10),
                        })
                      }
                      className="mt-1 w-full rounded-md border border-white/[0.08] bg-[#09090B] px-2 py-1.5 text-xs font-mono-tabular text-zinc-100 focus:border-amber-500 focus:outline-none"
                    />
                  </label>

                  <label className="text-[11px] text-zinc-400">
                    현재 사용량
                    <input
                      type="number"
                      min={0}
                      value={plugin.usedTokens}
                      onChange={(e) =>
                        onUpdatePlugin(plugin.id, {
                          usedTokens: Math.max(0, Number(e.target.value) || 0),
                        })
                      }
                      className="mt-1 w-full rounded-md border border-white/[0.08] bg-[#09090B] px-2 py-1.5 text-xs font-mono-tabular text-zinc-100 focus:border-amber-500 focus:outline-none"
                    />
                  </label>

                  <label className="text-[11px] text-zinc-400">
                    경고 임계 (%)
                    <input
                      type="number"
                      min={40}
                      max={99}
                      value={plugin.warningThresholdPct}
                      onChange={(e) =>
                        onUpdatePlugin(plugin.id, {
                          warningThresholdPct: Math.max(
                            40,
                            Math.min(99, Number(e.target.value) || 80)
                          ),
                        })
                      }
                      className="mt-1 w-full rounded-md border border-white/[0.08] bg-[#09090B] px-2 py-1.5 text-xs font-mono-tabular text-zinc-100 focus:border-amber-500 focus:outline-none"
                    />
                  </label>

                  <label className="text-[11px] text-zinc-400">
                    1회 기본 단가
                    <input
                      type="number"
                      min={1}
                      value={plugin.costPerRun}
                      onChange={(e) =>
                        onUpdatePlugin(plugin.id, {
                          costPerRun: Math.max(1, Number(e.target.value) || 1),
                        })
                      }
                      className="mt-1 w-full rounded-md border border-white/[0.08] bg-[#09090B] px-2 py-1.5 text-xs font-mono-tabular text-zinc-100 focus:border-amber-500 focus:outline-none"
                    />
                  </label>
                </div>

                {/* Inline External API Endpoint Input + Connectivity Test (for external/custom plugins only) */}
                {conn.kind !== "free-hf" &&
                  conn.kind !== "free-local-ai" &&
                  conn.kind !== "gemini-real" && (
                  <div className="mt-3 space-y-2">
                    <label className="block text-[11px] text-zinc-400">
                      외부 AI 영상 생성 API 엔드포인트 URL (공개 HTTPS URL 입력 시 ZeroGPU와 독립 실행)
                      <div className="mt-1 flex flex-wrap items-center gap-2">
                        <input
                          type="url"
                          value={plugin.endpointUrl ?? ""}
                          onChange={(e) => {
                            onUpdatePlugin(plugin.id, {
                              endpointUrl: e.target.value,
                            });
                            setTestResults((prev) => {
                              if (!prev[plugin.id]) return prev;
                              const next = { ...prev };
                              delete next[plugin.id];
                              return next;
                            });
                          }}
                          placeholder="https://your-video-api.example.com/generate (Cloudflare Tunnel / Fal·Replicate 프록시)"
                          className="min-w-[220px] flex-1 rounded-md border border-white/[0.08] bg-[#09090B] px-2.5 py-1.5 text-xs font-mono-tabular text-zinc-100 placeholder:text-zinc-600 focus:border-amber-500 focus:outline-none"
                        />
                        <button
                          type="button"
                          disabled={
                            testingPluginId === plugin.id ||
                            !(plugin.endpointUrl ?? "").trim()
                          }
                          onClick={() =>
                            void handleTestEndpoint(
                              plugin.id,
                              plugin.endpointUrl ?? ""
                            )
                          }
                          className="inline-flex items-center gap-1.5 rounded-md border border-white/[0.12] bg-[#18181D] px-3 py-1.5 text-xs font-medium text-zinc-200 hover:bg-[#22222A] disabled:opacity-40 whitespace-nowrap cursor-pointer"
                        >
                          {testingPluginId === plugin.id ? (
                            <Loader2 className="h-3.5 w-3.5 animate-spin" />
                          ) : (
                            <Wifi className="h-3.5 w-3.5" />
                          )}
                          연결 테스트
                        </button>
                      </div>
                    </label>
                    {conn.kind === "local-only" && !testResults[plugin.id] && (
                      <p className="text-[11px] text-amber-400">
                        주의: {plugin.endpointUrl?.trim()}은(는) 내 PC 로컬 전용 주소여서 클라우드 서버에서 접속할 수 없습니다. Cloudflare Tunnel·ngrok 공개 HTTPS 주소로 변경해 주세요.
                      </p>
                    )}
                    {testResults[plugin.id] && (
                      <div
                        className={`flex items-center gap-1.5 text-[11px] ${
                          testResults[plugin.id].ok
                            ? "text-emerald-400"
                            : "text-rose-300"
                        }`}
                      >
                        {testResults[plugin.id].ok && (
                          <CheckCircle2 className="h-3.5 w-3.5 shrink-0" />
                        )}
                        <span>{testResults[plugin.id].message}</span>
                      </div>
                    )}
                  </div>
                )}
              </div>
            );
          })}
        </div>
      )}
    </section>
  );
}
