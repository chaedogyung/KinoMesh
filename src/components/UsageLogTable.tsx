import { Trash2 } from "lucide-react";
import type { PluginRunLog } from "../types/plugin";

interface UsageLogTableProps {
  logs: PluginRunLog[];
  onClearLogs: () => void;
}

export function UsageLogTable({ logs, onClearLogs }: UsageLogTableProps) {
  return (
    <section
      id="usage-log-section"
      className="overflow-hidden rounded-xl border border-white/[0.08] bg-[#121216]"
    >
      <div className="flex items-center justify-between border-b border-white/[0.08] px-5 py-4">
        <div>
          <h2 className="text-sm font-semibold text-zinc-100">
            토큰 소모 및 대체 플러그인 전환 이력
          </h2>
          <p className="mt-0.5 text-xs text-zinc-400">
            라우팅 테스트와 대체 전환 결과가 실시간으로 기록됩니다.
          </p>
        </div>

        <div className="flex items-center gap-3">
          <span className="font-mono-tabular text-xs text-zinc-400">
            총 {logs.length}건
          </span>
          {logs.length > 0 && (
            <button
              type="button"
              onClick={onClearLogs}
              className="inline-flex items-center gap-1 rounded-md border border-white/[0.1] px-2.5 py-1.5 text-xs text-zinc-400 hover:text-rose-400 hover:border-rose-500/30 transition-colors cursor-pointer"
            >
              <Trash2 className="h-3 w-3" />
              이력 비우기
            </button>
          )}
        </div>
      </div>

      <div className="overflow-x-auto">
        <table className="w-full text-left text-xs">
          <thead className="border-b border-white/[0.06] bg-[#0F0F13] text-zinc-400">
            <tr>
              <th className="px-5 py-3 font-medium">시간</th>
              <th className="px-4 py-3 font-medium">실행 플러그인</th>
              <th className="px-4 py-3 font-medium">작업 규모</th>
              <th className="px-4 py-3 font-medium">라우팅 결과</th>
              <th className="px-5 py-3 text-right font-medium">소모 토큰</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-white/[0.05]">
            {logs.length === 0 ? (
              <tr>
                <td colSpan={5} className="px-5 py-10 text-center text-zinc-500">
                  우측 패널에서 라우팅 테스트를 실행하면 토큰 차감 및 대체 전환 이력이 이곳에 표시됩니다.
                </td>
              </tr>
            ) : (
              logs.map((log) => (
                <tr key={log.id} className="hover:bg-white/[0.02]">
                  <td className="px-5 py-3 font-mono-tabular text-zinc-400 whitespace-nowrap">
                    {new Date(log.timestamp).toLocaleTimeString("ko-KR", {
                      hour: "2-digit",
                      minute: "2-digit",
                      second: "2-digit",
                    })}
                  </td>
                  <td className="px-4 py-3 whitespace-nowrap">
                    <span className="font-medium text-zinc-100">{log.pluginName}</span>
                    <span className="mx-1.5 text-zinc-600">·</span>
                    <span
                      className={
                        log.tier === "free" ? "text-emerald-400" : "text-amber-400"
                      }
                    >
                      {log.tier === "free" ? "무료 풀" : "유료 플랜"}
                    </span>
                  </td>
                  <td className="px-4 py-3 text-zinc-300 whitespace-nowrap">
                    {log.jobLabel}
                  </td>
                  <td className="px-4 py-3 whitespace-nowrap">
                    {log.status === "switched" ? (
                      <span className="text-amber-400">
                        대체 전환 실행 (← {log.switchedFromPluginName})
                      </span>
                    ) : log.status === "forced" ? (
                      <span className="text-zinc-300">임계치 경고 무시 강제 실행</span>
                    ) : (
                      <span className="text-emerald-400">정상 실행</span>
                    )}
                  </td>
                  <td className="px-5 py-3 text-right font-mono-tabular font-medium text-zinc-100 whitespace-nowrap">
                    -{log.tokensSpent.toLocaleString()}
                  </td>
                </tr>
              ))
            )}
          </tbody>
        </table>
      </div>
    </section>
  );
}
