import { getPluginConnectionInfo } from "./pluginCapabilities";
import type {
  AiPlugin,
  AlternativePluginCandidate,
  TokenGuardResult,
} from "../types/plugin";

export function calculateRunCost(
  plugin: AiPlugin,
  multiplier: number,
  customCostOverride?: number | null
): number {
  if (typeof customCostOverride === "number" && customCostOverride > 0) {
    return Math.round(customCostOverride);
  }
  return Math.max(1, Math.round(plugin.costPerRun * Math.max(0.5, multiplier)));
}

export function getUsagePct(plugin: AiPlugin): number {
  if (plugin.quotaLimit <= 0) return 100;
  return Math.min(100, Math.round((plugin.usedTokens / plugin.quotaLimit) * 100));
}

export function getHealthStatus(plugin: AiPlugin): {
  status: "nominal" | "warning" | "exhausted" | "disabled";
  labelKo: string;
} {
  if (!plugin.enabled) {
    return { status: "disabled", labelKo: "비활성" };
  }
  const remaining = Math.max(0, plugin.quotaLimit - plugin.usedTokens);
  const pct = getUsagePct(plugin);
  if (remaining <= 0 || pct >= 100) {
    return { status: "exhausted", labelKo: "토큰 소진" };
  }
  if (pct >= plugin.warningThresholdPct) {
    return { status: "warning", labelKo: "한도 임박" };
  }
  return { status: "nominal", labelKo: "여유" };
}

export function evaluateTokenGuard(
  selectedPlugin: AiPlugin,
  allPlugins: AiPlugin[],
  multiplier: number,
  customCostOverride?: number | null,
  requireConnectedOnly = false
): TokenGuardResult {
  const estimatedCost = calculateRunCost(selectedPlugin, multiplier, customCostOverride);
  const remainingBefore = Math.max(0, selectedPlugin.quotaLimit - selectedPlugin.usedTokens);
  const projectedUsagePct =
    selectedPlugin.quotaLimit > 0
      ? Math.round(((selectedPlugin.usedTokens + estimatedCost) / selectedPlugin.quotaLimit) * 100)
      : 100;

  const alternatives: AlternativePluginCandidate[] = allPlugins
    .filter((p) => {
      if (p.id === selectedPlugin.id || !p.enabled) return false;
      if (requireConnectedOnly && !getPluginConnectionInfo(p).isConnected) {
        return false;
      }
      return true;
    })
    .map((plugin) => {
      const altCost = calculateRunCost(plugin, multiplier, customCostOverride);
      const remainingAfter = plugin.quotaLimit - (plugin.usedTokens + altCost);
      const altProjectedPct =
        plugin.quotaLimit > 0
          ? Math.round(((plugin.usedTokens + altCost) / plugin.quotaLimit) * 100)
          : 100;

      let recommendationLabel = "대체 가능";
      if (plugin.tier === "free" && altProjectedPct < plugin.warningThresholdPct) {
        recommendationLabel = "무료 풀 여유 · 추천";
      } else if (altProjectedPct < plugin.warningThresholdPct) {
        recommendationLabel = "유료 풀 여유";
      } else {
        recommendationLabel = "전환 시 임계치 근접";
      }

      return {
        plugin,
        estimatedCost: altCost,
        remainingAfter,
        projectedUsagePct: altProjectedPct,
        recommendationLabel,
      };
    })
    .filter((candidate) => candidate.remainingAfter >= 0)
    .sort((a, b) => {
      const aSafe = a.projectedUsagePct < a.plugin.warningThresholdPct ? 0 : 1;
      const bSafe = b.projectedUsagePct < b.plugin.warningThresholdPct ? 0 : 1;
      if (aSafe !== bSafe) return aSafe - bSafe;
      const aFree = a.plugin.tier === "free" ? 0 : 1;
      const bFree = b.plugin.tier === "free" ? 0 : 1;
      if (aFree !== bFree) return aFree - bFree;
      return a.estimatedCost - b.estimatedCost;
    });

  if (!selectedPlugin.enabled) {
    return {
      allowedWithoutPrompt: false,
      reason: "disabled",
      estimatedCost,
      remainingBefore,
      projectedUsagePct,
      alternatives,
    };
  }

  if (estimatedCost > remainingBefore) {
    return {
      allowedWithoutPrompt: false,
      reason: "insufficient",
      estimatedCost,
      remainingBefore,
      projectedUsagePct,
      alternatives,
    };
  }

  if (projectedUsagePct >= selectedPlugin.warningThresholdPct) {
    return {
      allowedWithoutPrompt: false,
      reason: "threshold_warning",
      estimatedCost,
      remainingBefore,
      projectedUsagePct,
      alternatives,
    };
  }

  return {
    allowedWithoutPrompt: true,
    reason: "ok",
    estimatedCost,
    remainingBefore,
    projectedUsagePct,
    alternatives,
  };
}
