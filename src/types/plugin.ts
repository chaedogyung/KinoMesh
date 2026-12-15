export type PluginTier = "free" | "paid";

export interface AiPlugin {
  id: string;
  name: string;
  provider: string;
  description: string;
  tier: PluginTier;
  enabled: boolean;
  quotaLimit: number;
  usedTokens: number;
  warningThresholdPct: number; // 40..99
  costPerRun: number;
  endpointUrl?: string;
  priority: number;
}

export interface AlternativePluginCandidate {
  plugin: AiPlugin;
  estimatedCost: number;
  remainingAfter: number;
  projectedUsagePct: number;
  recommendationLabel: string;
}

export interface TokenGuardResult {
  allowedWithoutPrompt: boolean;
  reason: "ok" | "disabled" | "insufficient" | "threshold_warning";
  estimatedCost: number;
  remainingBefore: number;
  projectedUsagePct: number;
  alternatives: AlternativePluginCandidate[];
}

export interface PluginRunLog {
  id: string;
  timestamp: number;
  pluginId: string;
  pluginName: string;
  tier: PluginTier;
  jobLabel: string;
  tokensSpent: number;
  status: "completed" | "switched" | "forced";
  switchedFromPluginName?: string;
}

export interface TestWorkloadPreset {
  id: string;
  label: string;
  detail: string;
  multiplier: number;
}
