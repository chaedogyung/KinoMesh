import type { AiPlugin, PluginRunLog } from "../types/plugin";
import { BUILTIN_FREE_API_PLUGIN_IDS } from "../data/defaultPlugins";
import { getPluginConnectionInfo } from "./pluginCapabilities";

const PLUGINS_KEY = "kinomesh_step1_plugins_v1";
const LOGS_KEY = "kinomesh_step1_logs_v1";
const ACTIVE_PLUGIN_KEY = "kinomesh_active_plugin_v1";

const LEGACY_SAMPLE_NAME_PATTERNS = [
  /kling\s*ai/i,
  /dreamina/i,
  /seedance/i,
  /comfyui\s*\/\s*외부\s*gpu/i,
  /runway\s*무료/i,
  /luma\s*무료/i,
  /hailuo\s*무료/i,
];

function isUnconfiguredLegacySample(plugin: AiPlugin): boolean {
  if ((BUILTIN_FREE_API_PLUGIN_IDS as readonly string[]).includes(plugin.id)) {
    return false;
  }
  const conn = getPluginConnectionInfo(plugin);
  // Keep any custom plugin that actually has a valid remote HTTPS external endpoint configured
  if (conn.isConnected) {
    return false;
  }
  // Remove unconfigured / local-only legacy placeholder templates (Kling AI 무료 크레딧, Dreamina, localhost ComfyUI, etc.)
  if (
    plugin.id === "dreamina-seedance" ||
    plugin.id === "comfyui-local" ||
    plugin.id.startsWith("kling") ||
    LEGACY_SAMPLE_NAME_PATTERNS.some((re) => re.test(plugin.name))
  ) {
    return true;
  }
  return false;
}

export function loadPlugins(fallback: AiPlugin[]): AiPlugin[] {
  try {
    const raw = localStorage.getItem(PLUGINS_KEY);
    if (!raw) return fallback;
    const parsed = JSON.parse(raw);
    if (!Array.isArray(parsed) || parsed.length === 0) return fallback;

    const stored = (parsed as AiPlugin[]).filter(
      (item) => !isUnconfiguredLegacySample(item)
    );

    // Ensure all 4 built-in real AI engines are always present
    const missingBuiltins = fallback.filter(
      (def) =>
        (BUILTIN_FREE_API_PLUGIN_IDS as readonly string[]).includes(def.id) &&
        !stored.some((item) => item.id === def.id)
    );

    const merged = [...missingBuiltins, ...stored];
    return merged.length > 0 ? merged : fallback;
  } catch {
    return fallback;
  }
}

export function savePlugins(plugins: AiPlugin[]): void {
  try {
    localStorage.setItem(PLUGINS_KEY, JSON.stringify(plugins));
  } catch {
    // Ignore storage errors
  }
}

export function loadActivePluginId(fallback: string): string {
  try {
    const raw = localStorage.getItem(ACTIVE_PLUGIN_KEY);
    return raw && raw.trim() ? raw.trim() : fallback;
  } catch {
    return fallback;
  }
}

export function saveActivePluginId(pluginId: string): void {
  try {
    localStorage.setItem(ACTIVE_PLUGIN_KEY, pluginId);
  } catch {
    // Ignore storage errors
  }
}

export function loadRunLogs(fallback: PluginRunLog[]): PluginRunLog[] {
  try {
    const raw = localStorage.getItem(LOGS_KEY);
    if (!raw) return fallback;
    const parsed = JSON.parse(raw);
    if (!Array.isArray(parsed)) return fallback;
    return parsed as PluginRunLog[];
  } catch {
    return fallback;
  }
}

export function saveRunLogs(logs: PluginRunLog[]): void {
  try {
    localStorage.setItem(LOGS_KEY, JSON.stringify(logs.slice(0, 100)));
  } catch {
    // Ignore storage errors
  }
}
