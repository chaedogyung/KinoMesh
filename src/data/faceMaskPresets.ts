export type FaceMaskPresetId =
  | "kitsune-fox"
  | "cute-cat"
  | "cyber-visor"
  | "retro-robot"
  | "teddy-bear"
  | "star-shades"
  | "royal-crown"
  | "pixel-mosaic";

export type FaceMaskAnchor = "face" | "eyes" | "forehead";

export interface FaceMaskPreset {
  id: FaceMaskPresetId;
  nameKo: string;
  categoryKo: string;
  anchor: FaceMaskAnchor;
  defaultScalePct: number;
  defaultOffsetYPct: number;
  svgDataUrl: string;
}

function encodeSvg(svg: string): string {
  return `data:image/svg+xml;charset=utf-8,${encodeURIComponent(
    svg.replace(/\s+/g, " ").trim()
  )}`;
}

export const FACE_MASK_PRESETS: FaceMaskPreset[] = [
  {
    id: "kitsune-fox",
    nameKo: "여우 가면",
    categoryKo: "일러스트 가면",
    anchor: "face",
    defaultScalePct: 125,
    defaultOffsetYPct: -6,
    svgDataUrl: encodeSvg(`
      <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 240 240">
        <path d="M44 96 L28 24 L94 64 Z" fill="#F8FAFC" stroke="#18181B" stroke-width="6" stroke-linejoin="round"/>
        <path d="M196 96 L212 24 L146 64 Z" fill="#F8FAFC" stroke="#18181B" stroke-width="6" stroke-linejoin="round"/>
        <path d="M52 84 L42 42 L82 68 Z" fill="#EF4444"/>
        <path d="M188 84 L198 42 L158 68 Z" fill="#EF4444"/>
        <path d="M38 112 C38 66, 80 54, 120 54 C160 54, 202 66, 202 112 C202 162, 162 214, 120 222 C78 214, 38 162, 38 112 Z" fill="#F8FAFC" stroke="#18181B" stroke-width="6"/>
        <path d="M120 68 L132 88 L120 100 L108 88 Z" fill="#EF4444"/>
        <path d="M54 118 Q80 102 104 118 Q80 128 54 118 Z" fill="#18181B"/>
        <path d="M186 118 Q160 102 136 118 Q160 128 186 118 Z" fill="#18181B"/>
        <path d="M50 112 Q78 92 106 110" fill="none" stroke="#EF4444" stroke-width="5" stroke-linecap="round"/>
        <path d="M190 112 Q162 92 134 110" fill="none" stroke="#EF4444" stroke-width="5" stroke-linecap="round"/>
        <path d="M56 144 Q74 148 86 156" fill="none" stroke="#EF4444" stroke-width="4.5" stroke-linecap="round"/>
        <path d="M62 158 Q78 162 88 168" fill="none" stroke="#EF4444" stroke-width="4" stroke-linecap="round"/>
        <path d="M184 144 Q166 148 154 156" fill="none" stroke="#EF4444" stroke-width="4.5" stroke-linecap="round"/>
        <path d="M178 158 Q162 162 152 168" fill="none" stroke="#EF4444" stroke-width="4" stroke-linecap="round"/>
        <path d="M111 164 L129 164 L120 175 Z" fill="#18181B"/>
        <path d="M100 184 Q120 198 140 184" fill="none" stroke="#EF4444" stroke-width="5" stroke-linecap="round"/>
      </svg>
    `),
  },
  {
    id: "cute-cat",
    nameKo: "고양이 캐릭터",
    categoryKo: "일러스트 가면",
    anchor: "face",
    defaultScalePct: 122,
    defaultOffsetYPct: -6,
    svgDataUrl: encodeSvg(`
      <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 240 240">
        <path d="M48 96 L36 28 L96 64 Z" fill="#FDE68A" stroke="#18181B" stroke-width="6" stroke-linejoin="round"/>
        <path d="M192 96 L204 28 L144 64 Z" fill="#FDE68A" stroke="#18181B" stroke-width="6" stroke-linejoin="round"/>
        <path d="M54 84 L48 44 L84 68 Z" fill="#FDA4AF"/>
        <path d="M186 84 L192 44 L156 68 Z" fill="#FDA4AF"/>
        <ellipse cx="120" cy="134" rx="84" ry="74" fill="#FEF3C7" stroke="#18181B" stroke-width="6"/>
        <path d="M108 62 L104 84 M120 60 L120 88 M132 62 L136 84" stroke="#D97706" stroke-width="6" stroke-linecap="round"/>
        <ellipse cx="86" cy="126" rx="13" ry="15" fill="#18181B"/>
        <ellipse cx="154" cy="126" rx="13" ry="15" fill="#18181B"/>
        <circle cx="82" cy="121" r="4.5" fill="#FFFFFF"/>
        <circle cx="150" cy="121" r="4.5" fill="#FFFFFF"/>
        <ellipse cx="64" cy="148" rx="14" ry="8" fill="#FDA4AF" opacity="0.75"/>
        <ellipse cx="176" cy="148" rx="14" ry="8" fill="#FDA4AF" opacity="0.75"/>
        <path d="M112 146 L128 146 L120 155 Z" fill="#FB7185"/>
        <path d="M100 164 Q110 176 120 164 Q130 176 140 164" fill="none" stroke="#18181B" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"/>
        <path d="M26 138 L62 142 M24 154 L60 154 M178 142 L214 138 M180 154 L216 154" stroke="#18181B" stroke-width="4.5" stroke-linecap="round"/>
      </svg>
    `),
  },
  {
    id: "teddy-bear",
    nameKo: "곰돌이 마스크",
    categoryKo: "캐릭터",
    anchor: "face",
    defaultScalePct: 125,
    defaultOffsetYPct: -4,
    svgDataUrl: encodeSvg(`
      <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 240 240">
        <circle cx="58" cy="64" r="30" fill="#B45309" stroke="#18181B" stroke-width="6"/>
        <circle cx="182" cy="64" r="30" fill="#B45309" stroke="#18181B" stroke-width="6"/>
        <circle cx="58" cy="64" r="15" fill="#FDE68A"/>
        <circle cx="182" cy="64" r="15" fill="#FDE68A"/>
        <ellipse cx="120" cy="134" rx="84" ry="78" fill="#D97706" stroke="#18181B" stroke-width="6"/>
        <ellipse cx="120" cy="154" rx="40" ry="30" fill="#FEF3C7"/>
        <circle cx="86" cy="118" r="11" fill="#18181B"/>
        <circle cx="154" cy="118" r="11" fill="#18181B"/>
        <circle cx="83" cy="114" r="3.5" fill="#FFFFFF"/>
        <circle cx="151" cy="114" r="3.5" fill="#FFFFFF"/>
        <ellipse cx="120" cy="144" rx="14" ry="10" fill="#18181B"/>
        <path d="M120 154 L120 166 M106 168 Q120 178 134 168" fill="none" stroke="#18181B" stroke-width="5" stroke-linecap="round"/>
      </svg>
    `),
  },
  {
    id: "retro-robot",
    nameKo: "로봇 헬멧",
    categoryKo: "캐릭터",
    anchor: "face",
    defaultScalePct: 124,
    defaultOffsetYPct: -4,
    svgDataUrl: encodeSvg(`
      <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 240 240">
        <line x1="120" y1="22" x2="120" y2="54" stroke="#94A3B8" stroke-width="7" stroke-linecap="round"/>
        <circle cx="120" cy="20" r="12" fill="#F59E0B" stroke="#18181B" stroke-width="5"/>
        <rect x="24" y="108" width="18" height="44" rx="8" fill="#64748B" stroke="#18181B" stroke-width="5"/>
        <rect x="198" y="108" width="18" height="44" rx="8" fill="#64748B" stroke="#18181B" stroke-width="5"/>
        <rect x="42" y="54" width="156" height="154" rx="34" fill="#CBD5E1" stroke="#18181B" stroke-width="6"/>
        <rect x="60" y="84" width="120" height="58" rx="16" fill="#0F172A" stroke="#334155" stroke-width="4"/>
        <circle cx="94" cy="113" r="14" fill="#38BDF8"/>
        <circle cx="146" cy="113" r="14" fill="#38BDF8"/>
        <circle cx="90" cy="109" r="4" fill="#E0F2FE"/>
        <circle cx="142" cy="109" r="4" fill="#E0F2FE"/>
        <rect x="78" y="160" width="84" height="26" rx="8" fill="#1E293B"/>
        <line x1="98" y1="160" x2="98" y2="186" stroke="#64748B" stroke-width="4"/>
        <line x1="120" y1="160" x2="120" y2="186" stroke="#64748B" stroke-width="4"/>
        <line x1="142" y1="160" x2="142" y2="186" stroke="#64748B" stroke-width="4"/>
      </svg>
    `),
  },
  {
    id: "cyber-visor",
    nameKo: "사이버 바이저",
    categoryKo: "액세서리",
    anchor: "eyes",
    defaultScalePct: 118,
    defaultOffsetYPct: 0,
    svgDataUrl: encodeSvg(`
      <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 260 110">
        <defs>
          <linearGradient id="visorGrad" x1="0" y1="0" x2="1" y2="1">
            <stop offset="0%" stop-color="#0EA5E9" stop-opacity="0.92"/>
            <stop offset="50%" stop-color="#6366F1" stop-opacity="0.92"/>
            <stop offset="100%" stop-color="#F59E0B" stop-opacity="0.92"/>
          </linearGradient>
        </defs>
        <path d="M16 32 L54 20 L206 20 L244 32 L234 78 L164 88 L130 70 L96 88 L26 78 Z" fill="url(#visorGrad)" stroke="#F8FAFC" stroke-width="5" stroke-linejoin="round"/>
        <path d="M36 40 L94 34 L76 68 L38 64 Z" fill="#FFFFFF" opacity="0.24"/>
        <line x1="48" y1="54" x2="212" y2="54" stroke="#E0F2FE" stroke-width="3" opacity="0.7"/>
        <circle cx="222" cy="48" r="5" fill="#FDE047"/>
      </svg>
    `),
  },
  {
    id: "star-shades",
    nameKo: "스타 선글라스",
    categoryKo: "액세서리",
    anchor: "eyes",
    defaultScalePct: 116,
    defaultOffsetYPct: 2,
    svgDataUrl: encodeSvg(`
      <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 260 110">
        <rect x="20" y="24" width="96" height="62" rx="18" fill="#18181B" stroke="#F59E0B" stroke-width="6"/>
        <rect x="144" y="24" width="96" height="62" rx="18" fill="#18181B" stroke="#F59E0B" stroke-width="6"/>
        <path d="M116 48 Q130 38 144 48" fill="none" stroke="#F59E0B" stroke-width="7" stroke-linecap="round"/>
        <path d="M38 38 L58 38 L42 66 L32 66 Z" fill="#FFFFFF" opacity="0.25"/>
        <path d="M162 38 L182 38 L166 66 L156 66 Z" fill="#FFFFFF" opacity="0.25"/>
        <polygon points="88,36 92,46 102,46 94,52 97,62 88,56 79,62 82,52 74,46 84,46" fill="#FDE047"/>
        <polygon points="212,36 216,46 226,46 218,52 221,62 212,56 203,62 206,52 198,46 208,46" fill="#FDE047"/>
      </svg>
    `),
  },
  {
    id: "royal-crown",
    nameKo: "골드 왕관",
    categoryKo: "액세서리",
    anchor: "forehead",
    defaultScalePct: 98,
    defaultOffsetYPct: -32,
    svgDataUrl: encodeSvg(`
      <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 240 140">
        <path d="M26 112 L16 40 L76 74 L120 22 L164 74 L224 40 L214 112 Z" fill="#F59E0B" stroke="#18181B" stroke-width="6" stroke-linejoin="round"/>
        <rect x="26" y="104" width="188" height="22" rx="8" fill="#D97706" stroke="#18181B" stroke-width="5"/>
        <circle cx="120" cy="78" r="11" fill="#EF4444" stroke="#FEF3C7" stroke-width="3"/>
        <circle cx="72" cy="88" r="8" fill="#38BDF8" stroke="#FEF3C7" stroke-width="2.5"/>
        <circle cx="168" cy="88" r="8" fill="#38BDF8" stroke="#FEF3C7" stroke-width="2.5"/>
        <circle cx="120" cy="18" r="8" fill="#FEF08A" stroke="#18181B" stroke-width="4"/>
      </svg>
    `),
  },
  {
    id: "pixel-mosaic",
    nameKo: "자동 얼굴 모자이크",
    categoryKo: "익명화",
    anchor: "face",
    defaultScalePct: 112,
    defaultOffsetYPct: 0,
    svgDataUrl: encodeSvg(`
      <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 160 160">
        <rect x="12" y="12" width="136" height="136" rx="28" fill="#18181B" stroke="#52525B" stroke-width="4"/>
        <rect x="28" y="28" width="26" height="26" fill="#52525B"/>
        <rect x="54" y="28" width="26" height="26" fill="#A1A1AA"/>
        <rect x="80" y="28" width="26" height="26" fill="#71717A"/>
        <rect x="106" y="28" width="26" height="26" fill="#3F3F46"/>
        <rect x="28" y="54" width="26" height="26" fill="#71717A"/>
        <rect x="54" y="54" width="26" height="26" fill="#D4D4D8"/>
        <rect x="80" y="54" width="26" height="26" fill="#A1A1AA"/>
        <rect x="106" y="54" width="26" height="26" fill="#52525B"/>
        <rect x="28" y="80" width="26" height="26" fill="#3F3F46"/>
        <rect x="54" y="80" width="26" height="26" fill="#71717A"/>
        <rect x="80" y="80" width="26" height="26" fill="#D4D4D8"/>
        <rect x="106" y="80" width="26" height="26" fill="#71717A"/>
        <rect x="28" y="106" width="26" height="26" fill="#52525B"/>
        <rect x="54" y="106" width="26" height="26" fill="#3F3F46"/>
        <rect x="80" y="106" width="26" height="26" fill="#71717A"/>
        <rect x="106" y="106" width="26" height="26" fill="#52525B"/>
      </svg>
    `),
  },
];

export function getFaceMaskPreset(id: FaceMaskPresetId): FaceMaskPreset {
  return (
    FACE_MASK_PRESETS.find((p) => p.id === id) ?? FACE_MASK_PRESETS[0]
  );
}
