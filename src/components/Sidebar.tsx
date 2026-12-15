import { useEffect, useState } from "react";
import {
  ChevronDown,
  FileText,
  Film,
  Image,
  Layers,
  SlidersHorizontal,
  Wand2,
  X,
} from "lucide-react";
import {
  VIDEO_SUBMENU_ITEMS,
  isVideoSubMenu,
  type AppMenuId,
  type VideoSubMenuId,
} from "../data/navigation";

interface SidebarProps {
  activeMenu: AppMenuId;
  mobileOpen: boolean;
  onSelectMenu: (menu: AppMenuId) => void;
  onCloseMobile: () => void;
}

const SUBMENU_ICONS: Record<VideoSubMenuId, typeof Image> = {
  "video-image-to-video": Image,
  "video-text-to-video": FileText,
  "video-composite": Layers,
  "video-transform": Wand2,
};

export function Sidebar({
  activeMenu,
  mobileOpen,
  onSelectMenu,
  onCloseMobile,
}: SidebarProps) {
  const [videoDropdownOpen, setVideoDropdownOpen] = useState<boolean>(() =>
    isVideoSubMenu(activeMenu)
  );

  useEffect(() => {
    if (isVideoSubMenu(activeMenu)) {
      setVideoDropdownOpen(true);
    }
  }, [activeMenu]);

  const isAnyVideoSubActive = isVideoSubMenu(activeMenu);
  const isExpanded = videoDropdownOpen;

  function handleSelectDestination(menu: AppMenuId) {
    onSelectMenu(menu);
    if (isVideoSubMenu(menu)) {
      setVideoDropdownOpen(true);
    }
    onCloseMobile();
  }

  const navContent = (
    <div className="flex h-full flex-col bg-[#121216]">
      {/* Brand Header */}
      <div className="flex h-14 shrink-0 items-center justify-between border-b border-white/[0.08] px-5">
        <button
          type="button"
          onClick={() => handleSelectDestination("plugins")}
          className="font-display text-lg font-bold tracking-tight text-zinc-100 whitespace-nowrap hover:text-amber-400 transition-colors cursor-pointer"
        >
          KinoMesh
        </button>

        <button
          type="button"
          onClick={onCloseMobile}
          aria-label="메뉴 닫기"
          className="flex h-8 w-8 items-center justify-center rounded-lg text-zinc-400 hover:bg-white/[0.06] hover:text-zinc-100 lg:hidden cursor-pointer"
        >
          <X className="h-4 w-4" />
        </button>
      </div>

      {/* Primary Navigation */}
      <nav aria-label="주 메뉴" className="flex-1 space-y-1 overflow-y-auto p-3">
        {/* Menu 1: AI 생성 플러그인 및 토큰 가드 */}
        <button
          type="button"
          aria-current={activeMenu === "plugins" ? "page" : undefined}
          onClick={() => handleSelectDestination("plugins")}
          className={`flex w-full items-center gap-2.5 rounded-lg px-3 py-2.5 text-left text-[13px] leading-snug transition-colors cursor-pointer ${
            activeMenu === "plugins"
              ? "bg-[#1E1E26] font-semibold text-zinc-100"
              : "font-medium text-zinc-400 hover:bg-white/[0.04] hover:text-zinc-200"
          }`}
        >
          <SlidersHorizontal
            className={`h-4 w-4 shrink-0 ${
              activeMenu === "plugins" ? "text-amber-400" : "text-zinc-500"
            }`}
          />
          <span className="truncate">AI 생성 플러그인 및 토큰 가드</span>
        </button>

        {/* Menu 2: 영상 만들기 (Dropdown Parent) */}
        <div className="pt-0.5">
          <button
            type="button"
            aria-expanded={isExpanded}
            aria-controls="video-create-submenu"
            onClick={() => setVideoDropdownOpen((prev) => !prev)}
            className={`flex w-full items-center justify-between gap-2 rounded-lg px-3 py-2.5 text-left text-[13px] leading-snug transition-colors cursor-pointer ${
              isAnyVideoSubActive
                ? "bg-white/[0.04] font-semibold text-zinc-100"
                : "font-medium text-zinc-400 hover:bg-white/[0.04] hover:text-zinc-200"
            }`}
          >
            <span className="flex min-w-0 items-center gap-2.5">
              <Film
                className={`h-4 w-4 shrink-0 ${
                  isAnyVideoSubActive ? "text-amber-400" : "text-zinc-500"
                }`}
              />
              <span className="truncate">영상 만들기</span>
            </span>
            <ChevronDown
              className={`h-4 w-4 shrink-0 text-zinc-500 transition-transform duration-150 ${
                isExpanded ? "rotate-180 text-zinc-300" : ""
              }`}
            />
          </button>

          {/* Dropdown Submenu List */}
          {isExpanded && (
            <div
              id="video-create-submenu"
              className="mt-1 ml-4 space-y-0.5 border-l border-white/[0.08] pl-2.5"
            >
              {VIDEO_SUBMENU_ITEMS.map((sub) => {
                const SubIcon = SUBMENU_ICONS[sub.id];
                const isSubActive = activeMenu === sub.id;
                return (
                  <button
                    key={sub.id}
                    type="button"
                    aria-current={isSubActive ? "page" : undefined}
                    onClick={() => handleSelectDestination(sub.id)}
                    className={`flex w-full items-center gap-2.5 rounded-lg px-2.5 py-2 text-left text-[13px] leading-snug transition-colors cursor-pointer ${
                      isSubActive
                        ? "bg-[#1E1E26] font-semibold text-zinc-100"
                        : "font-medium text-zinc-400 hover:bg-white/[0.04] hover:text-zinc-200"
                    }`}
                  >
                    <SubIcon
                      className={`h-3.5 w-3.5 shrink-0 ${
                        isSubActive ? "text-amber-400" : "text-zinc-500"
                      }`}
                    />
                    <span className="truncate">{sub.label}</span>
                  </button>
                );
              })}
            </div>
          )}
        </div>
      </nav>
    </div>
  );

  return (
    <>
      {/* Desktop Fixed Left Sidebar */}
      <aside className="hidden lg:block lg:w-[260px] lg:shrink-0 lg:border-r lg:border-white/[0.08]">
        <div className="sticky top-0 h-screen">{navContent}</div>
      </aside>

      {/* Mobile Drawer Overlay */}
      {mobileOpen && (
        <div
          className="fixed inset-0 z-50 flex lg:hidden"
          role="dialog"
          aria-modal="true"
        >
          <div
            className="fixed inset-0 bg-black/70 backdrop-blur-xs"
            onClick={onCloseMobile}
          />
          <aside className="relative z-10 w-[260px] max-w-[82vw] border-r border-white/[0.08] shadow-2xl">
            {navContent}
          </aside>
        </div>
      )}
    </>
  );
}
