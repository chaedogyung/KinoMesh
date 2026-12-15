import { Menu, Plus } from "lucide-react";
import {
  getVideoSubMenuMeta,
  isVideoSubMenu,
  type AppMenuId,
} from "../data/navigation";

interface ContextHeaderProps {
  activeMenu: AppMenuId;
  onOpenMobileMenu: () => void;
  onOpenAddPlugin: () => void;
}

export function ContextHeader({
  activeMenu,
  onOpenMobileMenu,
  onOpenAddPlugin,
}: ContextHeaderProps) {
  const videoSub = isVideoSubMenu(activeMenu)
    ? getVideoSubMenuMeta(activeMenu)
    : null;

  return (
    <header className="sticky top-0 z-30 h-14 shrink-0 border-b border-white/[0.08] bg-[#09090B]/95 backdrop-blur-md">
      <div className="flex h-full items-center justify-between gap-4 px-5 sm:px-6">
        {/* Left: Mobile Drawer Toggle + Breadcrumb */}
        <div className="flex min-w-0 items-center gap-3">
          <button
            type="button"
            onClick={onOpenMobileMenu}
            aria-label="메뉴 열기"
            className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg border border-white/[0.1] bg-[#121216] text-zinc-300 hover:bg-[#18181D] hover:text-zinc-100 lg:hidden cursor-pointer"
          >
            <Menu className="h-4 w-4" />
          </button>

          <div className="flex min-w-0 items-center gap-2 text-sm">
            <span className="hidden text-zinc-500 sm:inline whitespace-nowrap">
              KinoMesh
            </span>
            <span className="hidden text-zinc-600 sm:inline">/</span>

            {videoSub ? (
              <>
                <span className="hidden text-zinc-400 md:inline whitespace-nowrap">
                  영상 만들기
                </span>
                <span className="hidden text-zinc-600 md:inline">/</span>
                <span className="truncate font-medium text-zinc-100">
                  {videoSub.label}
                </span>
              </>
            ) : (
              <span className="truncate font-medium text-zinc-100">
                AI 생성 플러그인 및 토큰 가드
              </span>
            )}
          </div>
        </div>

        {/* Right: Contextual Primary Action */}
        <div className="shrink-0">
          {activeMenu === "plugins" && (
            <button
              type="button"
              onClick={onOpenAddPlugin}
              className="inline-flex items-center gap-1.5 rounded-lg bg-amber-500 px-3.5 py-2 text-xs font-semibold text-zinc-950 hover:bg-amber-400 active:scale-[0.98] transition-all whitespace-nowrap shrink-0 cursor-pointer"
            >
              <Plus className="h-3.5 w-3.5" />
              플러그인 추가
            </button>
          )}
        </div>
      </div>
    </header>
  );
}
