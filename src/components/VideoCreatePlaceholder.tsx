import { ArrowLeft, FileText, Image, Layers, Wand2 } from "lucide-react";
import { getVideoSubMenuMeta, type VideoSubMenuId } from "../data/navigation";

interface VideoCreatePlaceholderProps {
  subMenuId: VideoSubMenuId;
  onGoToPlugins: () => void;
}

const SUBMENU_ICONS: Record<VideoSubMenuId, typeof Image> = {
  "video-image-to-video": Image,
  "video-text-to-video": FileText,
  "video-composite": Layers,
  "video-transform": Wand2,
};

export function VideoCreatePlaceholder({
  subMenuId,
  onGoToPlugins,
}: VideoCreatePlaceholderProps) {
  const meta = getVideoSubMenuMeta(subMenuId);
  const Icon = SUBMENU_ICONS[subMenuId];

  return (
    <section
      aria-label={`${meta.label} 준비 중`}
      className="flex min-h-[calc(100vh-10rem)] items-center justify-center"
    >
      <div className="w-full max-w-md rounded-xl border border-white/[0.08] bg-[#121216] p-8 text-center">
        <div className="mx-auto flex h-12 w-12 items-center justify-center rounded-xl border border-white/[0.08] bg-[#18181D] text-amber-400">
          <Icon className="h-5 w-5" />
        </div>

        <p className="mt-4 text-xs font-medium text-zinc-500">영상 만들기</p>

        <h1 className="mt-1 font-display text-xl font-semibold tracking-tight text-zinc-100">
          {meta.label}
        </h1>

        <p className="mt-2.5 text-sm leading-relaxed text-zinc-400">
          {meta.summary}
        </p>

        <p className="mt-2 text-xs text-zinc-500">
          기능은 다음 단계에서 순차적으로 구현될 예정입니다.
        </p>

        <div className="mt-6">
          <button
            type="button"
            onClick={onGoToPlugins}
            className="inline-flex items-center gap-2 rounded-lg border border-white/[0.12] bg-[#18181D] px-4 py-2.5 text-xs font-medium text-zinc-200 hover:bg-[#22222A] hover:text-zinc-100 transition-colors cursor-pointer"
          >
            <ArrowLeft className="h-3.5 w-3.5" />
            AI 생성 플러그인 및 토큰 가드로 이동
          </button>
        </div>
      </div>
    </section>
  );
}
