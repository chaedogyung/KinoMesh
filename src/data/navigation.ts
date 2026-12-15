export type VideoSubMenuId =
  | "video-image-to-video"
  | "video-text-to-video"
  | "video-composite"
  | "video-transform";

export type AppMenuId = "plugins" | VideoSubMenuId;

export interface VideoSubMenuItem {
  id: VideoSubMenuId;
  label: string;
  summary: string;
}

export const VIDEO_SUBMENU_ITEMS: VideoSubMenuItem[] = [
  {
    id: "video-image-to-video",
    label: "이미지 → 영상 변환",
    summary:
      "업로드한 정지 이미지에 움직임과 카메라 연출을 더해 자연스러운 AI 영상으로 변환하는 메뉴입니다.",
  },
  {
    id: "video-text-to-video",
    label: "텍스트 → 영상 생성",
    summary:
      "장면 설명 프롬프트만으로 처음부터 새로운 AI 영상을 생성하는 메뉴입니다.",
  },
  {
    id: "video-composite",
    label: "AI 영상 합성",
    summary:
      "인물·배경·소품 이미지나 여러 영상 클립을 AI로 자연스럽게 결합해 새 장면을 만드는 메뉴입니다.",
  },
  {
    id: "video-transform",
    label: "기존 영상 변환 · 편집",
    summary:
      "이미 가지고 있는 영상을 불러와 화풍 변경, 장면 교체, 요소 수정 등 AI 기반으로 다시 바꾸는 메뉴입니다.",
  },
];

export function isVideoSubMenu(menu: AppMenuId): menu is VideoSubMenuId {
  return menu !== "plugins";
}

export function getVideoSubMenuMeta(
  id: VideoSubMenuId
): VideoSubMenuItem {
  return (
    VIDEO_SUBMENU_ITEMS.find((item) => item.id === id) ??
    VIDEO_SUBMENU_ITEMS[0]
  );
}
