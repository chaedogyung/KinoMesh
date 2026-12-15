import type { UploadedSourceImage } from "../types/video";

export const MAX_UPLOAD_IMAGES = 6;

function loadImageElement(src: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error("이미지를 불러올 수 없습니다."));
    img.src = src;
  });
}

function resizeImageToBase64(
  img: HTMLImageElement,
  maxSide: number
): { base64Data: string; mimeType: string } {
  const naturalW = img.naturalWidth || img.width || 1280;
  const naturalH = img.naturalHeight || img.height || 720;
  const scale = Math.min(1, maxSide / Math.max(naturalW, naturalH));
  const targetW = Math.max(1, Math.round(naturalW * scale));
  const targetH = Math.max(1, Math.round(naturalH * scale));

  const canvas = document.createElement("canvas");
  canvas.width = targetW;
  canvas.height = targetH;
  const ctx = canvas.getContext("2d");
  if (!ctx) {
    throw new Error("브라우저 캔버스 컨텍스트를 초기화할 수 없습니다.");
  }
  ctx.drawImage(img, 0, 0, targetW, targetH);

  const mimeType = "image/jpeg";
  const dataUrl = canvas.toDataURL(mimeType, 0.86);
  const commaIdx = dataUrl.indexOf(",");
  const base64Data = commaIdx >= 0 ? dataUrl.slice(commaIdx + 1) : dataUrl;
  return { base64Data, mimeType };
}

export async function processUploadedImageFiles(
  files: FileList | File[],
  existingCount: number
): Promise<{
  added: UploadedSourceImage[];
  skippedOverLimit: number;
  skippedInvalid: number;
}> {
  const fileArray = Array.from(files);
  const availableSlots = Math.max(0, MAX_UPLOAD_IMAGES - existingCount);

  const imageFiles = fileArray.filter((f) => f.type.startsWith("image/"));
  const skippedInvalid = fileArray.length - imageFiles.length;
  const accepted = imageFiles.slice(0, availableSlots);
  const skippedOverLimit = Math.max(0, imageFiles.length - accepted.length);

  const added: UploadedSourceImage[] = [];

  for (const file of accepted) {
    const previewUrl = URL.createObjectURL(file);
    try {
      const imgEl = await loadImageElement(previewUrl);
      const { base64Data, mimeType } = resizeImageToBase64(imgEl, 960);

      added.push({
        id: `img-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
        fileName: file.name,
        mimeType: file.type || "image/png",
        sizeBytes: file.size,
        previewUrl,
        aiBase64Data: base64Data,
        aiMimeType: mimeType,
        width: imgEl.naturalWidth || imgEl.width,
        height: imgEl.naturalHeight || imgEl.height,
      });
    } catch {
      URL.revokeObjectURL(previewUrl);
    }
  }

  return { added, skippedOverLimit, skippedInvalid };
}

export function formatFileSize(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(0)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}
