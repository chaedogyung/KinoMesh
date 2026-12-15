import {
  FaceLandmarker,
  FilesetResolver,
  type NormalizedLandmark,
} from "@mediapipe/tasks-vision";
import type {
  CompositeProgress,
  FaceSwapSettings,
  PromptVisualRecipe,
} from "../types/composite";
import {
  applyPromptGradeToCanvas,
  isPromptRecipeNonNeutral,
} from "./promptVideoGrader";

let imageFaceLandmarkerPromise: Promise<FaceLandmarker> | null = null;
let videoFaceLandmarkerPromise: Promise<FaceLandmarker> | null = null;

async function createFaceLandmarker(
  runningMode: "IMAGE" | "VIDEO",
  numFaces: number
): Promise<FaceLandmarker> {
  const vision = await FilesetResolver.forVisionTasks("/mediapipe/wasm");

  const common = {
    runningMode,
    numFaces,
    minFaceDetectionConfidence: 0.35,
    minFacePresenceConfidence: 0.35,
    minTrackingConfidence: 0.35,
    outputFaceBlendshapes: false,
    outputFacialTransformationMatrixes: false,
  } as const;

  try {
    return await FaceLandmarker.createFromOptions(vision, {
      baseOptions: {
        modelAssetPath: "/api/mediapipe/face_landmarker.task",
        delegate: "GPU",
      },
      ...common,
    });
  } catch {
    return await FaceLandmarker.createFromOptions(vision, {
      baseOptions: {
        modelAssetPath: "/api/mediapipe/face_landmarker.task",
        delegate: "CPU",
      },
      ...common,
    });
  }
}

function getImageFaceLandmarker(): Promise<FaceLandmarker> {
  if (!imageFaceLandmarkerPromise) {
    imageFaceLandmarkerPromise = createFaceLandmarker("IMAGE", 3).catch((err) => {
      imageFaceLandmarkerPromise = null;
      throw err;
    });
  }
  return imageFaceLandmarkerPromise;
}

function getVideoFaceLandmarker(): Promise<FaceLandmarker> {
  if (!videoFaceLandmarkerPromise) {
    videoFaceLandmarkerPromise = createFaceLandmarker("VIDEO", 3).catch((err) => {
      videoFaceLandmarkerPromise = null;
      throw err;
    });
  }
  return videoFaceLandmarkerPromise;
}

/**
 * Inner-face mask perimeter that stops at the upper eyebrow ridge (EXCLUDING hairline & bangs)
 * and follows the inner cheek/jawline/chin contour so hair, ears, and background never bleed.
 */
const INNER_FACE_BROW_TOP_INDICES = [
  70, 63, 105, 66, 107, 9, 336, 296, 334, 293, 300,
];

const INNER_FACE_JAW_INDICES = [
  356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149,
  150, 136, 172, 58, 132, 93, 234, 127,
];

interface Point2D {
  x: number;
  y: number;
}

interface CoreAnchors {
  leftEye: Point2D;
  rightEye: Point2D;
  noseTip: Point2D;
  leftMouth: Point2D;
  rightMouth: Point2D;
  yawRatio: number; // -1..1 (0 = frontal)
}

interface ChannelStats {
  meanR: number;
  meanG: number;
  meanB: number;
  stdR: number;
  stdG: number;
  stdB: number;
}

function loadHtmlImage(src: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error("이미지를 불러오지 못했습니다."));
    img.src = src;
  });
}

function avgLandmarks(
  landmarks: NormalizedLandmark[],
  indices: number[],
  w: number,
  h: number
): Point2D {
  let x = 0;
  let y = 0;
  for (const idx of indices) {
    x += landmarks[idx].x * w;
    y += landmarks[idx].y * h;
  }
  return { x: x / indices.length, y: y / indices.length };
}

function extractCoreAnchors(
  landmarks: NormalizedLandmark[],
  w: number,
  h: number
): CoreAnchors {
  const leftEye = avgLandmarks(landmarks, [33, 133, 159, 145], w, h);
  const rightEye = avgLandmarks(landmarks, [362, 263, 386, 374], w, h);
  const noseTip = { x: landmarks[1].x * w, y: landmarks[1].y * h };
  const leftMouth = { x: landmarks[61].x * w, y: landmarks[61].y * h };
  const rightMouth = { x: landmarks[291].x * w, y: landmarks[291].y * h };

  const leftCheekX = landmarks[234].x * w;
  const rightCheekX = landmarks[454].x * w;
  const cheekSpan = Math.max(1, Math.abs(rightCheekX - leftCheekX));
  const cheekMidX = (leftCheekX + rightCheekX) / 2;
  const yawRatio = Math.max(
    -0.6,
    Math.min(0.6, (noseTip.x - cheekMidX) / (cheekSpan * 0.5))
  );

  return { leftEye, rightEye, noseTip, leftMouth, rightMouth, yawRatio };
}

/**
 * Compute optimal 2D similarity transform (scale + rotation + translation)
 * mapping source 5 core anchors -> target 5 core anchors via Procrustes least-squares.
 * Preserves the source person's true facial proportions without alien stretching.
 */
function computeProcrustesSimilarity(
  src: CoreAnchors,
  dst: CoreAnchors
): { a: number; b: number; tx: number; ty: number; scale: number } {
  const srcPts = [
    src.leftEye,
    src.rightEye,
    src.noseTip,
    src.leftMouth,
    src.rightMouth,
  ];
  const dstPts = [
    dst.leftEye,
    dst.rightEye,
    dst.noseTip,
    dst.leftMouth,
    dst.rightMouth,
  ];
  // Higher weight on eyes & nose so gaze and eye line lock accurately
  const weights = [2.2, 2.2, 1.5, 1.1, 1.1];
  let wSum = 0;
  let sxm = 0;
  let sym = 0;
  let dxm = 0;
  let dym = 0;

  for (let i = 0; i < srcPts.length; i++) {
    const wt = weights[i];
    wSum += wt;
    sxm += srcPts[i].x * wt;
    sym += srcPts[i].y * wt;
    dxm += dstPts[i].x * wt;
    dym += dstPts[i].y * wt;
  }
  sxm /= wSum;
  sym /= wSum;
  dxm /= wSum;
  dym /= wSum;

  let denom = 0;
  let numA = 0;
  let numB = 0;
  for (let i = 0; i < srcPts.length; i++) {
    const wt = weights[i];
    const sx = srcPts[i].x - sxm;
    const sy = srcPts[i].y - sym;
    const dx = dstPts[i].x - dxm;
    const dy = dstPts[i].y - dym;
    denom += wt * (sx * sx + sy * sy);
    numA += wt * (sx * dx + sy * dy);
    numB += wt * (sx * dy - sy * dx);
  }

  const safeDenom = Math.max(1e-4, denom);
  const a = numA / safeDenom;
  const b = numB / safeDenom;
  const scale = Math.hypot(a, b);
  const tx = dxm - (a * sxm - b * sym);
  const ty = dym - (b * sxm + a * sym);

  return { a, b, tx, ty, scale };
}

/**
 * Builds an inner-face mask polygon that stops cleanly right at/above the eyebrows
 * (excluding bangs/hairline) and stays safely inside the cheeks & jawline.
 */
function buildInnerFaceMaskPolygon(
  landmarks: NormalizedLandmark[],
  w: number,
  h: number
): { pts: Point2D[]; cx: number; cy: number; minX: number; minY: number; maxX: number; maxY: number } {
  const nose = { x: landmarks[1].x * w, y: landmarks[1].y * h };
  const leftEye = avgLandmarks(landmarks, [33, 133, 159, 145], w, h);
  const rightEye = avgLandmarks(landmarks, [362, 263, 386, 374], w, h);
  const eyeMid = { x: (leftEye.x + rightEye.x) / 2, y: (leftEye.y + rightEye.y) / 2 };
  const chin = { x: landmarks[152].x * w, y: landmarks[152].y * h };

  // Compute face "up" unit vector (from chin toward eyeMid)
  const upDx = eyeMid.x - chin.x;
  const upDy = eyeMid.y - chin.y;
  const upLen = Math.max(1, Math.hypot(upDx, upDy));
  const ux = upDx / upLen;
  const uy = upDy / upLen;

  // Small brow clearance (only ~6% of chin-to-eye height, stays BELOW bangs!)
  const browLift = upLen * 0.055;

  const rawPts: Point2D[] = [];
  for (const idx of INNER_FACE_BROW_TOP_INDICES) {
    rawPts.push({
      x: landmarks[idx].x * w + ux * browLift,
      y: landmarks[idx].y * h + uy * browLift,
    });
  }
  for (const idx of INNER_FACE_JAW_INDICES) {
    rawPts.push({
      x: landmarks[idx].x * w,
      y: landmarks[idx].y * h,
    });
  }

  // Pull cheek/jaw perimeter slightly inward (90%) toward nose center so background & side hair never leak
  const cx = nose.x;
  const cy = (eyeMid.y + chin.y) * 0.5;
  const pts: Point2D[] = rawPts.map((p, i) => {
    const isTopBrow = i < INNER_FACE_BROW_TOP_INDICES.length;
    const inset = isTopBrow ? 0.96 : 0.89;
    return {
      x: cx + (p.x - cx) * inset,
      y: cy + (p.y - cy) * inset,
    };
  });

  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  for (const p of pts) {
    if (p.x < minX) minX = p.x;
    if (p.y < minY) minY = p.y;
    if (p.x > maxX) maxX = p.x;
    if (p.y > maxY) maxY = p.y;
  }

  return { pts, cx, cy, minX, minY, maxX, maxY };
}

function computeMaskedChannelStats(
  imgData: Uint8ClampedArray,
  maskData: Uint8ClampedArray
): ChannelStats {
  let rSum = 0;
  let gSum = 0;
  let bSum = 0;
  let wSum = 0;

  for (let i = 0; i < imgData.length; i += 4) {
    const alpha = maskData[i + 3];
    if (alpha < 140) continue;
    // Skip very dark hair/eye shadow outliers when estimating skin tone
    const lum = 0.299 * imgData[i] + 0.587 * imgData[i + 1] + 0.114 * imgData[i + 2];
    if (lum < 38) continue;
    const wt = alpha / 255;
    rSum += imgData[i] * wt;
    gSum += imgData[i + 1] * wt;
    bSum += imgData[i + 2] * wt;
    wSum += wt;
  }

  if (wSum < 10) {
    return {
      meanR: 165,
      meanG: 135,
      meanB: 120,
      stdR: 30,
      stdG: 26,
      stdB: 24,
    };
  }

  const meanR = rSum / wSum;
  const meanG = gSum / wSum;
  const meanB = bSum / wSum;

  let vr = 0;
  let vg = 0;
  let vb = 0;
  for (let i = 0; i < imgData.length; i += 4) {
    const alpha = maskData[i + 3];
    if (alpha < 140) continue;
    const lum = 0.299 * imgData[i] + 0.587 * imgData[i + 1] + 0.114 * imgData[i + 2];
    if (lum < 38) continue;
    const wt = alpha / 255;
    const dr = imgData[i] - meanR;
    const dg = imgData[i + 1] - meanG;
    const db = imgData[i + 2] - meanB;
    vr += dr * dr * wt;
    vg += dg * dg * wt;
    vb += db * db * wt;
  }

  return {
    meanR,
    meanG,
    meanB,
    stdR: Math.max(8, Math.sqrt(vr / wSum)),
    stdG: Math.max(8, Math.sqrt(vg / wSum)),
    stdB: Math.max(8, Math.sqrt(vb / wSum)),
  };
}

interface PreparedSourceFace {
  canvas: HTMLCanvasElement;
  anchors: CoreAnchors;
}

async function prepareSourceFace(
  faceImageUrl: string,
  landmarker: FaceLandmarker
): Promise<PreparedSourceFace> {
  const img = await loadHtmlImage(faceImageUrl);
  const maxDim = 960;
  const scale = Math.min(
    1,
    maxDim / Math.max(1, img.naturalWidth, img.naturalHeight)
  );
  const w = Math.max(2, Math.round(img.naturalWidth * scale));
  const h = Math.max(2, Math.round(img.naturalHeight * scale));

  const canvas = document.createElement("canvas");
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  if (!ctx) {
    throw new Error("사진 처리 캔버스를 생성하지 못했습니다.");
  }
  ctx.drawImage(img, 0, 0, w, h);

  const detected = landmarker.detect(canvas);
  const landmarks = detected.faceLandmarks?.[0];
  if (!landmarks || landmarks.length < 455) {
    throw new Error(
      "첨부한 인물 사진에서 얼굴을 감지하지 못했습니다. 정면에 가까운 선명한 얼굴 사진을 올려 주세요."
    );
  }

  const anchors = extractCoreAnchors(landmarks, w, h);
  return { canvas, anchors };
}

function smoothLandmarks(
  prev: NormalizedLandmark[] | undefined,
  next: NormalizedLandmark[],
  smoothingPct: number
): NormalizedLandmark[] {
  if (!prev || prev.length !== next.length || smoothingPct <= 0) return next;
  const alpha = Math.max(0.14, Math.min(1, 1 - smoothingPct / 100));
  const out: NormalizedLandmark[] = new Array(next.length);
  for (let i = 0; i < next.length; i++) {
    out[i] = {
      x: prev[i].x + (next[i].x - prev[i].x) * alpha,
      y: prev[i].y + (next[i].y - prev[i].y) * alpha,
      z: prev[i].z + (next[i].z - prev[i].z) * alpha,
      visibility: next[i].visibility,
    };
  }
  return out;
}

interface SwapScratchBuffers {
  alignedCanvas: HTMLCanvasElement;
  alignedCtx: CanvasRenderingContext2D;
  maskCanvas: HTMLCanvasElement;
  maskCtx: CanvasRenderingContext2D;
  srcLowCanvas: HTMLCanvasElement;
  srcLowCtx: CanvasRenderingContext2D;
  dstLowCanvas: HTMLCanvasElement;
  dstLowCtx: CanvasRenderingContext2D;
}

function createSwapScratchBuffers(w: number, h: number): SwapScratchBuffers {
  const mk = (willRead: boolean) => {
    const c = document.createElement("canvas");
    c.width = w;
    c.height = h;
    const ctx = c.getContext("2d", { willReadFrequently: willRead })!;
    return { c, ctx };
  };
  const aligned = mk(true);
  const mask = mk(true);
  const srcLow = mk(true);
  const dstLow = mk(true);
  return {
    alignedCanvas: aligned.c,
    alignedCtx: aligned.ctx,
    maskCanvas: mask.c,
    maskCtx: mask.ctx,
    srcLowCanvas: srcLow.c,
    srcLowCtx: srcLow.ctx,
    dstLowCanvas: dstLow.c,
    dstLowCtx: dstLow.ctx,
  };
}

function compositeSwappedFaceOnFrame(params: {
  outCanvas: HTMLCanvasElement;
  outCtx: CanvasRenderingContext2D;
  width: number;
  height: number;
  sourceFace: PreparedSourceFace;
  targetLandmarks: NormalizedLandmark[];
  settings: FaceSwapSettings;
  scratch: SwapScratchBuffers;
}) {
  const {
    outCanvas,
    outCtx,
    width,
    height,
    sourceFace,
    targetLandmarks,
    settings,
    scratch,
  } = params;

  if (targetLandmarks.length < 455) return;

  const targetAnchors = extractCoreAnchors(targetLandmarks, width, height);
  const maskPoly = buildInnerFaceMaskPolygon(targetLandmarks, width, height);

  const faceW = maskPoly.maxX - maskPoly.minX;
  const faceH = maskPoly.maxY - maskPoly.minY;
  if (faceW < 14 || faceH < 14) return;

  // Proportional soft feathering scaled to face size so edges always melt naturally
  const featherFactor = Math.max(0.25, Math.min(2.2, settings.edgeFeatherPx / 10));
  const adaptiveFeather = Math.max(2.5, Math.min(26, faceW * 0.085 * featherFactor));

  const pad = Math.ceil(adaptiveFeather * 2.5 + 10);
  const bx = Math.max(0, Math.floor(maskPoly.minX - pad));
  const by = Math.max(0, Math.floor(maskPoly.minY - pad));
  const bw = Math.max(1, Math.min(width - bx, Math.ceil(faceW + pad * 2)));
  const bh = Math.max(1, Math.min(height - by, Math.ceil(faceH + pad * 2)));

  const {
    alignedCanvas,
    alignedCtx,
    maskCanvas,
    maskCtx,
    srcLowCanvas,
    srcLowCtx,
    dstLowCanvas,
    dstLowCtx,
  } = scratch;

  // 1. Build soft feathered inner-face mask (excludes hairline & bangs!)
  maskCtx.clearRect(bx, by, bw, bh);
  maskCtx.save();
  maskCtx.filter = `blur(${adaptiveFeather.toFixed(1)}px)`;
  maskCtx.fillStyle = "#ffffff";
  maskCtx.beginPath();
  maskPoly.pts.forEach((p, idx) => {
    if (idx === 0) maskCtx.moveTo(p.x, p.y);
    else maskCtx.lineTo(p.x, p.y);
  });
  maskCtx.closePath();
  maskCtx.fill();
  maskCtx.restore();

  // 2. Align source face using proportion-preserving Procrustes Similarity Transform
  //    + subtle perspective yaw foreshortening + slight camera-softness match
  const sim = computeProcrustesSimilarity(sourceFace.anchors, targetAnchors);
  const yawDiff = Math.abs(targetAnchors.yawRatio - sourceFace.anchors.yawRatio);
  const yawScaleX = Math.max(0.84, 1 - yawDiff * 0.22);
  const rollRad = Math.atan2(sim.b, sim.a);

  // Subtle blur to match video camera softness when target face is small
  const softnessBlur = faceW < 110 ? 0.65 : faceW < 200 ? 0.35 : 0;

  alignedCtx.clearRect(bx, by, bw, bh);
  alignedCtx.save();
  alignedCtx.beginPath();
  alignedCtx.rect(bx, by, bw, bh);
  alignedCtx.clip();

  if (softnessBlur > 0) {
    alignedCtx.filter = `blur(${softnessBlur}px)`;
  }

  // Apply subtle yaw foreshortening around the target face center, then Procrustes similarity
  alignedCtx.translate(maskPoly.cx, maskPoly.cy);
  alignedCtx.rotate(rollRad);
  alignedCtx.scale(yawScaleX, 1);
  alignedCtx.rotate(-rollRad);
  alignedCtx.translate(-maskPoly.cx, -maskPoly.cy);

  alignedCtx.transform(sim.a, sim.b, -sim.b, sim.a, sim.tx, sim.ty);
  alignedCtx.drawImage(sourceFace.canvas, 0, 0);
  alignedCtx.restore();

  // 3. Reinhard Mean+Std Color Transfer + Spatial Low-Frequency Lighting/Shadow Transfer
  const colorStrength = Math.max(0, Math.min(1, settings.colorMatchPct / 100));
  if (colorStrength > 0.01) {
    const maskImgData = maskCtx.getImageData(bx, by, bw, bh).data;
    const dstImgData = outCtx.getImageData(bx, by, bw, bh).data;
    const srcImgObj = alignedCtx.getImageData(bx, by, bw, bh);
    const srcData = srcImgObj.data;

    const srcStats = computeMaskedChannelStats(srcData, maskImgData);
    const dstStats = computeMaskedChannelStats(dstImgData, maskImgData);

    // Compute heavily blurred low-frequency lighting maps for spatial shadow transfer
    const lightingBlur = Math.max(8, Math.min(34, Math.round(faceW * 0.2)));
    srcLowCtx.clearRect(bx, by, bw, bh);
    srcLowCtx.save();
    srcLowCtx.filter = `blur(${lightingBlur}px)`;
    srcLowCtx.drawImage(alignedCanvas, bx, by, bw, bh, bx, by, bw, bh);
    srcLowCtx.restore();

    dstLowCtx.clearRect(bx, by, bw, bh);
    dstLowCtx.save();
    dstLowCtx.filter = `blur(${lightingBlur}px)`;
    dstLowCtx.drawImage(outCanvas, bx, by, bw, bh, bx, by, bw, bh);
    dstLowCtx.restore();

    const srcLow = srcLowCtx.getImageData(bx, by, bw, bh).data;
    const dstLow = dstLowCtx.getImageData(bx, by, bw, bh).data;

    // Clamped contrast ratios so skin texture doesn't blow out
    const stdRatioR = Math.max(0.65, Math.min(1.4, dstStats.stdR / srcStats.stdR));
    const stdRatioG = Math.max(0.65, Math.min(1.4, dstStats.stdG / srcStats.stdG));
    const stdRatioB = Math.max(0.65, Math.min(1.4, dstStats.stdB / srcStats.stdB));

    const spatialWeight = colorStrength * 0.55;

    for (let i = 0; i < srcData.length; i += 4) {
      const mAlpha = maskImgData[i + 3];
      if (mAlpha === 0) continue;

      const r0 = srcData[i];
      const g0 = srcData[i + 1];
      const b0 = srcData[i + 2];

      // Step A: Reinhard color transfer (mean + std match)
      const rReinhard = (r0 - srcStats.meanR) * stdRatioR + dstStats.meanR;
      const gReinhard = (g0 - srcStats.meanG) * stdRatioG + dstStats.meanG;
      const bReinhard = (b0 - srcStats.meanB) * stdRatioB + dstStats.meanB;

      let rAdj = r0 + (rReinhard - r0) * colorStrength;
      let gAdj = g0 + (gReinhard - g0) * colorStrength;
      let bAdj = b0 + (bReinhard - b0) * colorStrength;

      // Step B: Spatial directional shadow/lighting transfer from video frame
      const srcLumLow = Math.max(
        24,
        0.299 * srcLow[i] + 0.587 * srcLow[i + 1] + 0.114 * srcLow[i + 2]
      );
      const dstLumLow = Math.max(
        18,
        0.299 * dstLow[i] + 0.587 * dstLow[i + 1] + 0.114 * dstLow[i + 2]
      );
      // Normalize ratio by global mean ratio so we only transfer local shading gradient
      const globalLumRatio =
        (0.299 * dstStats.meanR + 0.587 * dstStats.meanG + 0.114 * dstStats.meanB) /
        Math.max(
          20,
          0.299 * srcStats.meanR + 0.587 * srcStats.meanG + 0.114 * srcStats.meanB
        );
      const localShadeRatio = Math.max(
        0.72,
        Math.min(1.32, dstLumLow / srcLumLow / Math.max(0.3, globalLumRatio))
      );
      const shadeGain = 1 + (localShadeRatio - 1) * spatialWeight;

      srcData[i] = Math.min(255, Math.max(0, Math.round(rAdj * shadeGain)));
      srcData[i + 1] = Math.min(255, Math.max(0, Math.round(gAdj * shadeGain)));
      srcData[i + 2] = Math.min(255, Math.max(0, Math.round(bAdj * shadeGain)));
    }

    alignedCtx.putImageData(srcImgObj, bx, by);
  }

  // 4. Apply soft feathered inner-face mask
  alignedCtx.save();
  alignedCtx.globalCompositeOperation = "destination-in";
  alignedCtx.drawImage(maskCanvas, bx, by, bw, bh, bx, by, bw, bh);
  alignedCtx.restore();

  // 5. Composite seamlessly onto output frame
  outCtx.save();
  outCtx.globalAlpha = Math.max(
    0.2,
    Math.min(1, settings.blendOpacityPct / 100)
  );
  outCtx.drawImage(alignedCanvas, bx, by, bw, bh, bx, by, bw, bh);
  outCtx.restore();
}

export async function renderFaceSwapPreviewSnapshot(params: {
  canvas: HTMLCanvasElement;
  keyframeDataUrl: string;
  faceImageUrl: string;
  settings: FaceSwapSettings;
  promptRecipe?: PromptVisualRecipe;
}): Promise<{ detectedVideoFaces: number }> {
  const { canvas, keyframeDataUrl, faceImageUrl, settings, promptRecipe } = params;

  const landmarker = await getImageFaceLandmarker();
  const [keyframeImg, sourceFace] = await Promise.all([
    loadHtmlImage(keyframeDataUrl),
    prepareSourceFace(faceImageUrl, landmarker),
  ]);

  const maxW = 720;
  const scale = Math.min(1, maxW / Math.max(1, keyframeImg.naturalWidth));
  const width = Math.max(2, Math.round(keyframeImg.naturalWidth * scale));
  const height = Math.max(2, Math.round(keyframeImg.naturalHeight * scale));

  canvas.width = width;
  canvas.height = height;
  const outCtx = canvas.getContext("2d", { willReadFrequently: true });
  if (!outCtx) return { detectedVideoFaces: 0 };

  outCtx.clearRect(0, 0, width, height);
  outCtx.drawImage(keyframeImg, 0, 0, width, height);

  const detected = landmarker.detect(canvas);
  const faces = (detected.faceLandmarks ?? []).slice(0, settings.maxFaces);

  const scratch = createSwapScratchBuffers(width, height);
  const gradeScratch =
    promptRecipe && isPromptRecipeNonNeutral(promptRecipe)
      ? (() => {
          const c = document.createElement("canvas");
          c.width = width;
          c.height = height;
          return { canvas: c, ctx: c.getContext("2d")! };
        })()
      : null;
  for (const lm of faces) {
    compositeSwappedFaceOnFrame({
      outCanvas: canvas,
      outCtx,
      width,
      height,
      sourceFace,
      targetLandmarks: lm,
      settings,
      scratch,
    });
  }

  if (promptRecipe && isPromptRecipeNonNeutral(promptRecipe)) {
    const tmp = document.createElement("canvas");
    tmp.width = width;
    tmp.height = height;
    tmp.getContext("2d")!.drawImage(canvas, 0, 0);
    outCtx.clearRect(0, 0, width, height);
    applyPromptGradeToCanvas(outCtx, tmp, width, height, promptRecipe);
  }

  return { detectedVideoFaces: faces.length };
}

function pickSupportedRecorderMimeType(): {
  mimeType: string;
  fileExtension: "webm" | "mp4";
} {
  const candidates: Array<{ mimeType: string; fileExtension: "webm" | "mp4" }> = [
    { mimeType: "video/webm;codecs=vp9,opus", fileExtension: "webm" },
    { mimeType: "video/webm;codecs=vp8,opus", fileExtension: "webm" },
    { mimeType: "video/webm;codecs=vp9", fileExtension: "webm" },
    { mimeType: "video/webm", fileExtension: "webm" },
    { mimeType: "video/mp4", fileExtension: "mp4" },
  ];
  for (const c of candidates) {
    if (
      typeof MediaRecorder !== "undefined" &&
      MediaRecorder.isTypeSupported(c.mimeType)
    ) {
      return c;
    }
  }
  return { mimeType: "video/webm", fileExtension: "webm" };
}

export async function renderFaceSwappedVideo(params: {
  sourceVideoUrl: string;
  faceImageUrl: string;
  settings: FaceSwapSettings;
  promptRecipe?: PromptVisualRecipe;
  signal?: AbortSignal;
  onProgress?: (progress: CompositeProgress) => void;
}): Promise<{
  videoUrl: string;
  mimeType: string;
  fileExtension: "webm" | "mp4";
  width: number;
  height: number;
  durationSec: number;
  engineDetailLabel: string;
}> {
  const {
    sourceVideoUrl,
    faceImageUrl,
    settings,
    promptRecipe,
    signal,
    onProgress,
  } = params;

  const checkAbort = () => {
    if (signal?.aborted) {
      throw new DOMException("AI 얼굴 합성이 취소되었습니다.", "AbortError");
    }
  };
  checkAbort();

  onProgress?.({
    stageLabel:
      "1단계: MediaPipe AI 얼굴 랜드마크 모델(468포인트) 로드 및 첨부 사진 얼굴 분석 중...",
    percent: 6,
  });

  const [imgLandmarker, videoLandmarker] = await Promise.all([
    getImageFaceLandmarker(),
    getVideoFaceLandmarker(),
  ]);
  checkAbort();

  const sourceFace = await prepareSourceFace(faceImageUrl, imgLandmarker);
  checkAbort();

  const video = document.createElement("video");
  video.src = sourceVideoUrl;
  video.playsInline = true;
  video.crossOrigin = "anonymous";
  video.preload = "auto";
  video.muted = false;

  await new Promise<void>((resolve, reject) => {
    const onLoaded = () => {
      video.removeEventListener("loadeddata", onLoaded);
      video.removeEventListener("error", onErr);
      resolve();
    };
    const onErr = () => {
      video.removeEventListener("loadeddata", onLoaded);
      video.removeEventListener("error", onErr);
      reject(new Error("원본 영상을 재생 스트림으로 로드하지 못했습니다."));
    };
    video.addEventListener("loadeddata", onLoaded);
    video.addEventListener("error", onErr);
  });
  checkAbort();

  const rawW = video.videoWidth || 1280;
  const rawH = video.videoHeight || 720;
  const maxDim = 1280;
  const scale = Math.min(1, maxDim / Math.max(rawW, rawH));
  const width = Math.max(2, Math.round((rawW * scale) / 2) * 2);
  const height = Math.max(2, Math.round((rawH * scale) / 2) * 2);
  const totalDuration =
    Number.isFinite(video.duration) && video.duration > 0
      ? Math.min(video.duration, 45)
      : 5;

  const outCanvas = document.createElement("canvas");
  outCanvas.width = width;
  outCanvas.height = height;
  const outCtx = outCanvas.getContext("2d", { willReadFrequently: true });
  if (!outCtx) {
    throw new Error("합성 캔버스 컨텍스트를 생성할 수 없습니다.");
  }

  const scratch = createSwapScratchBuffers(width, height);
  const gradeScratch =
    promptRecipe && isPromptRecipeNonNeutral(promptRecipe)
      ? (() => {
          const c = document.createElement("canvas");
          c.width = width;
          c.height = height;
          return { canvas: c, ctx: c.getContext("2d")! };
        })()
      : null;

  const canvasStream = outCanvas.captureStream(30);
  let audioCtx: AudioContext | null = null;
  const combinedTracks: MediaStreamTrack[] = [...canvasStream.getVideoTracks()];

  try {
    const AudioCtxCtor =
      window.AudioContext ||
      (window as unknown as { webkitAudioContext: typeof AudioContext })
        .webkitAudioContext;
    if (AudioCtxCtor) {
      audioCtx = new AudioCtxCtor();
      const sourceNode = audioCtx.createMediaElementSource(video);
      const destNode = audioCtx.createMediaStreamDestination();
      sourceNode.connect(destNode);
      for (const track of destNode.stream.getAudioTracks()) {
        combinedTracks.push(track);
      }
    }
  } catch {
    video.muted = true;
  }

  const mixedStream = new MediaStream(combinedTracks);
  const { mimeType, fileExtension } = pickSupportedRecorderMimeType();

  const chunks: Blob[] = [];
  const recorder = new MediaRecorder(mixedStream, {
    mimeType,
    videoBitsPerSecond: 5_000_000,
  });

  recorder.ondataavailable = (ev) => {
    if (ev.data && ev.data.size > 0) chunks.push(ev.data);
  };

  onProgress?.({
    stageLabel:
      "2단계: 비율 보존 얼굴 정렬 · 피부톤/조명 전이 · 경계 블렌딩 합성 중...",
    percent: 12,
  });

  video.currentTime = 0;
  let lastTimestampMs = 0;
  let stopped = false;
  let prevSmoothedFaces: NormalizedLandmark[][] = [];

  const recordingPromise = new Promise<Blob>((resolve, reject) => {
    recorder.onstop = () => {
      if (signal?.aborted) {
        reject(new DOMException("AI 얼굴 합성이 취소되었습니다.", "AbortError"));
        return;
      }
      const blob = new Blob(chunks, { type: mimeType });
      if (blob.size < 512) {
        reject(new Error("합성 영상 파일 생성에 실패했습니다."));
        return;
      }
      resolve(blob);
    };
    recorder.onerror = () => {
      reject(new Error("영상 인코딩(MediaRecorder) 중 오류가 발생했습니다."));
    };
  });

  const handleAbort = () => {
    stopped = true;
    video.pause();
    if (recorder.state !== "inactive") {
      try {
        recorder.stop();
      } catch {
        // ignore
      }
    }
  };
  signal?.addEventListener("abort", handleAbort, { once: true });

  recorder.start(200);

  try {
    await video.play();
  } catch {
    video.muted = true;
    await video.play();
  }

  await new Promise<void>((resolve) => {
    const finish = () => {
      if (stopped) return;
      stopped = true;
      video.pause();
      if (recorder.state !== "inactive") {
        recorder.stop();
      }
      resolve();
    };

    video.onended = finish;

    const processFrame = () => {
      if (stopped || signal?.aborted) {
        finish();
        return;
      }
      if (video.ended || video.currentTime >= totalDuration) {
        finish();
        return;
      }

      if (video.readyState >= 2) {
        outCtx.clearRect(0, 0, width, height);
        outCtx.drawImage(video, 0, 0, width, height);

        const nowMs = Math.max(
          lastTimestampMs + 1,
          Math.round(performance.now())
        );
        lastTimestampMs = nowMs;

        try {
          const detected = videoLandmarker.detectForVideo(video, nowMs);
          const rawFaces = (detected.faceLandmarks ?? [])
            .slice(0, settings.maxFaces)
            .sort((a, b) => (a[1]?.x ?? 0) - (b[1]?.x ?? 0));

          const smoothed = rawFaces.map((lm, idx) =>
            smoothLandmarks(prevSmoothedFaces[idx], lm, settings.smoothingPct)
          );
          prevSmoothedFaces = smoothed;

          for (const lm of smoothed) {
            compositeSwappedFaceOnFrame({
              outCanvas,
              outCtx,
              width,
              height,
              sourceFace,
              targetLandmarks: lm,
              settings,
              scratch,
            });
          }
        } catch {
          // Skip transient frame landmark error gracefully
        }

        if (gradeScratch && promptRecipe) {
          gradeScratch.ctx.clearRect(0, 0, width, height);
          gradeScratch.ctx.drawImage(outCanvas, 0, 0);
          outCtx.clearRect(0, 0, width, height);
          applyPromptGradeToCanvas(
            outCtx,
            gradeScratch.canvas,
            width,
            height,
            promptRecipe
          );
        }

        const pct = Math.min(
          98,
          Math.max(12, Math.round(12 + (video.currentTime / totalDuration) * 86))
        );
        onProgress?.({
          stageLabel: `2단계: AI 얼굴 합성 진행 중 (${video.currentTime.toFixed(1)}초 / ${totalDuration.toFixed(1)}초)`,
          percent: pct,
        });
      }

      if (typeof video.requestVideoFrameCallback === "function") {
        video.requestVideoFrameCallback(() => processFrame());
      } else {
        window.requestAnimationFrame(processFrame);
      }
    };

    if (typeof video.requestVideoFrameCallback === "function") {
      video.requestVideoFrameCallback(() => processFrame());
    } else {
      window.requestAnimationFrame(processFrame);
    }
  });

  signal?.removeEventListener("abort", handleAbort);
  const blob = await recordingPromise;

  for (const t of combinedTracks) t.stop();
  if (audioCtx) {
    void audioCtx.close().catch(() => {});
  }

  onProgress?.({
    stageLabel: "AI 얼굴 합성 완료! 비교 플레이어 준비 중...",
    percent: 100,
  });

  return {
    videoUrl: URL.createObjectURL(blob),
    mimeType,
    fileExtension,
    width,
    height,
    durationSec: Number(totalDuration.toFixed(1)),
    engineDetailLabel: "MediaPipe AI 얼굴 정렬 · 조명/피부톤 전이 합성",
  };
}
