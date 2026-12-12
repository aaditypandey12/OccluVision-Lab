import { mulberry32, RenderedSignResult } from './signRenderer';
import { OccluderType } from './types';

export interface OcclusionApplyOptions {
  type: OccluderType;
  severity: number; // 0.15 to 1.0
  seed: number;
}

export interface OccludedResult {
  canvas: HTMLCanvasElement;
  coveragePct: number;
  occluderMask: Uint8Array;
}

function drawLeaf(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  len: number,
  width: number,
  angle: number,
  hueVariant: number,
  maskOnly: boolean
) {
  ctx.save();
  ctx.translate(x, y);
  ctx.rotate(angle);

  ctx.beginPath();
  ctx.moveTo(0, 0);
  ctx.bezierCurveTo(len * 0.35, -width, len * 0.78, -width * 0.65, len, 0);
  ctx.bezierCurveTo(len * 0.78, width * 0.65, len * 0.35, width, 0, 0);
  ctx.closePath();

  if (maskOnly) {
    ctx.fillStyle = '#FFFFFF';
    ctx.fill();
  } else {
    const grad = ctx.createLinearGradient(0, -width, len, width);
    if (hueVariant < 0.65) {
      grad.addColorStop(0, '#2F5E2E');
      grad.addColorStop(0.5, '#4A7C38');
      grad.addColorStop(1, '#264B24');
    } else if (hueVariant < 0.85) {
      grad.addColorStop(0, '#5A6E24');
      grad.addColorStop(1, '#3D4C16');
    } else {
      grad.addColorStop(0, '#8A5A2B');
      grad.addColorStop(1, '#5E3A18');
    }
    ctx.shadowColor = 'rgba(0,0,0,0.35)';
    ctx.shadowBlur = Math.max(1, len * 0.08);
    ctx.fillStyle = grad;
    ctx.fill();

    // Central vein
    ctx.shadowColor = 'transparent';
    ctx.strokeStyle = 'rgba(215, 235, 175, 0.35)';
    ctx.lineWidth = Math.max(1, len * 0.035);
    ctx.beginPath();
    ctx.moveTo(len * 0.05, 0);
    ctx.lineTo(len * 0.9, 0);
    ctx.stroke();
  }
  ctx.restore();
}

function drawOccludersOntoContext(
  ctx: CanvasRenderingContext2D,
  size: number,
  type: OccluderType,
  severity: number,
  seed: number,
  maskOnly: boolean
) {
  if (type === 'none') return;
  const rng = mulberry32(seed + 9173);
  const clampedSev = Math.max(0.15, Math.min(1.0, severity));

  if (type === 'leaves') {
    const count = Math.round(2 + clampedSev * 5);
    const anchorAngle = rng() * Math.PI * 2;
    const anchorX = size * 0.5 + Math.cos(anchorAngle) * size * 0.22;
    const anchorY = size * 0.5 + Math.sin(anchorAngle) * size * 0.22;

    for (let i = 0; i < count; i++) {
      const spread = (rng() - 0.5) * 1.8;
      const leafAngle = anchorAngle + Math.PI + spread;
      const lx = anchorX + (rng() - 0.5) * size * 0.26;
      const ly = anchorY + (rng() - 0.5) * size * 0.26;
      const len = size * (0.28 + clampedSev * 0.28) * (0.75 + rng() * 0.45);
      const width = len * (0.28 + rng() * 0.14);
      drawLeaf(ctx, lx, ly, len, width, leafAngle, rng(), maskOnly);
    }
  } else if (type === 'mud') {
    const clusterCount = Math.round(2 + clampedSev * 4);
    for (let c = 0; c < clusterCount; c++) {
      const cx = size * (0.22 + rng() * 0.56);
      const cy = size * (0.22 + rng() * 0.56);
      const baseR = size * (0.09 + clampedSev * 0.14) * (0.7 + rng() * 0.6);

      // Irregular mud blob
      const lobes = 9;
      ctx.beginPath();
      for (let i = 0; i <= lobes; i++) {
        const theta = (i / lobes) * Math.PI * 2;
        const r = baseR * (0.55 + rng() * 0.75);
        const px = cx + Math.cos(theta) * r;
        const py = cy + Math.sin(theta) * r;
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.closePath();

      if (maskOnly) {
        ctx.fillStyle = '#FFFFFF';
        ctx.fill();
      } else {
        const tones = ['#4A321F', '#5C3F28', '#3B2616', '#694A30'];
        ctx.fillStyle = tones[Math.floor(rng() * tones.length)];
        ctx.fill();
      }

      // Mud splatter droplets around blob
      const droplets = Math.round(4 + clampedSev * 7);
      for (let d = 0; d < droplets; d++) {
        const da = rng() * Math.PI * 2;
        const dist = baseR * (0.9 + rng() * 1.1);
        const dr = Math.max(1, size * (0.012 + rng() * 0.025));
        ctx.beginPath();
        ctx.arc(cx + Math.cos(da) * dist, cy + Math.sin(da) * dist, dr, 0, Math.PI * 2);
        ctx.fillStyle = maskOnly ? '#FFFFFF' : '#4E3521';
        ctx.fill();
      }
    }
  } else if (type === 'graffiti') {
    const strokes = Math.round(2 + clampedSev * 4);
    const palette = ['#1E293B', '#7E22CE', '#0F766E', '#DB2777', '#EA580C'];
    const strokeColor = palette[Math.floor(rng() * palette.length)];

    ctx.save();
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    for (let s = 0; s < strokes; s++) {
      const startX = size * (0.16 + rng() * 0.68);
      const startY = size * (0.16 + rng() * 0.68);
      const segments = 3 + Math.floor(rng() * 3);
      ctx.beginPath();
      ctx.moveTo(startX, startY);
      let currX = startX;
      let currY = startY;
      for (let seg = 0; seg < segments; seg++) {
        const nextX = size * (0.15 + rng() * 0.7);
        const nextY = size * (0.15 + rng() * 0.7);
        const ctrlX = (currX + nextX) / 2 + (rng() - 0.5) * size * 0.25;
        const ctrlY = (currY + nextY) / 2 + (rng() - 0.5) * size * 0.25;
        ctx.quadraticCurveTo(ctrlX, ctrlY, nextX, nextY);
        currX = nextX;
        currY = nextY;
      }

      const lw = size * (0.045 + clampedSev * 0.055);
      if (maskOnly) {
        ctx.strokeStyle = '#FFFFFF';
        ctx.lineWidth = lw;
        ctx.stroke();
      } else {
        // Spray paint outer halo
        ctx.strokeStyle = strokeColor;
        ctx.globalAlpha = 0.35;
        ctx.lineWidth = lw * 1.45;
        ctx.stroke();
        // Solid paint core
        ctx.globalAlpha = 0.92;
        ctx.lineWidth = lw;
        ctx.stroke();
      }
    }
    ctx.restore();
  } else if (type === 'snow') {
    const patches = Math.round(2 + clampedSev * 5);
    for (let p = 0; p < patches; p++) {
      const px = size * (0.2 + rng() * 0.6);
      const py = size * (0.15 + rng() * 0.55);
      const pr = size * (0.11 + clampedSev * 0.16) * (0.7 + rng() * 0.5);

      ctx.beginPath();
      ctx.arc(px, py, pr, 0, Math.PI * 2);
      if (maskOnly) {
        ctx.fillStyle = '#FFFFFF';
        ctx.fill();
      } else {
        const snowGrad = ctx.createRadialGradient(px - pr * 0.2, py - pr * 0.2, pr * 0.1, px, py, pr);
        snowGrad.addColorStop(0, 'rgba(248, 250, 252, 0.96)');
        snowGrad.addColorStop(0.75, 'rgba(226, 232, 240, 0.92)');
        snowGrad.addColorStop(1, 'rgba(203, 213, 225, 0.45)');
        ctx.fillStyle = snowGrad;
        ctx.fill();
      }
    }
  }
}

export function applySyntheticOcclusion(
  renderedSign: RenderedSignResult,
  options: OcclusionApplyOptions
): OccludedResult {
  const { size } = { size: renderedSign.canvas.width };
  const outCanvas = document.createElement('canvas');
  outCanvas.width = size;
  outCanvas.height = size;
  const ctx = outCanvas.getContext('2d', { willReadFrequently: true })!;
  ctx.drawImage(renderedSign.canvas, 0, 0);

  if (options.type === 'none') {
    return {
      canvas: outCanvas,
      coveragePct: 0,
      occluderMask: new Uint8Array(size * size),
    };
  }

  // Draw visual occluders
  drawOccludersOntoContext(ctx, size, options.type, options.severity, options.seed, false);

  // Compute binary mask of occluders
  const maskCanvas = document.createElement('canvas');
  maskCanvas.width = size;
  maskCanvas.height = size;
  const mctx = maskCanvas.getContext('2d', { willReadFrequently: true })!;
  mctx.fillStyle = '#000000';
  mctx.fillRect(0, 0, size, size);
  drawOccludersOntoContext(mctx, size, options.type, options.severity, options.seed, true);

  const mData = mctx.getImageData(0, 0, size, size).data;
  const occluderMask = new Uint8Array(size * size);
  let overlapPixels = 0;

  for (let i = 0; i < size * size; i++) {
    if (mData[i * 4] > 128) {
      occluderMask[i] = 1;
      if (renderedSign.signMask[i] === 1) {
        overlapPixels++;
      }
    }
  }

  const denom = Math.max(1, renderedSign.signPixelCount);
  const coveragePct = Math.min(100, (overlapPixels / denom) * 100);

  return {
    canvas: outCanvas,
    coveragePct,
    occluderMask,
  };
}
