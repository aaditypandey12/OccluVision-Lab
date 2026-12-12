import { SIGN_CLASSES } from './types';

export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return function () {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export interface SignRenderOptions {
  classId: number;
  size: number;
  seed: number;
  jitter?: boolean;
}

export interface RenderedSignResult {
  canvas: HTMLCanvasElement;
  signMask: Uint8Array; // 1 for pixel belonging to the traffic sign face, 0 for background
  signPixelCount: number;
}

function drawPolygon(
  ctx: CanvasRenderingContext2D,
  cx: number,
  cy: number,
  radius: number,
  sides: number,
  rotationOffset: number
) {
  ctx.beginPath();
  for (let i = 0; i < sides; i++) {
    const angle = rotationOffset + (i * 2 * Math.PI) / sides;
    const x = cx + radius * Math.cos(angle);
    const y = cy + radius * Math.sin(angle);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }
  ctx.closePath();
}

function drawRoundedTriangle(
  ctx: CanvasRenderingContext2D,
  points: [number, number][],
  cornerRadius: number
) {
  ctx.beginPath();
  for (let i = 0; i < 3; i++) {
    const p0 = points[i];
    const p1 = points[(i + 1) % 3];
    const p2 = points[(i + 2) % 3];
    const v1x = p0[0] - p1[0];
    const v1y = p0[1] - p1[1];
    const v2x = p2[0] - p1[0];
    const v2y = p2[1] - p1[1];
    const len1 = Math.hypot(v1x, v1y) || 1;
    const len2 = Math.hypot(v2x, v2y) || 1;
    const startX = p1[0] + (v1x / len1) * cornerRadius;
    const startY = p1[1] + (v1y / len1) * cornerRadius;
    const endX = p1[0] + (v2x / len2) * cornerRadius;
    const endY = p1[1] + (v2y / len2) * cornerRadius;
    if (i === 0) ctx.moveTo(startX, startY);
    else ctx.lineTo(startX, startY);
    ctx.quadraticCurveTo(p1[0], p1[1], endX, endY);
  }
  ctx.closePath();
}

function drawSignGeometry(
  ctx: CanvasRenderingContext2D,
  classId: number,
  cx: number,
  cy: number,
  radius: number,
  maskOnly: boolean
) {
  const red = maskOnly ? '#FFFFFF' : '#C81E1E';
  const white = maskOnly ? '#FFFFFF' : '#F8FAFC';
  const blue = maskOnly ? '#FFFFFF' : '#1D4ED8';
  const black = maskOnly ? '#FFFFFF' : '#111827';

  if (classId === 0 || classId === 1 || classId === 2) {
    // Speed Limit 30, 50, 80 (circular red ring + white center + digits)
    ctx.fillStyle = white;
    ctx.beginPath();
    ctx.arc(cx, cy, radius, 0, Math.PI * 2);
    ctx.fill();

    if (!maskOnly) {
      ctx.strokeStyle = red;
      ctx.lineWidth = radius * 0.22;
      ctx.beginPath();
      ctx.arc(cx, cy, radius * 0.86, 0, Math.PI * 2);
      ctx.stroke();

      const label = classId === 0 ? '30' : classId === 1 ? '50' : '80';
      ctx.fillStyle = black;
      ctx.font = `700 ${Math.round(radius * 0.88)}px "IBM Plex Sans", sans-serif`;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(label, cx, cy + radius * 0.04);
    }
  } else if (classId === 3) {
    // Yield: inverted triangle
    const topY = cy - radius * 0.68;
    const botY = cy + radius * 1.02;
    const halfW = radius * 1.02;
    const pts: [number, number][] = [
      [cx - halfW, topY],
      [cx + halfW, topY],
      [cx, botY],
    ];
    drawRoundedTriangle(ctx, pts, radius * 0.12);
    ctx.fillStyle = white;
    ctx.fill();

    if (!maskOnly) {
      ctx.lineWidth = radius * 0.24;
      ctx.strokeStyle = red;
      ctx.stroke();
    }
  } else if (classId === 4) {
    // Stop: red octagon with white rim and STOP
    drawPolygon(ctx, cx, cy, radius * 1.03, 8, Math.PI / 8);
    ctx.fillStyle = maskOnly ? '#FFFFFF' : '#B91C1C';
    ctx.fill();

    if (!maskOnly) {
      drawPolygon(ctx, cx, cy, radius * 0.94, 8, Math.PI / 8);
      ctx.strokeStyle = white;
      ctx.lineWidth = radius * 0.07;
      ctx.stroke();

      ctx.fillStyle = white;
      ctx.font = `700 ${Math.round(radius * 0.56)}px "IBM Plex Sans", sans-serif`;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText('STOP', cx, cy + radius * 0.04);
    }
  } else if (classId === 5) {
    // No Entry: solid red disc with horizontal white bar
    ctx.fillStyle = red;
    ctx.beginPath();
    ctx.arc(cx, cy, radius, 0, Math.PI * 2);
    ctx.fill();

    if (!maskOnly) {
      ctx.fillStyle = white;
      const barW = radius * 1.38;
      const barH = radius * 0.36;
      ctx.fillRect(cx - barW / 2, cy - barH / 2, barW, barH);
    }
  } else if (classId === 6) {
    // Turn Right Ahead: solid blue circle with white right-turn arrow
    ctx.fillStyle = blue;
    ctx.beginPath();
    ctx.arc(cx, cy, radius, 0, Math.PI * 2);
    ctx.fill();

    if (!maskOnly) {
      ctx.strokeStyle = white;
      ctx.lineWidth = radius * 0.06;
      ctx.beginPath();
      ctx.arc(cx, cy, radius * 0.94, 0, Math.PI * 2);
      ctx.stroke();

      // White right-turn arrow
      ctx.strokeStyle = white;
      ctx.fillStyle = white;
      ctx.lineWidth = radius * 0.22;
      ctx.lineCap = 'round';
      ctx.lineJoin = 'round';
      ctx.beginPath();
      ctx.moveTo(cx - radius * 0.22, cy + radius * 0.45);
      ctx.lineTo(cx - radius * 0.22, cy - radius * 0.12);
      ctx.quadraticCurveTo(cx - radius * 0.22, cy - radius * 0.28, cx + radius * 0.25, cy - radius * 0.28);
      ctx.stroke();

      // Arrowhead
      ctx.beginPath();
      ctx.moveTo(cx + radius * 0.54, cy - radius * 0.28);
      ctx.lineTo(cx + radius * 0.18, cy - radius * 0.55);
      ctx.lineTo(cx + radius * 0.18, cy - radius * 0.01);
      ctx.closePath();
      ctx.fill();
    }
  } else {
    // Pedestrian Crossing (Class 7): upright warning triangle with pedestrian figure
    const topY = cy - radius * 0.98;
    const botY = cy + radius * 0.72;
    const halfW = radius * 1.02;
    const pts: [number, number][] = [
      [cx, topY],
      [cx + halfW, botY],
      [cx - halfW, botY],
    ];
    drawRoundedTriangle(ctx, pts, radius * 0.12);
    ctx.fillStyle = white;
    ctx.fill();

    if (!maskOnly) {
      ctx.lineWidth = radius * 0.22;
      ctx.strokeStyle = red;
      ctx.stroke();

      // Pedestrian silhouette
      ctx.fillStyle = black;
      ctx.beginPath();
      ctx.arc(cx - radius * 0.03, cy - radius * 0.24, radius * 0.11, 0, Math.PI * 2);
      ctx.fill();

      ctx.strokeStyle = black;
      ctx.lineWidth = radius * 0.11;
      ctx.lineCap = 'round';
      ctx.beginPath();
      // torso
      ctx.moveTo(cx - radius * 0.03, cy - radius * 0.12);
      ctx.lineTo(cx - radius * 0.03, cy + radius * 0.18);
      // legs
      ctx.moveTo(cx - radius * 0.03, cy + radius * 0.16);
      ctx.lineTo(cx - radius * 0.22, cy + radius * 0.44);
      ctx.moveTo(cx - radius * 0.03, cy + radius * 0.16);
      ctx.lineTo(cx + radius * 0.18, cy + radius * 0.44);
      // arms
      ctx.moveTo(cx - radius * 0.22, cy + radius * 0.06);
      ctx.lineTo(cx - radius * 0.03, cy - radius * 0.06);
      ctx.lineTo(cx + radius * 0.18, cy + radius * 0.06);
      ctx.stroke();
    }
  }
}

export function renderCleanSign(options: SignRenderOptions): RenderedSignResult {
  const { classId, size, seed, jitter = true } = options;
  const rng = mulberry32(seed);
  const validClassId = Math.max(0, Math.min(SIGN_CLASSES.length - 1, classId));

  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d', { willReadFrequently: true })!;

  // 1. Realistic outdoor roadside background
  const skyLight = jitter ? 185 + rng() * 55 : 210;
  const horizonTone = jitter ? 95 + rng() * 50 : 120;
  const bgGrad = ctx.createLinearGradient(0, 0, 0, size);
  bgGrad.addColorStop(0, `rgb(${Math.round(skyLight * 0.85)}, ${Math.round(skyLight * 0.92)}, ${Math.round(skyLight)})`);
  bgGrad.addColorStop(0.55, `rgb(${Math.round(horizonTone * 0.9)}, ${Math.round(horizonTone * 1.05)}, ${Math.round(horizonTone * 0.85)})`);
  bgGrad.addColorStop(1, `rgb(${Math.round(horizonTone * 0.55)}, ${Math.round(horizonTone * 0.62)}, ${Math.round(horizonTone * 0.58)})`);
  ctx.fillStyle = bgGrad;
  ctx.fillRect(0, 0, size, size);

  // Subtle background foliage / urban bokeh blobs
  if (jitter) {
    for (let i = 0; i < 6; i++) {
      const bx = rng() * size;
      const by = rng() * size;
      const br = size * (0.12 + rng() * 0.22);
      const tone = Math.round(45 + rng() * 90);
      ctx.fillStyle = `rgba(${tone}, ${tone + 15}, ${tone - 5}, 0.22)`;
      ctx.beginPath();
      ctx.arc(bx, by, br, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  // Geometric jitter parameters
  const dx = jitter ? (rng() - 0.5) * size * 0.09 : 0;
  const dy = jitter ? (rng() - 0.5) * size * 0.09 : 0;
  const scaleJitter = jitter ? 0.88 + rng() * 0.16 : 0.96;
  const angle = jitter ? (rng() - 0.5) * 0.18 : 0;
  const cx = size / 2 + dx;
  const cy = size / 2 + dy;
  const radius = size * 0.36 * scaleJitter;

  // Steel mounting pole behind sign
  ctx.fillStyle = '#64748B';
  ctx.fillRect(cx - size * 0.035, cy, size * 0.07, size - cy);

  // Drop shadow behind sign plate
  ctx.save();
  ctx.translate(cx, cy);
  ctx.rotate(angle);

  ctx.save();
  ctx.shadowColor = 'rgba(15, 23, 42, 0.35)';
  ctx.shadowBlur = size * 0.06;
  ctx.shadowOffsetX = size * 0.015;
  ctx.shadowOffsetY = size * 0.025;
  drawSignGeometry(ctx, validClassId, 0, 0, radius, false);
  ctx.restore();

  // Ambient lighting tint across sign face
  const brightnessDelta = jitter ? (rng() - 0.5) * 0.22 : 0;
  if (brightnessDelta > 0) {
    ctx.fillStyle = `rgba(255, 255, 255, ${brightnessDelta * 0.45})`;
    drawSignGeometry(ctx, validClassId, 0, 0, radius, true);
  } else if (brightnessDelta < 0) {
    ctx.fillStyle = `rgba(15, 23, 42, ${Math.abs(brightnessDelta) * 0.5})`;
    drawSignGeometry(ctx, validClassId, 0, 0, radius, true);
  }
  ctx.restore();

  // Compute exact sign face mask on an offscreen canvas
  const maskCanvas = document.createElement('canvas');
  maskCanvas.width = size;
  maskCanvas.height = size;
  const mctx = maskCanvas.getContext('2d', { willReadFrequently: true })!;
  mctx.fillStyle = '#000000';
  mctx.fillRect(0, 0, size, size);
  mctx.save();
  mctx.translate(cx, cy);
  mctx.rotate(angle);
  drawSignGeometry(mctx, validClassId, 0, 0, radius, true);
  mctx.restore();

  const mData = mctx.getImageData(0, 0, size, size).data;
  const signMask = new Uint8Array(size * size);
  let signPixelCount = 0;
  for (let i = 0; i < size * size; i++) {
    if (mData[i * 4] > 128) {
      signMask[i] = 1;
      signPixelCount++;
    }
  }

  return { canvas, signMask, signPixelCount };
}
