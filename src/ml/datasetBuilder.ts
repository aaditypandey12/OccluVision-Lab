import { applySyntheticOcclusion } from './occluders';
import { mulberry32, renderCleanSign } from './signRenderer';
import { DatasetSample, OccluderType, SIGN_CLASSES, TrainingConfig } from './types';

export const INPUT_SIZE = 48;

export async function generateSyntheticGtsrbDataset(
  config: TrainingConfig,
  seed = 202604,
  onProgress?: (pct: number) => void
): Promise<DatasetSample[]> {
  const rng = mulberry32(seed);
  const samples: DatasetSample[] = [];
  const total = config.datasetSize;
  const occluderPool =
    config.enabledOccluders.length > 0
      ? config.enabledOccluders
      : (['leaves', 'mud', 'graffiti', 'snow'] as Exclude<OccluderType, 'none'>[]);

  for (let i = 0; i < total; i++) {
    const classId = i % SIGN_CLASSES.length;
    const classSpec = SIGN_CLASSES[classId];
    const sampleSeed = seed + i * 37 + Math.floor(rng() * 1000);

    const clean = renderCleanSign({
      classId,
      size: INPUT_SIZE,
      seed: sampleSeed,
      jitter: true,
    });

    const shouldOcclude = rng() < config.occlusionRatio;
    let occluderType: OccluderType = 'none';
    let coveragePct = 0;
    let finalCanvas = clean.canvas;

    if (shouldOcclude) {
      occluderType = occluderPool[Math.floor(rng() * occluderPool.length)];
      const severity = 0.25 + rng() * 0.72;
      const occ = applySyntheticOcclusion(clean, {
        type: occluderType,
        severity,
        seed: sampleSeed + 501,
      });
      finalCanvas = occ.canvas;
      coveragePct = occ.coveragePct;
    }

    const isOccluded = coveragePct >= config.minOcclusionThresholdPct;
    const ctx = finalCanvas.getContext('2d', { willReadFrequently: true })!;
    const imageData = ctx.getImageData(0, 0, INPUT_SIZE, INPUT_SIZE);
    const dataUrl = finalCanvas.toDataURL('image/png');

    // Deterministic 80/20 stratified-style split
    const split: 'train' | 'val' = i % 5 === 4 ? 'val' : 'train';

    samples.push({
      id: `gtsrb-${i.toString().padStart(4, '0')}`,
      classId,
      className: classSpec.name,
      gtsrbId: classSpec.gtsrbId,
      isOccluded,
      occluderType: coveragePct > 0 ? occluderType : 'none',
      coveragePct,
      imageData,
      dataUrl,
      split,
    });

    if (onProgress && i % 24 === 0) {
      onProgress(Math.round(((i + 1) / total) * 100));
      await new Promise((r) => setTimeout(r, 0));
    }
  }

  // Deterministic Fisher-Yates shuffle on train order while preserving split tags
  for (let i = samples.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [samples[i], samples[j]] = [samples[j], samples[i]];
  }

  onProgress?.(100);
  return samples;
}
