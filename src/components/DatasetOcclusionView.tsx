import React, { useEffect, useMemo, useRef, useState } from 'react';
import { RefreshCw, SlidersHorizontal } from 'lucide-react';
import { applySyntheticOcclusion } from '../ml/occluders';
import { renderCleanSign } from '../ml/signRenderer';
import { DatasetSample, OccluderType, SIGN_CLASSES, TrainingConfig } from '../ml/types';

interface DatasetOcclusionViewProps {
  config: TrainingConfig;
  setConfig: React.Dispatch<React.SetStateAction<TrainingConfig>>;
  dataset: DatasetSample[];
  isGenerating: boolean;
  genProgress: number;
  onRegenerateDataset: () => void;
}

const OCCLUDER_LABELS: Record<OccluderType, string> = {
  none: 'Clear (Unoccluded)',
  leaves: 'Foliage & Leaves',
  mud: 'Mud Splatter',
  graffiti: 'Graffiti Tagging',
  snow: 'Frost & Snow',
};

export function DatasetOcclusionView({
  config,
  setConfig,
  dataset,
  isGenerating,
  genProgress,
  onRegenerateDataset,
}: DatasetOcclusionViewProps) {
  // Interactive Occlusion Lab Inspector state
  const [inspectClassId, setInspectClassId] = useState<number>(4); // Stop sign default
  const [inspectOccluder, setInspectOccluder] = useState<OccluderType>('leaves');
  const [inspectSeverity, setInspectSeverity] = useState<number>(0.62);
  const [inspectSeed, setInspectSeed] = useState<number>(4201);
  const [coverageReadout, setCoverageReadout] = useState<number>(0);

  // Gallery filter
  const [galleryFilter, setGalleryFilter] = useState<'all' | 'clear' | 'occluded' | OccluderType>('all');

  const rawCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const occCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const maskCanvasRef = useRef<HTMLCanvasElement | null>(null);

  // Render high-res 160x160 interactive preview canvases
  useEffect(() => {
    const size = 160;
    const clean = renderCleanSign({
      classId: inspectClassId,
      size,
      seed: inspectSeed,
      jitter: true,
    });
    const occluded = applySyntheticOcclusion(clean, {
      type: inspectOccluder,
      severity: inspectSeverity,
      seed: inspectSeed + 99,
    });
    setCoverageReadout(occluded.coveragePct);

    if (rawCanvasRef.current) {
      const ctx = rawCanvasRef.current.getContext('2d')!;
      ctx.clearRect(0, 0, size, size);
      ctx.drawImage(clean.canvas, 0, 0);
    }
    if (occCanvasRef.current) {
      const ctx = occCanvasRef.current.getContext('2d')!;
      ctx.clearRect(0, 0, size, size);
      ctx.drawImage(occluded.canvas, 0, 0);
    }
    if (maskCanvasRef.current) {
      const ctx = maskCanvasRef.current.getContext('2d')!;
      const imgData = ctx.createImageData(size, size);
      for (let i = 0; i < size * size; i++) {
        const isSign = clean.signMask[i] === 1;
        const isOcc = occluded.occluderMask[i] === 1;
        const p = i * 4;
        if (isSign && isOcc) {
          // Highlighted sign-face occlusion overlap in amber
          imgData.data[p] = 217;
          imgData.data[p + 1] = 119;
          imgData.data[p + 2] = 6;
          imgData.data[p + 3] = 255;
        } else if (isSign) {
          // Visible unoccluded sign region in slate-200
          imgData.data[p] = 226;
          imgData.data[p + 1] = 232;
          imgData.data[p + 2] = 240;
          imgData.data[p + 3] = 255;
        } else if (isOcc) {
          // Background-only occluder in muted slate-400
          imgData.data[p] = 148;
          imgData.data[p + 1] = 163;
          imgData.data[p + 2] = 184;
          imgData.data[p + 3] = 255;
        } else {
          imgData.data[p] = 15;
          imgData.data[p + 1] = 23;
          imgData.data[p + 2] = 42;
          imgData.data[p + 3] = 255;
        }
      }
      ctx.putImageData(imgData, 0, 0);
    }
  }, [inspectClassId, inspectOccluder, inspectSeverity, inspectSeed]);

  const datasetStats = useMemo(() => {
    const trainCount = dataset.filter((s) => s.split === 'train').length;
    const valCount = dataset.filter((s) => s.split === 'val').length;
    const occCount = dataset.filter((s) => s.isOccluded).length;
    const clearCount = dataset.length - occCount;
    return { trainCount, valCount, occCount, clearCount };
  }, [dataset]);

  const filteredSamples = useMemo(() => {
    const subset = dataset.filter((s) => {
      if (galleryFilter === 'all') return true;
      if (galleryFilter === 'clear') return !s.isOccluded;
      if (galleryFilter === 'occluded') return s.isOccluded;
      return s.occluderType === galleryFilter;
    });
    return subset.slice(0, 36);
  }, [dataset, galleryFilter]);

  const toggleOccluderType = (type: Exclude<OccluderType, 'none'>) => {
    setConfig((prev) => {
      const exists = prev.enabledOccluders.includes(type);
      if (exists && prev.enabledOccluders.length === 1) return prev;
      return {
        ...prev,
        enabledOccluders: exists
          ? prev.enabledOccluders.filter((t) => t !== type)
          : [...prev.enabledOccluders, type],
      };
    });
  };

  return (
    <div className="grid grid-cols-1 lg:grid-cols-[320px_1fr] gap-6 items-start">
      {/* Left Parameter Column */}
      <aside className="bg-white border border-slate-200 rounded-lg p-5 space-y-6">
        <div>
          <div className="flex items-center gap-2 text-slate-900 mb-1">
            <SlidersHorizontal className="w-4 h-4 text-slate-500" />
            <h2 className="text-sm font-semibold">GTSRB Dataset Synthesis</h2>
          </div>
          <p className="text-xs text-slate-500 leading-relaxed">
            Configure synthetic traffic sign volume, occlusion injection ratio, and minimum sign-face coverage threshold.
          </p>
        </div>

        <div className="space-y-4 pt-4 border-t border-slate-100">
          <div>
            <div className="flex justify-between text-xs mb-1.5">
              <label htmlFor="ds-size" className="font-medium text-slate-700">Sample Volume</label>
              <span className="font-mono tabular-nums text-slate-900 font-medium">{config.datasetSize} imgs</span>
            </div>
            <input
              id="ds-size"
              type="range"
              min={160}
              max={640}
              step={80}
              value={config.datasetSize}
              onChange={(e) => setConfig((p) => ({ ...p, datasetSize: Number(e.target.value) }))}
              className="w-full"
            />
            <div className="flex justify-between text-[11px] font-mono text-slate-400 mt-0.5">
              <span>160</span>
              <span>400</span>
              <span>640</span>
            </div>
          </div>

          <div>
            <div className="flex justify-between text-xs mb-1.5">
              <label htmlFor="occ-ratio" className="font-medium text-slate-700">Occlusion Injection Rate</label>
              <span className="font-mono tabular-nums text-slate-900 font-medium">
                {Math.round(config.occlusionRatio * 100)}%
              </span>
            </div>
            <input
              id="occ-ratio"
              type="range"
              min={0.2}
              max={0.8}
              step={0.05}
              value={config.occlusionRatio}
              onChange={(e) => setConfig((p) => ({ ...p, occlusionRatio: Number(e.target.value) }))}
              className="w-full"
            />
          </div>

          <div>
            <div className="flex justify-between text-xs mb-1.5">
              <label htmlFor="occ-min-cov" className="font-medium text-slate-700">Positive Label Cutoff</label>
              <span className="font-mono tabular-nums text-slate-900 font-medium">
                ≥ {config.minOcclusionThresholdPct}%
              </span>
            </div>
            <input
              id="occ-min-cov"
              type="range"
              min={5}
              max={30}
              step={1}
              value={config.minOcclusionThresholdPct}
              onChange={(e) => setConfig((p) => ({ ...p, minOcclusionThresholdPct: Number(e.target.value) }))}
              className="w-full"
            />
            <p className="text-[11px] text-slate-500 mt-1">
              Minimum occluded sign-face area required to set binary target <span className="font-mono">y_occ = 1</span>.
            </p>
          </div>

          <div className="pt-2">
            <span className="block text-xs font-medium text-slate-700 mb-2">Active Occluder Augmentations</span>
            <div className="grid grid-cols-2 gap-2">
              {(['leaves', 'mud', 'graffiti', 'snow'] as const).map((type) => {
                const active = config.enabledOccluders.includes(type);
                return (
                  <button
                    key={type}
                    type="button"
                    onClick={() => toggleOccluderType(type)}
                    className={`px-3 py-2 text-xs font-medium rounded-md border text-left transition-colors whitespace-nowrap shrink-0 ${
                      active
                        ? 'bg-blue-50 border-blue-600 text-blue-900'
                        : 'bg-white border-slate-200 text-slate-600 hover:bg-slate-50'
                    }`}
                  >
                    {type.charAt(0).toUpperCase() + type.slice(1)}
                  </button>
                );
              })}
            </div>
          </div>
        </div>

        <div className="pt-4 border-t border-slate-100 space-y-3">
          <button
            type="button"
            disabled={isGenerating}
            onClick={onRegenerateDataset}
            className="w-full flex items-center justify-center gap-2 px-4 py-2.5 bg-slate-900 hover:bg-slate-800 disabled:bg-slate-400 text-white text-xs font-semibold rounded-md transition-colors whitespace-nowrap shrink-0"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${isGenerating ? 'animate-spin' : ''}`} />
            {isGenerating ? `Synthesizing (${genProgress}%)` : 'Rebuild Dataset Split'}
          </button>

          <div className="grid grid-cols-2 gap-y-1.5 text-xs pt-1">
            <span className="text-slate-500">Train / Val Split</span>
            <span className="font-mono tabular-nums text-right text-slate-800">
              {datasetStats.trainCount} / {datasetStats.valCount}
            </span>
            <span className="text-slate-500">Clear / Occluded</span>
            <span className="font-mono tabular-nums text-right text-slate-800">
              {datasetStats.clearCount} / {datasetStats.occCount}
            </span>
          </div>
        </div>
      </aside>

      {/* Main Stage */}
      <div className="space-y-6">
        {/* Interactive Occlusion Augmentation Workbench */}
        <section className="bg-white border border-slate-200 rounded-lg p-5">
          <div className="flex flex-wrap items-baseline justify-between gap-3 mb-5">
            <div>
              <h2 className="text-base font-semibold text-slate-900">
                Procedural Occlusion Augmentation Lab
              </h2>
              <p className="text-xs text-slate-500 mt-0.5">
                Inspect how synthetic occluders mask sign geometry and compute exact ground-truth coverage
              </p>
            </div>
            <div className="flex items-center gap-2 text-xs font-mono tabular-nums text-slate-600">
              <span>Coverage: {coverageReadout.toFixed(1)}%</span>
              <span aria-hidden="true">·</span>
              <span className={coverageReadout >= config.minOcclusionThresholdPct ? 'text-amber-700 font-semibold' : 'text-emerald-700 font-semibold'}>
                {coverageReadout >= config.minOcclusionThresholdPct ? 'Label: Occluded (1)' : 'Label: Clear (0)'}
              </span>
            </div>
          </div>

          <div className="grid grid-cols-1 xl:grid-cols-[1fr_auto] gap-6 items-center">
            {/* Three Visual Stages */}
            <div className="grid grid-cols-3 gap-4">
              <div>
                <div className="aspect-square bg-slate-100 border border-slate-200 rounded-md overflow-hidden flex items-center justify-center">
                  <canvas ref={rawCanvasRef} width={160} height={160} className="w-full h-full object-contain" />
                </div>
                <p className="text-xs font-medium text-slate-700 mt-2">1. Base GTSRB Sign</p>
                <p className="text-[11px] text-slate-500">Clean sensor crop with jitter</p>
              </div>

              <div>
                <div className="aspect-square bg-slate-100 border border-slate-200 rounded-md overflow-hidden flex items-center justify-center">
                  <canvas ref={occCanvasRef} width={160} height={160} className="w-full h-full object-contain" />
                </div>
                <p className="text-xs font-medium text-slate-700 mt-2">2. Augmented Input</p>
                <p className="text-[11px] text-slate-500">{OCCLUDER_LABELS[inspectOccluder]}</p>
              </div>

              <div>
                <div className="aspect-square bg-slate-900 border border-slate-200 rounded-md overflow-hidden flex items-center justify-center">
                  <canvas ref={maskCanvasRef} width={160} height={160} className="w-full h-full object-contain" />
                </div>
                <p className="text-xs font-medium text-slate-700 mt-2">3. Sign-Face ROI Mask</p>
                <p className="text-[11px] text-slate-500">Amber = occluded sign pixels</p>
              </div>
            </div>

            {/* Interactive Controls */}
            <div className="w-full xl:w-72 space-y-4 pt-4 xl:pt-0 xl:pl-6 border-t xl:border-t-0 xl:border-l border-slate-200">
              <div>
                <label htmlFor="inspect-class" className="block text-xs font-medium text-slate-700 mb-1.5">
                  Traffic Sign Class
                </label>
                <select
                  id="inspect-class"
                  value={inspectClassId}
                  onChange={(e) => setInspectClassId(Number(e.target.value))}
                  className="w-full px-3 py-2 text-xs bg-white border border-slate-300 rounded-md text-slate-900 focus:outline-none focus:border-blue-600"
                >
                  {SIGN_CLASSES.map((c) => (
                    <option key={c.id} value={c.id}>
                      GTSRB #{c.gtsrbId} — {c.name}
                    </option>
                  ))}
                </select>
              </div>

              <div>
                <span className="block text-xs font-medium text-slate-700 mb-1.5">Occluder Type</span>
                <div className="grid grid-cols-3 gap-1.5">
                  {(['none', 'leaves', 'mud', 'graffiti', 'snow'] as OccluderType[]).map((type) => (
                    <button
                      key={type}
                      type="button"
                      onClick={() => setInspectOccluder(type)}
                      className={`px-2 py-1.5 text-xs font-medium rounded border transition-colors whitespace-nowrap shrink-0 ${
                        inspectOccluder === type
                          ? 'bg-slate-900 text-white border-slate-900'
                          : 'bg-white text-slate-600 border-slate-200 hover:bg-slate-50'
                      }`}
                    >
                      {type === 'none' ? 'Clear' : type.charAt(0).toUpperCase() + type.slice(1)}
                    </button>
                  ))}
                </div>
              </div>

              <div>
                <div className="flex justify-between text-xs mb-1">
                  <label htmlFor="inspect-sev" className="font-medium text-slate-700">Occluder Severity</label>
                  <span className="font-mono tabular-nums text-slate-900">{Math.round(inspectSeverity * 100)}%</span>
                </div>
                <input
                  id="inspect-sev"
                  type="range"
                  min={0.15}
                  max={1.0}
                  step={0.05}
                  disabled={inspectOccluder === 'none'}
                  value={inspectSeverity}
                  onChange={(e) => setInspectSeverity(Number(e.target.value))}
                  className="w-full disabled:opacity-40"
                />
              </div>

              <button
                type="button"
                onClick={() => setInspectSeed((s) => s + 137)}
                className="w-full px-3 py-2 text-xs font-medium text-slate-700 bg-slate-100 hover:bg-slate-200 rounded-md transition-colors whitespace-nowrap shrink-0"
              >
                Randomize Placement Seed
              </button>
            </div>
          </div>
        </section>

        {/* Dataset Gallery */}
        <section className="bg-white border border-slate-200 rounded-lg p-5">
          <div className="flex flex-wrap items-center justify-between gap-3 mb-4">
            <div>
              <h3 className="text-sm font-semibold text-slate-900">
                48×48 Training Tensor Batch Preview
              </h3>
              <p className="text-xs text-slate-500">
                Showing {filteredSamples.length} of {dataset.length} generated RGB samples
              </p>
            </div>

            <div className="flex flex-wrap items-center gap-1 p-1 bg-slate-100 rounded-md">
              {(['all', 'clear', 'occluded', 'leaves', 'mud', 'graffiti', 'snow'] as const).map((f) => (
                <button
                  key={f}
                  type="button"
                  onClick={() => setGalleryFilter(f)}
                  className={`px-2.5 py-1 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 ${
                    galleryFilter === f
                      ? 'bg-white text-slate-900 shadow-xs'
                      : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  {f.charAt(0).toUpperCase() + f.slice(1)}
                </button>
              ))}
            </div>
          </div>

          <div className="grid grid-cols-2 sm:grid-cols-4 md:grid-cols-6 gap-3">
            {filteredSamples.map((sample) => (
              <div
                key={sample.id}
                className="border border-slate-200 rounded-md p-2 bg-slate-50/50"
              >
                <div className="aspect-square rounded overflow-hidden bg-slate-200 mb-1.5">
                  <img
                    src={sample.dataUrl}
                    alt={`${sample.className} (${sample.occluderType})`}
                    className="w-full h-full object-cover"
                    style={{ imageRendering: 'pixelated' }}
                  />
                </div>
                <div className="text-[11px] font-medium text-slate-900 truncate" title={sample.className}>
                  {SIGN_CLASSES[sample.classId].shortName}
                </div>
                <div className="flex items-center justify-between text-[10px] font-mono tabular-nums text-slate-500 mt-0.5">
                  <span className={sample.isOccluded ? 'text-amber-700 font-medium' : 'text-emerald-700'}>
                    {sample.isOccluded ? sample.occluderType : 'clear'}
                  </span>
                  <span>{sample.coveragePct.toFixed(0)}%</span>
                </div>
              </div>
            ))}
          </div>
        </section>
      </div>
    </div>
  );
}
