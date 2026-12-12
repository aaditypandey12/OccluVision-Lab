import React, { useEffect, useMemo, useRef, useState } from 'react';
import { AlertTriangle, CheckCircle2, Eraser, Paintbrush, ShieldAlert, Upload } from 'lucide-react';
import {
  computeMetricsAtThreshold,
  DualHeadModelHandle,
  predictSingleImage,
  SingleInferenceResult,
} from '../ml/cnnModel';
import { INPUT_SIZE } from '../ml/datasetBuilder';
import { applySyntheticOcclusion } from '../ml/occluders';
import { renderCleanSign } from '../ml/signRenderer';
import { EvaluationSummary, OccluderType, SIGN_CLASSES } from '../ml/types';
import { PrecisionRecallChart } from './SvgCharts';

interface SafetyEvaluationViewProps {
  modelHandle: DualHeadModelHandle | null;
  evaluation: EvaluationSummary | null;
  isTraining: boolean;
  onStartTraining: () => void;
}

export function SafetyEvaluationView({
  modelHandle,
  evaluation,
  isTraining,
  onStartTraining,
}: SafetyEvaluationViewProps) {
  const [threshold, setThreshold] = useState<number>(0.4);
  const [sampleFilter, setSampleFilter] = useState<'all' | 'fn' | 'fp' | 'correct'>('all');

  // Interactive Testbench State
  const [testMode, setTestMode] = useState<'synthetic' | 'brush' | 'upload'>('synthetic');
  const [testClassId, setTestClassId] = useState<number>(4);
  const [testOccluder, setTestOccluder] = useState<OccluderType>('graffiti');
  const [testSeverity, setTestSeverity] = useState<number>(0.65);
  const [testSeed, setTestSeed] = useState<number>(8801);
  const [brushColor, setBrushColor] = useState<string>('#4A321F');
  const [isDrawing, setIsDrawing] = useState<boolean>(false);
  const [uploadedImg, setUploadedImg] = useState<HTMLImageElement | null>(null);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [inference, setInference] = useState<SingleInferenceResult | null>(null);

  const testCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const heatmapCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const activeMetrics = useMemo(() => {
    if (!evaluation) return null;
    return computeMetricsAtThreshold(evaluation.predictions, threshold);
  }, [evaluation, threshold]);

  const runInferenceFromCanvas = () => {
    if (!modelHandle || !testCanvasRef.current) return;
    const canvas = testCanvasRef.current;
    // Downsample 144x144 canvas to 48x48 tensor input
    const tmp = document.createElement('canvas');
    tmp.width = INPUT_SIZE;
    tmp.height = INPUT_SIZE;
    const tctx = tmp.getContext('2d', { willReadFrequently: true })!;
    tctx.drawImage(canvas, 0, 0, INPUT_SIZE, INPUT_SIZE);
    const imgData = tctx.getImageData(0, 0, INPUT_SIZE, INPUT_SIZE);

    const res = predictSingleImage(modelHandle, imgData);
    setInference(res);

    // Render 12x12 activation grid overlay onto heatmap canvas
    if (heatmapCanvasRef.current) {
      const hCanvas = heatmapCanvasRef.current;
      const hctx = hCanvas.getContext('2d')!;
      const size = hCanvas.width;
      hctx.clearRect(0, 0, size, size);
      hctx.drawImage(canvas, 0, 0, size, size);

      const grid = res.activationGrid;
      const rows = grid.length;
      const cols = grid[0]?.length || rows;
      const cellW = size / cols;
      const cellH = size / rows;

      for (let r = 0; r < rows; r++) {
        for (let c = 0; c < cols; c++) {
          const v = grid[r][c];
          // Thermal ramp: low=transparent blue, high=amber/crimson
          const red = Math.round(v > 0.5 ? 239 : v * 2 * 245);
          const green = Math.round(v > 0.5 ? (1 - (v - 0.5) * 2) * 165 : v * 158);
          const blue = Math.round((1 - v) * 220);
          hctx.fillStyle = `rgba(${red}, ${green}, ${blue}, ${(0.18 + v * 0.52).toFixed(2)})`;
          hctx.fillRect(c * cellW, r * cellH, cellW + 0.5, cellH + 0.5);
        }
      }
    }
  };

  // Re-render testbench canvas when synthetic/upload parameters change
  useEffect(() => {
    if (!modelHandle || !testCanvasRef.current) return;
    const canvas = testCanvasRef.current;
    const ctx = canvas.getContext('2d', { willReadFrequently: true })!;
    const size = canvas.width;

    if (testMode === 'upload') {
      if (!uploadedImg) return;
      ctx.clearRect(0, 0, size, size);
      // Center-crop square from uploaded photo
      const minSide = Math.min(uploadedImg.width, uploadedImg.height);
      const sx = (uploadedImg.width - minSide) / 2;
      const sy = (uploadedImg.height - minSide) / 2;
      ctx.drawImage(uploadedImg, sx, sy, minSide, minSide, 0, 0, size, size);
      runInferenceFromCanvas();
      return;
    }

    const clean = renderCleanSign({
      classId: testClassId,
      size,
      seed: testSeed,
      jitter: true,
    });

    if (testMode === 'synthetic') {
      const occ = applySyntheticOcclusion(clean, {
        type: testOccluder,
        severity: testSeverity,
        seed: testSeed + 77,
      });
      ctx.clearRect(0, 0, size, size);
      ctx.drawImage(occ.canvas, 0, 0);
    } else {
      // Brush mode initializes with a clean sign for manual painting
      ctx.clearRect(0, 0, size, size);
      ctx.drawImage(clean.canvas, 0, 0);
    }
    runInferenceFromCanvas();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [modelHandle, testMode, testClassId, testOccluder, testSeverity, testSeed, uploadedImg]);

  const paintBrushPoint = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (testMode !== 'brush' || !testCanvasRef.current) return;
    const canvas = testCanvasRef.current;
    const rect = canvas.getBoundingClientRect();
    const x = ((e.clientX - rect.left) / rect.width) * canvas.width;
    const y = ((e.clientY - rect.top) / rect.height) * canvas.height;
    const ctx = canvas.getContext('2d')!;
    ctx.fillStyle = brushColor;
    ctx.beginPath();
    ctx.arc(x, y, 10, 0, Math.PI * 2);
    ctx.fill();
  };

  const handleFileUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setUploadError(null);
    const reader = new FileReader();
    reader.onload = () => {
      const img = new Image();
      img.onload = () => {
        setUploadedImg(img);
        setTestMode('upload');
      };
      img.onerror = () => setUploadError('Unable to decode image file.');
      img.src = reader.result as string;
    };
    reader.readAsDataURL(file);
  };

  const filteredValSamples = useMemo(() => {
    if (!evaluation) return [];
    return evaluation.predictions
      .filter((p) => {
        const predOcc = p.predictedOccProb >= threshold;
        if (sampleFilter === 'fn') return p.trueOccluded && !predOcc;
        if (sampleFilter === 'fp') return !p.trueOccluded && predOcc;
        if (sampleFilter === 'correct') return p.trueOccluded === predOcc && p.predictedClassId === p.classId;
        return true;
      })
      .slice(0, 24);
  }, [evaluation, threshold, sampleFilter]);

  if (!modelHandle || !evaluation || !activeMetrics) {
    return (
      <div className="bg-white border border-slate-200 rounded-lg p-12 text-center max-w-2xl mx-auto my-8">
        <ShieldAlert className="w-8 h-8 text-slate-400 mx-auto mb-3" />
        <h2 className="text-base font-semibold text-slate-900">
          Model Training Required for Safety Evaluation
        </h2>
        <p className="text-xs text-slate-500 mt-1.5 leading-relaxed max-w-md mx-auto">
          Train the dual-head CNN first to compute validation Precision, Recall, Confusion Matrix, Precision–Recall curves, and test live occlusion inference.
        </p>
        <button
          type="button"
          disabled={isTraining}
          onClick={onStartTraining}
          className="mt-5 px-5 py-2.5 bg-blue-600 hover:bg-blue-700 disabled:bg-slate-400 text-white text-xs font-semibold rounded-md transition-colors whitespace-nowrap shrink-0"
        >
          {isTraining ? 'Training in Progress...' : 'Train Dual-Head CNN Now'}
        </button>
      </div>
    );
  }

  // Determine AV safety status for current testbench sample
  const safetyDecision = (() => {
    if (!inference) return null;
    const isOcc = inference.occlusionProbability >= threshold;
    const lowConf = inference.classConfidence < 0.65;
    if (isOcc) {
      return {
        level: 'warning' as const,
        label: 'Occlusion Flagged — Cautious Slowdown',
        detail: `P(occluded) = ${(inference.occlusionProbability * 100).toFixed(1)}% exceeds safety cutoff τ = ${(threshold * 100).toFixed(0)}%. Trigger sensor cross-check & speed reduction.`,
      };
    }
    if (lowConf) {
      return {
        level: 'critical' as const,
        label: 'Low Class Confidence — Alert Driver',
        detail: `Classification confidence ${(inference.classConfidence * 100).toFixed(1)}% is below safe autonomy margin despite low occlusion score.`,
      };
    }
    return {
      level: 'nominal' as const,
      label: 'Clear Sign — Normal Cruise',
      detail: `Sign reliably classified as ${inference.predictedClassName} with low occlusion risk (${(inference.occlusionProbability * 100).toFixed(1)}%).`,
    };
  })();

  return (
    <div className="space-y-6">
      {/* Operating Threshold & Safety Metrics Bar */}
      <section className="bg-white border border-slate-200 rounded-lg p-5">
        <div className="flex flex-wrap items-center justify-between gap-4 pb-4 border-b border-slate-200">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              Autonomous Safety Operating Threshold (τ)
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Lowering τ increases Occlusion Recall and minimizes missed occluded signs (False Negatives)
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-3">
            <button
              type="button"
              onClick={() => setThreshold(0.35)}
              className={`px-3 py-1.5 text-xs font-medium rounded border transition-colors whitespace-nowrap shrink-0 ${
                Math.abs(threshold - 0.35) < 0.01
                  ? 'bg-amber-50 border-amber-600 text-amber-900'
                  : 'bg-white border-slate-200 text-slate-700 hover:bg-slate-50'
              }`}
            >
              Safety-Critical (τ = 0.35)
            </button>
            <button
              type="button"
              onClick={() => setThreshold(0.5)}
              className={`px-3 py-1.5 text-xs font-medium rounded border transition-colors whitespace-nowrap shrink-0 ${
                Math.abs(threshold - 0.5) < 0.01
                  ? 'bg-blue-50 border-blue-600 text-blue-900'
                  : 'bg-white border-slate-200 text-slate-700 hover:bg-slate-50'
              }`}
            >
              Balanced (τ = 0.50)
            </button>
            <div className="flex items-center gap-2 pl-2">
              <input
                type="range"
                min={0.1}
                max={0.9}
                step={0.05}
                value={threshold}
                onChange={(e) => setThreshold(Number(e.target.value))}
                className="w-32"
                aria-label="Occlusion detection threshold"
              />
              <span className="font-mono tabular-nums text-xs font-semibold text-slate-900 w-12 text-right">
                τ={threshold.toFixed(2)}
              </span>
            </div>
          </div>
        </div>

        <div className="grid grid-cols-2 sm:grid-cols-5 divide-y sm:divide-y-0 sm:divide-x divide-slate-200 pt-4">
          <div className="pr-4 py-1">
            <span className="block text-[11px] font-medium text-slate-500 uppercase tracking-wider">Occlusion Precision</span>
            <div className="text-2xl font-mono font-semibold tabular-nums text-amber-700 mt-1">
              {(activeMetrics.precision * 100).toFixed(1)}%
            </div>
            <span className="text-[11px] font-mono text-slate-500">TP / (TP + FP)</span>
          </div>

          <div className="sm:px-4 py-1">
            <span className="block text-[11px] font-medium text-slate-500 uppercase tracking-wider">Occlusion Recall</span>
            <div className="text-2xl font-mono font-semibold tabular-nums text-emerald-700 mt-1">
              {(activeMetrics.recall * 100).toFixed(1)}%
            </div>
            <span className="text-[11px] font-mono text-slate-500">TP / (TP + FN)</span>
          </div>

          <div className="sm:px-4 py-1">
            <span className="block text-[11px] font-medium text-slate-500 uppercase tracking-wider">F1-Score</span>
            <div className="text-2xl font-mono font-semibold tabular-nums text-slate-900 mt-1">
              {activeMetrics.f1.toFixed(3)}
            </div>
            <span className="text-[11px] font-mono text-slate-500">ROC-AUC: {evaluation.rocAuc.toFixed(3)}</span>
          </div>

          <div className="sm:px-4 py-1">
            <span className="block text-[11px] font-medium text-slate-500 uppercase tracking-wider">Missed Occlusion Rate</span>
            <div className={`text-2xl font-mono font-semibold tabular-nums mt-1 ${activeMetrics.falseNegativeRate > 0.15 ? 'text-rose-700' : 'text-slate-900'}`}>
              {(activeMetrics.falseNegativeRate * 100).toFixed(1)}%
            </div>
            <span className="text-[11px] font-mono text-slate-500">FNR = {activeMetrics.fn} missed</span>
          </div>

          <div className="sm:pl-4 py-1">
            <span className="block text-[11px] font-medium text-slate-500 uppercase tracking-wider">Sign Class Accuracy</span>
            <div className="text-2xl font-mono font-semibold tabular-nums text-blue-700 mt-1">
              {(evaluation.classAccuracy * 100).toFixed(1)}%
            </div>
            <span className="text-[11px] font-mono text-slate-500">n = {evaluation.predictions.length} val</span>
          </div>
        </div>
      </section>

      {/* Confusion Matrix + PR Curve + Occluder Breakdown */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <PrecisionRecallChart
          curve={evaluation.prCurve}
          activeThreshold={threshold}
          prAuc={evaluation.prAuc}
          onSelectThreshold={setThreshold}
        />

        <div className="bg-white border border-slate-200 rounded-lg p-5 space-y-5">
          <div>
            <h3 className="text-sm font-semibold text-slate-900">Occlusion Confusion Matrix</h3>
            <p className="text-xs text-slate-500">Binary detection matrix evaluated at threshold τ = {threshold.toFixed(2)}</p>
          </div>

          <div className="grid grid-cols-[90px_1fr_1fr] gap-2 text-xs">
            <div />
            <div className="text-center font-medium text-slate-600 pb-1">Pred: Clear (0)</div>
            <div className="text-center font-medium text-slate-600 pb-1">Pred: Occluded (1)</div>

            <div className="flex items-center font-medium text-slate-600">True: Clear (0)</div>
            <div className="border border-slate-200 bg-slate-50 rounded p-3 text-center">
              <div className="text-xl font-mono font-semibold tabular-nums text-slate-900">{activeMetrics.tn}</div>
              <div className="text-[11px] text-slate-500">True Negative</div>
            </div>
            <div className="border border-amber-200 bg-amber-50/70 rounded p-3 text-center">
              <div className="text-xl font-mono font-semibold tabular-nums text-amber-900">{activeMetrics.fp}</div>
              <div className="text-[11px] text-amber-800">False Alarm (FP)</div>
            </div>

            <div className="flex items-center font-medium text-slate-600">True: Occluded</div>
            <div className="border border-rose-200 bg-rose-50/70 rounded p-3 text-center">
              <div className="text-xl font-mono font-semibold tabular-nums text-rose-900">{activeMetrics.fn}</div>
              <div className="text-[11px] text-rose-800">Missed Safety Risk (FN)</div>
            </div>
            <div className="border border-emerald-200 bg-emerald-50/70 rounded p-3 text-center">
              <div className="text-xl font-mono font-semibold tabular-nums text-emerald-900">{activeMetrics.tp}</div>
              <div className="text-[11px] text-emerald-800">True Positive (TP)</div>
            </div>
          </div>

          {/* Per-Occluder Breakdown */}
          <div className="pt-2 border-t border-slate-100">
            <h4 className="text-xs font-semibold text-slate-800 mb-2">Robustness by Occluder Category</h4>
            <table className="w-full text-xs">
              <thead className="text-slate-500 border-b border-slate-200">
                <tr>
                  <th className="py-1.5 text-left font-medium">Occluder</th>
                  <th className="py-1.5 text-right font-medium">Count</th>
                  <th className="py-1.5 text-right font-medium">Sign Acc</th>
                  <th className="py-1.5 text-right font-medium">Mean P(occ)</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
                {evaluation.perOccluderStats.map((row) => (
                  <tr key={row.occluderType}>
                    <td className="py-1.5 font-sans font-medium text-slate-800 capitalize">
                      {row.occluderType === 'none' ? 'Clear (No Occluder)' : row.occluderType}
                    </td>
                    <td className="py-1.5 text-right text-slate-600">{row.count}</td>
                    <td className="py-1.5 text-right text-blue-700">{(row.classAcc * 100).toFixed(1)}%</td>
                    <td className="py-1.5 text-right text-slate-900">{(row.meanOccProb * 100).toFixed(1)}%</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>

      {/* Live Interactive Perception & Safety Simulator */}
      <section className="bg-white border border-slate-200 rounded-lg p-5">
        <div className="flex flex-wrap items-center justify-between gap-3 mb-5 pb-4 border-b border-slate-200">
          <div>
            <h3 className="text-base font-semibold text-slate-900">
              Interactive Autonomous Perception Probe
            </h3>
            <p className="text-xs text-slate-500">
              Simulate synthetic occlusions, paint manual occluders directly onto a sign, or upload a real-world photo
            </p>
          </div>

          <div className="flex items-center gap-1 p-1 bg-slate-100 rounded-md">
            <button
              type="button"
              onClick={() => setTestMode('synthetic')}
              className={`px-3 py-1.5 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 ${
                testMode === 'synthetic' ? 'bg-white text-slate-900 shadow-xs' : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              Synthetic Occluder
            </button>
            <button
              type="button"
              onClick={() => setTestMode('brush')}
              className={`flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 ${
                testMode === 'brush' ? 'bg-white text-slate-900 shadow-xs' : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              <Paintbrush className="w-3.5 h-3.5" />
              Paint Occlusion
            </button>
            <button
              type="button"
              onClick={() => fileInputRef.current?.click()}
              className={`flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 ${
                testMode === 'upload' ? 'bg-white text-slate-900 shadow-xs' : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              <Upload className="w-3.5 h-3.5" />
              Upload Photo
            </button>
            <input
              ref={fileInputRef}
              type="file"
              accept="image/*"
              onChange={handleFileUpload}
              className="hidden"
            />
          </div>
        </div>

        {uploadError && (
          <p className="text-xs text-rose-700 mb-3">{uploadError}</p>
        )}

        <div className="grid grid-cols-1 lg:grid-cols-[340px_1fr] gap-6 items-start">
          {/* Canvases & Controls */}
          <div className="space-y-4">
            <div className="grid grid-cols-2 gap-3">
              <div>
                <div className="aspect-square border border-slate-200 rounded-md overflow-hidden bg-slate-100">
                  <canvas
                    ref={testCanvasRef}
                    width={144}
                    height={144}
                    onPointerDown={(e) => {
                      if (testMode !== 'brush') return;
                      setIsDrawing(true);
                      paintBrushPoint(e);
                    }}
                    onPointerMove={(e) => {
                      if (isDrawing && testMode === 'brush') paintBrushPoint(e);
                    }}
                    onPointerUp={() => {
                      if (isDrawing) {
                        setIsDrawing(false);
                        runInferenceFromCanvas();
                      }
                    }}
                    onPointerLeave={() => {
                      if (isDrawing) {
                        setIsDrawing(false);
                        runInferenceFromCanvas();
                      }
                    }}
                    className={`w-full h-full object-contain ${testMode === 'brush' ? 'cursor-crosshair touch-none' : ''}`}
                  />
                </div>
                <span className="block text-[11px] font-medium text-slate-700 mt-1.5">
                  {testMode === 'brush' ? 'Canvas (Drag to Paint)' : 'Sensor Input (48×48)'}
                </span>
              </div>

              <div>
                <div className="aspect-square border border-slate-200 rounded-md overflow-hidden bg-slate-900">
                  <canvas ref={heatmapCanvasRef} width={144} height={144} className="w-full h-full object-contain" />
                </div>
                <span className="block text-[11px] font-medium text-slate-700 mt-1.5">
                  Conv3 Spatial Activation
                </span>
              </div>
            </div>

            {testMode !== 'upload' && (
              <div className="space-y-3 pt-2 border-t border-slate-100">
                <div>
                  <label htmlFor="probe-class" className="block text-xs font-medium text-slate-700 mb-1">
                    Sign Class
                  </label>
                  <select
                    id="probe-class"
                    value={testClassId}
                    onChange={(e) => setTestClassId(Number(e.target.value))}
                    className="w-full px-2.5 py-1.5 text-xs bg-white border border-slate-300 rounded-md"
                  >
                    {SIGN_CLASSES.map((c) => (
                      <option key={c.id} value={c.id}>
                        {c.name} (GTSRB #{c.gtsrbId})
                      </option>
                    ))}
                  </select>
                </div>

                {testMode === 'synthetic' ? (
                  <>
                    <div className="grid grid-cols-5 gap-1">
                      {(['none', 'leaves', 'mud', 'graffiti', 'snow'] as OccluderType[]).map((ot) => (
                        <button
                          key={ot}
                          type="button"
                          onClick={() => setTestOccluder(ot)}
                          className={`py-1.5 text-[11px] font-medium rounded border whitespace-nowrap shrink-0 ${
                            testOccluder === ot
                              ? 'bg-slate-900 text-white border-slate-900'
                              : 'bg-white text-slate-600 border-slate-200 hover:bg-slate-50'
                          }`}
                        >
                          {ot === 'none' ? 'Clear' : ot.charAt(0).toUpperCase() + ot.slice(1)}
                        </button>
                      ))}
                    </div>

                    <div>
                      <div className="flex justify-between text-xs mb-1">
                        <span className="text-slate-600">Severity</span>
                        <span className="font-mono tabular-nums">{Math.round(testSeverity * 100)}%</span>
                      </div>
                      <input
                        type="range"
                        min={0.15}
                        max={1.0}
                        step={0.05}
                        disabled={testOccluder === 'none'}
                        value={testSeverity}
                        onChange={(e) => setTestSeverity(Number(e.target.value))}
                        className="w-full"
                      />
                    </div>

                    <button
                      type="button"
                      onClick={() => setTestSeed((s) => s + 53)}
                      className="w-full py-1.5 text-xs font-medium text-slate-700 bg-slate-100 hover:bg-slate-200 rounded-md whitespace-nowrap shrink-0"
                    >
                      New Random Placement
                    </button>
                  </>
                ) : (
                  <div className="space-y-2">
                    <div className="flex items-center justify-between text-xs">
                      <span className="text-slate-600 font-medium">Brush Material</span>
                      <button
                        type="button"
                        onClick={() => setTestSeed((s) => s + 1)}
                        className="flex items-center gap-1 text-slate-600 hover:text-slate-900"
                      >
                        <Eraser className="w-3 h-3" /> Reset Sign
                      </button>
                    </div>
                    <div className="grid grid-cols-4 gap-1.5">
                      {[
                        { label: 'Mud', hex: '#4A321F' },
                        { label: 'Leaf', hex: '#3D6B35' },
                        { label: 'Paint', hex: '#7E22CE' },
                        { label: 'Snow', hex: '#F1F5F9' },
                      ].map((b) => (
                        <button
                          key={b.label}
                          type="button"
                          onClick={() => setBrushColor(b.hex)}
                          className={`py-1.5 text-xs rounded border flex items-center justify-center gap-1.5 whitespace-nowrap shrink-0 ${
                            brushColor === b.hex ? 'border-slate-900 bg-slate-100 font-semibold' : 'border-slate-200 bg-white'
                          }`}
                        >
                          <span className="w-2.5 h-2.5 rounded-full border border-slate-300" style={{ backgroundColor: b.hex }} />
                          {b.label}
                        </button>
                      ))}
                    </div>
                  </div>
                )}
              </div>
            )}
          </div>

          {/* Dual-Head Output Readout & Autonomous Driving Policy */}
          {inference && safetyDecision && (
            <div className="space-y-5">
              {/* AV Safety Decision Banner */}
              <div
                className={`p-4 rounded-md border flex items-start gap-3 ${
                  safetyDecision.level === 'warning'
                    ? 'bg-amber-50 border-amber-300 text-amber-950'
                    : safetyDecision.level === 'critical'
                    ? 'bg-rose-50 border-rose-300 text-rose-950'
                    : 'bg-emerald-50 border-emerald-300 text-emerald-950'
                }`}
              >
                {safetyDecision.level === 'nominal' ? (
                  <CheckCircle2 className="w-5 h-5 text-emerald-700 shrink-0 mt-0.5" />
                ) : (
                  <AlertTriangle
                    className={`w-5 h-5 shrink-0 mt-0.5 ${
                      safetyDecision.level === 'warning' ? 'text-amber-700' : 'text-rose-700'
                    }`}
                  />
                )}
                <div>
                  <div className="text-sm font-semibold">{safetyDecision.label}</div>
                  <p className="text-xs mt-1 opacity-90">{safetyDecision.detail}</p>
                </div>
              </div>

              <div className="grid grid-cols-1 md:grid-cols-2 gap-5">
                {/* Head 1 Output */}
                <div className="border border-slate-200 rounded-md p-4 space-y-3">
                  <div className="flex items-baseline justify-between">
                    <span className="text-xs font-semibold text-slate-900">Head 1 · Sign Classification</span>
                    <span className="text-xs font-mono text-blue-700 font-semibold">
                      {(inference.classConfidence * 100).toFixed(1)}%
                    </span>
                  </div>
                  <div className="text-lg font-semibold text-slate-900">{inference.predictedClassName}</div>
                  <div className="space-y-2 pt-1">
                    {inference.classProbs
                      .map((prob, idx) => ({ prob, spec: SIGN_CLASSES[idx] }))
                      .sort((a, b) => b.prob - a.prob)
                      .slice(0, 4)
                      .map(({ prob, spec }) => (
                        <div key={spec.id} className="space-y-1">
                          <div className="flex justify-between text-[11px]">
                            <span className="text-slate-700">{spec.name}</span>
                            <span className="font-mono tabular-nums text-slate-600">{(prob * 100).toFixed(1)}%</span>
                          </div>
                          <div className="h-1.5 bg-slate-100 rounded-full overflow-hidden">
                            <div
                              className="h-full bg-blue-600"
                              style={{ width: `${Math.min(100, prob * 100)}%` }}
                            />
                          </div>
                        </div>
                      ))}
                  </div>
                </div>

                {/* Head 2 Output */}
                <div className="border border-slate-200 rounded-md p-4 space-y-3">
                  <div className="flex items-baseline justify-between">
                    <span className="text-xs font-semibold text-slate-900">Head 2 · Occlusion Detection</span>
                    <span className="text-xs font-mono text-slate-500">Threshold τ = {threshold.toFixed(2)}</span>
                  </div>
                  <div className="text-2xl font-mono font-semibold tabular-nums text-slate-900">
                    P(occ) = {(inference.occlusionProbability * 100).toFixed(1)}%
                  </div>

                  {/* Probability Meter with Threshold Tick */}
                  <div className="relative pt-2 pb-1">
                    <div className="h-3 bg-slate-100 rounded-full overflow-hidden border border-slate-200">
                      <div
                        className={`h-full transition-all ${
                          inference.occlusionProbability >= threshold ? 'bg-amber-600' : 'bg-emerald-600'
                        }`}
                        style={{ width: `${Math.min(100, inference.occlusionProbability * 100)}%` }}
                      />
                    </div>
                    <div
                      className="absolute top-0 bottom-0 w-0.5 bg-slate-900"
                      style={{ left: `${threshold * 100}%` }}
                      title={`Operating threshold τ = ${threshold.toFixed(2)}`}
                    />
                  </div>
                  <div className="flex justify-between text-[11px] font-mono text-slate-500">
                    <span>0.00 Clear</span>
                    <span>τ={threshold.toFixed(2)}</span>
                    <span>1.00 Occluded</span>
                  </div>
                </div>
              </div>
            </div>
          )}
        </div>
      </section>

      {/* Validation Predictions Inspection Grid */}
      <section className="bg-white border border-slate-200 rounded-lg p-5">
        <div className="flex flex-wrap items-center justify-between gap-3 mb-4">
          <div>
            <h3 className="text-sm font-semibold text-slate-900">Validation Set Prediction Audit</h3>
            <p className="text-xs text-slate-500">
              Inspect individual validation samples to audit False Negatives (missed occlusions) and False Positives
            </p>
          </div>
          <div className="flex items-center gap-1 p-1 bg-slate-100 rounded-md">
            {(
              [
                { id: 'all', label: 'All Samples' },
                { id: 'fn', label: `Missed Occlusions (${activeMetrics.fn})` },
                { id: 'fp', label: `False Alarms (${activeMetrics.fp})` },
                { id: 'correct', label: 'Correct Dual-Head' },
              ] as const
            ).map((tab) => (
              <button
                key={tab.id}
                type="button"
                onClick={() => setSampleFilter(tab.id)}
                className={`px-2.5 py-1 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 ${
                  sampleFilter === tab.id ? 'bg-white text-slate-900 shadow-xs' : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                {tab.label}
              </button>
            ))}
          </div>
        </div>

        {filteredValSamples.length === 0 ? (
          <div className="py-8 text-center text-xs text-slate-500">
            Zero samples match this audit filter at threshold τ = {threshold.toFixed(2)}.
          </div>
        ) : (
          <div className="grid grid-cols-2 sm:grid-cols-4 md:grid-cols-6 gap-3">
            {filteredValSamples.map((p) => {
              const predOcc = p.predictedOccProb >= threshold;
              const isFn = p.trueOccluded && !predOcc;
              const isFp = !p.trueOccluded && predOcc;
              return (
                <div
                  key={p.id}
                  className={`border rounded-md p-2 ${
                    isFn ? 'border-rose-300 bg-rose-50/40' : isFp ? 'border-amber-300 bg-amber-50/40' : 'border-slate-200 bg-slate-50/40'
                  }`}
                >
                  <div className="aspect-square rounded overflow-hidden bg-slate-200 mb-1.5">
                    <img
                      src={p.dataUrl}
                      alt={p.className}
                      className="w-full h-full object-cover"
                      style={{ imageRendering: 'pixelated' }}
                    />
                  </div>
                  <div className="text-[11px] font-medium text-slate-900 truncate">
                    Pred: {SIGN_CLASSES[p.predictedClassId].shortName}
                  </div>
                  <div className="text-[10px] font-mono text-slate-500 truncate">
                    True: {SIGN_CLASSES[p.classId].shortName}
                  </div>
                  <div className="flex justify-between text-[10px] font-mono tabular-nums mt-1 pt-1 border-t border-slate-200/70">
                    <span>P(occ) {(p.predictedOccProb * 100).toFixed(0)}%</span>
                    <span className={p.trueOccluded ? 'text-amber-700' : 'text-emerald-700'}>
                      {p.trueOccluded ? 'OCC' : 'CLR'}
                    </span>
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </section>
    </div>
  );
}
