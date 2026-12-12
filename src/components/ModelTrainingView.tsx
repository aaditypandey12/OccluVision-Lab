import React from 'react';
import { Play, Square } from 'lucide-react';
import { EpochMetrics, TrainingConfig } from '../ml/types';
import { ArchitectureDiagram, TrainingCurvesChart } from './SvgCharts';

interface ModelTrainingViewProps {
  config: TrainingConfig;
  setConfig: React.Dispatch<React.SetStateAction<TrainingConfig>>;
  isTraining: boolean;
  history: EpochMetrics[];
  paramCount: number | null;
  backendName: string;
  onStartTraining: () => void;
  onStopTraining: () => void;
}

export function ModelTrainingView({
  config,
  setConfig,
  isTraining,
  history,
  paramCount,
  backendName,
  onStartTraining,
  onStopTraining,
}: ModelTrainingViewProps) {
  const latest = history.length > 0 ? history[history.length - 1] : null;

  return (
    <div className="grid grid-cols-1 lg:grid-cols-[320px_1fr] gap-6 items-start">
      {/* Left Hyperparameter Console */}
      <aside className="bg-white border border-slate-200 rounded-lg p-5 space-y-6">
        <div>
          <h2 className="text-sm font-semibold text-slate-900">Multi-Task Training Config</h2>
          <p className="text-xs text-slate-500 mt-1 leading-relaxed">
            Jointly optimize softmax sign classification and binary occlusion detection in WebGL/CPU TensorFlow.js.
          </p>
        </div>

        <div className="space-y-4 pt-4 border-t border-slate-100">
          <div>
            <div className="flex justify-between text-xs mb-1.5">
              <label htmlFor="hp-epochs" className="font-medium text-slate-700">Training Epochs</label>
              <span className="font-mono tabular-nums text-slate-900 font-medium">{config.epochs}</span>
            </div>
            <input
              id="hp-epochs"
              type="range"
              min={4}
              max={20}
              step={2}
              disabled={isTraining}
              value={config.epochs}
              onChange={(e) => setConfig((p) => ({ ...p, epochs: Number(e.target.value) }))}
              className="w-full"
            />
          </div>

          <div>
            <div className="flex justify-between text-xs mb-1.5">
              <label htmlFor="hp-batch" className="font-medium text-slate-700">Batch Size</label>
              <span className="font-mono tabular-nums text-slate-900 font-medium">{config.batchSize}</span>
            </div>
            <select
              id="hp-batch"
              disabled={isTraining}
              value={config.batchSize}
              onChange={(e) => setConfig((p) => ({ ...p, batchSize: Number(e.target.value) }))}
              className="w-full px-3 py-2 text-xs bg-white border border-slate-300 rounded-md text-slate-900 font-mono"
            >
              <option value={16}>16 samples / step</option>
              <option value={32}>32 samples / step</option>
              <option value={64}>64 samples / step</option>
            </select>
          </div>

          <div>
            <div className="flex justify-between text-xs mb-1.5">
              <label htmlFor="hp-lr" className="font-medium text-slate-700">Adam Learning Rate</label>
              <span className="font-mono tabular-nums text-slate-900 font-medium">{config.learningRate}</span>
            </div>
            <select
              id="hp-lr"
              disabled={isTraining}
              value={config.learningRate}
              onChange={(e) => setConfig((p) => ({ ...p, learningRate: Number(e.target.value) }))}
              className="w-full px-3 py-2 text-xs bg-white border border-slate-300 rounded-md text-slate-900 font-mono"
            >
              <option value={0.0005}>0.0005</option>
              <option value={0.001}>0.0010 (Default)</option>
              <option value={0.002}>0.0020</option>
              <option value={0.003}>0.0030</option>
            </select>
          </div>

          <div>
            <div className="flex justify-between text-xs mb-1.5">
              <label htmlFor="hp-lambda" className="font-medium text-slate-700">Occlusion Loss Weight (λ)</label>
              <span className="font-mono tabular-nums text-slate-900 font-medium">{config.occlusionLossWeight.toFixed(2)}</span>
            </div>
            <input
              id="hp-lambda"
              type="range"
              min={0.5}
              max={2.5}
              step={0.25}
              disabled={isTraining}
              value={config.occlusionLossWeight}
              onChange={(e) => setConfig((p) => ({ ...p, occlusionLossWeight: Number(e.target.value) }))}
              className="w-full"
            />
            <p className="text-[11px] text-slate-500 mt-1 font-mono">
              L = L_cls + {config.occlusionLossWeight.toFixed(2)} · L_occ
            </p>
          </div>
        </div>

        <div className="pt-4 border-t border-slate-100 space-y-3">
          {!isTraining ? (
            <button
              type="button"
              onClick={onStartTraining}
              className="w-full flex items-center justify-center gap-2 px-4 py-2.5 bg-blue-600 hover:bg-blue-700 text-white text-xs font-semibold rounded-md transition-colors whitespace-nowrap shrink-0"
            >
              <Play className="w-3.5 h-3.5" />
              Train Dual-Head CNN
            </button>
          ) : (
            <button
              type="button"
              onClick={onStopTraining}
              className="w-full flex items-center justify-center gap-2 px-4 py-2.5 bg-rose-600 hover:bg-rose-700 text-white text-xs font-semibold rounded-md transition-colors whitespace-nowrap shrink-0"
            >
              <Square className="w-3.5 h-3.5" />
              Stop After Epoch
            </button>
          )}

          <div className="grid grid-cols-2 gap-y-1.5 text-xs pt-1">
            <span className="text-slate-500">Runtime Backend</span>
            <span className="font-mono text-right text-slate-800 uppercase">{backendName}</span>
            <span className="text-slate-500">Trainable Params</span>
            <span className="font-mono tabular-nums text-right text-slate-800">
              {paramCount ? paramCount.toLocaleString() : '—'}
            </span>
          </div>
        </div>
      </aside>

      {/* Main Training Telemetry */}
      <div className="space-y-6">
        <ArchitectureDiagram paramCount={paramCount} />

        {/* 4-Column Metric Strip */}
        <div className="grid grid-cols-2 sm:grid-cols-4 bg-white border border-slate-200 rounded-lg divide-y sm:divide-y-0 sm:divide-x divide-slate-200">
          <div className="p-4">
            <span className="block text-[11px] font-medium text-slate-500 uppercase tracking-wider">Epoch Progress</span>
            <div className="text-2xl font-mono font-semibold tabular-nums text-slate-900 mt-1">
              {latest ? `${latest.epoch}/${config.epochs}` : `0/${config.epochs}`}
            </div>
            <span className="block text-[11px] font-mono text-slate-500 mt-0.5">
              {isTraining ? 'Fitting batch gradients' : latest ? `${latest.durationMs} ms/epoch` : 'Ready to train'}
            </span>
          </div>

          <div className="p-4">
            <span className="block text-[11px] font-medium text-slate-500 uppercase tracking-wider">Val Sign Accuracy</span>
            <div className="text-2xl font-mono font-semibold tabular-nums text-blue-700 mt-1">
              {latest ? `${(latest.valClassAcc * 100).toFixed(1)}%` : '—'}
            </div>
            <span className="block text-[11px] font-mono text-slate-500 mt-0.5">
              Head 1 · 8-Class Softmax
            </span>
          </div>

          <div className="p-4">
            <span className="block text-[11px] font-medium text-slate-500 uppercase tracking-wider">Val Occlusion Recall</span>
            <div className="text-2xl font-mono font-semibold tabular-nums text-emerald-700 mt-1">
              {latest ? `${(latest.valRecall * 100).toFixed(1)}%` : '—'}
            </div>
            <span className="block text-[11px] font-mono text-slate-500 mt-0.5">
              Head 2 · Safety Sensitivity
            </span>
          </div>

          <div className="p-4">
            <span className="block text-[11px] font-medium text-slate-500 uppercase tracking-wider">Val Occlusion Precision</span>
            <div className="text-2xl font-mono font-semibold tabular-nums text-amber-700 mt-1">
              {latest ? `${(latest.valPrecision * 100).toFixed(1)}%` : '—'}
            </div>
            <span className="block text-[11px] font-mono text-slate-500 mt-0.5">
              F1: {latest ? latest.valF1.toFixed(3) : '—'}
            </span>
          </div>
        </div>

        <TrainingCurvesChart history={history} />

        {/* Epoch Log Table */}
        {history.length > 0 && (
          <div className="bg-white border border-slate-200 rounded-lg overflow-hidden">
            <div className="px-5 py-3.5 border-b border-slate-200 flex items-center justify-between">
              <h3 className="text-sm font-semibold text-slate-900">Epoch Telemetry Log</h3>
              <span className="text-xs font-mono text-slate-500">Eval threshold τ = 0.50</span>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-xs text-left">
                <thead className="bg-slate-50 text-slate-500 border-b border-slate-200">
                  <tr>
                    <th className="py-2.5 px-4 font-medium">Epoch</th>
                    <th className="py-2.5 px-4 font-medium text-right">Total Loss</th>
                    <th className="py-2.5 px-4 font-medium text-right">Class Loss</th>
                    <th className="py-2.5 px-4 font-medium text-right">Occ Loss</th>
                    <th className="py-2.5 px-4 font-medium text-right">Val Sign Acc</th>
                    <th className="py-2.5 px-4 font-medium text-right">Val Occ Prec</th>
                    <th className="py-2.5 px-4 font-medium text-right">Val Occ Recall</th>
                    <th className="py-2.5 px-4 font-medium text-right">Val F1</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 font-mono tabular-nums text-slate-700">
                  {history.map((m) => (
                    <tr key={m.epoch} className="hover:bg-slate-50">
                      <td className="py-2 px-4 font-semibold text-slate-900">Epoch {m.epoch}</td>
                      <td className="py-2 px-4 text-right">{m.totalLoss.toFixed(4)}</td>
                      <td className="py-2 px-4 text-right">{m.classLoss.toFixed(4)}</td>
                      <td className="py-2 px-4 text-right">{m.occLoss.toFixed(4)}</td>
                      <td className="py-2 px-4 text-right text-blue-700">{(m.valClassAcc * 100).toFixed(1)}%</td>
                      <td className="py-2 px-4 text-right text-amber-700">{(m.valPrecision * 100).toFixed(1)}%</td>
                      <td className="py-2 px-4 text-right text-emerald-700">{(m.valRecall * 100).toFixed(1)}%</td>
                      <td className="py-2 px-4 text-right font-semibold">{m.valF1.toFixed(3)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
