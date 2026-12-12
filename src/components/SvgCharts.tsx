import React, { useState } from 'react';
import { EpochMetrics, ThresholdMetrics } from '../ml/types';

export function ArchitectureDiagram({ paramCount }: { paramCount: number | null }) {
  return (
    <div className="bg-white border border-slate-200 rounded-lg p-5">
      <div className="flex flex-wrap items-baseline justify-between gap-2 mb-4">
        <h3 className="text-sm font-semibold text-slate-900">
          Dual-Head Multi-Task CNN Topology
        </h3>
        <div className="flex items-center gap-2 text-xs text-slate-500 font-mono tabular-nums">
          <span>Input 48×48×3</span>
          <span aria-hidden="true">·</span>
          <span>Shared 3-Stage Backbone</span>
          <span aria-hidden="true">·</span>
          <span>{paramCount ? `${paramCount.toLocaleString()} params` : '~78,400 params'}</span>
        </div>
      </div>

      <div className="w-full overflow-x-auto">
        <svg viewBox="0 0 880 210" className="w-full min-w-[660px] h-auto" role="img" aria-label="Dual-Head CNN Architecture Diagram">
          <defs>
            <marker id="arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
              <path d="M 0 1 L 10 5 L 0 9 z" fill="#64748B" />
            </marker>
          </defs>

          {/* Input Node */}
          <rect x="12" y="68" width="96" height="74" rx="6" fill="#F8FAFC" stroke="#CBD5E1" strokeWidth="1.2" />
          <text x="60" y="96" textAnchor="middle" className="fill-slate-900 text-[11px] font-semibold">RGB Image</text>
          <text x="60" y="114" textAnchor="middle" className="fill-slate-500 text-[10px] font-mono">48×48×3</text>
          <text x="60" y="129" textAnchor="middle" className="fill-slate-400 text-[9px]">Norm [0, 1]</text>

          <line x1="108" y1="105" x2="138" y2="105" stroke="#64748B" strokeWidth="1.4" markerEnd="url(#arrow)" />

          {/* Conv Block 1 */}
          <rect x="142" y="64" width="102" height="82" rx="6" fill="#F1F5F9" stroke="#CBD5E1" strokeWidth="1.2" />
          <text x="193" y="91" textAnchor="middle" className="fill-slate-900 text-[11px] font-semibold">Conv Block 1</text>
          <text x="193" y="108" textAnchor="middle" className="fill-slate-600 text-[10px] font-mono">16× 3×3 ReLU</text>
          <text x="193" y="123" textAnchor="middle" className="fill-slate-500 text-[9px] font-mono">BN + Pool 24×24</text>

          <line x1="244" y1="105" x2="270" y2="105" stroke="#64748B" strokeWidth="1.4" markerEnd="url(#arrow)" />

          {/* Conv Block 2 */}
          <rect x="274" y="64" width="102" height="82" rx="6" fill="#F1F5F9" stroke="#CBD5E1" strokeWidth="1.2" />
          <text x="325" y="91" textAnchor="middle" className="fill-slate-900 text-[11px] font-semibold">Conv Block 2</text>
          <text x="325" y="108" textAnchor="middle" className="fill-slate-600 text-[10px] font-mono">32× 3×3 ReLU</text>
          <text x="325" y="123" textAnchor="middle" className="fill-slate-500 text-[9px] font-mono">BN + Pool 12×12</text>

          <line x1="376" y1="105" x2="402" y2="105" stroke="#64748B" strokeWidth="1.4" markerEnd="url(#arrow)" />

          {/* Conv Block 3 Shared */}
          <rect x="406" y="60" width="114" height="90" rx="6" fill="#EFF6FF" stroke="#2563EB" strokeWidth="1.4" />
          <text x="463" y="88" textAnchor="middle" className="fill-blue-900 text-[11px] font-semibold">Shared Trunk</text>
          <text x="463" y="106" textAnchor="middle" className="fill-blue-700 text-[10px] font-mono">48× 3×3 ReLU</text>
          <text x="463" y="122" textAnchor="middle" className="fill-blue-600 text-[9px] font-mono">BN + Pool 6×6</text>
          <text x="463" y="137" textAnchor="middle" className="fill-blue-500 text-[9px]">Spatial Probe</text>

          {/* Branching Arrows */}
          <path d="M 520 88 L 552 88 L 568 48 L 590 48" fill="none" stroke="#2563EB" strokeWidth="1.4" markerEnd="url(#arrow)" />
          <path d="M 520 122 L 552 122 L 568 162 L 590 162" fill="none" stroke="#D97706" strokeWidth="1.4" markerEnd="url(#arrow)" />

          {/* Head 1: Sign Class */}
          <rect x="594" y="16" width="144" height="68" rx="6" fill="#FFFFFF" stroke="#2563EB" strokeWidth="1.2" />
          <text x="666" y="38" textAnchor="middle" className="fill-slate-900 text-[11px] font-semibold">Head 1: Sign Class</text>
          <text x="666" y="54" textAnchor="middle" className="fill-slate-600 text-[10px] font-mono">Conv32 → Dense64</text>
          <text x="666" y="69" textAnchor="middle" className="fill-blue-600 text-[10px] font-mono">Softmax (8 classes)</text>

          <line x1="738" y1="50" x2="764" y2="50" stroke="#2563EB" strokeWidth="1.4" markerEnd="url(#arrow)" />

          <rect x="768" y="24" width="100" height="52" rx="6" fill="#F8FAFC" stroke="#CBD5E1" strokeWidth="1.2" />
          <text x="818" y="47" textAnchor="middle" className="fill-slate-900 text-[10px] font-semibold">Sign Identity</text>
          <text x="818" y="63" textAnchor="middle" className="fill-slate-500 text-[9px] font-mono">CrossEntropy</text>

          {/* Head 2: Binary Occlusion */}
          <rect x="594" y="126" width="144" height="68" rx="6" fill="#FFFFFF" stroke="#D97706" strokeWidth="1.2" />
          <text x="666" y="148" textAnchor="middle" className="fill-slate-900 text-[11px] font-semibold">Head 2: Occlusion</text>
          <text x="666" y="164" textAnchor="middle" className="fill-slate-600 text-[10px] font-mono">Conv16 → Dense32</text>
          <text x="666" y="179" textAnchor="middle" className="fill-amber-700 text-[10px] font-mono">Sigmoid P(occ)</text>

          <line x1="738" y1="160" x2="764" y2="160" stroke="#D97706" strokeWidth="1.4" markerEnd="url(#arrow)" />

          <rect x="768" y="134" width="100" height="52" rx="6" fill="#FFFBEB" stroke="#F59E0B" strokeWidth="1.2" />
          <text x="818" y="157" textAnchor="middle" className="fill-amber-950 text-[10px] font-semibold">Safety Flag</text>
          <text x="818" y="173" textAnchor="middle" className="fill-amber-700 text-[9px] font-mono">Binary CE (λ)</text>
        </svg>
      </div>
    </div>
  );
}

export function TrainingCurvesChart({ history }: { history: EpochMetrics[] }) {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);

  if (history.length === 0) {
    return (
      <div className="bg-white border border-slate-200 rounded-lg p-8 text-center">
        <p className="text-sm font-medium text-slate-700">No training epochs recorded yet</p>
        <p className="text-xs text-slate-500 mt-1">
          Configure hyperparameters on the left and start training to stream live multi-task loss, precision, and recall curves.
        </p>
      </div>
    );
  }

  const W = 680;
  const H = 240;
  const pad = { top: 20, right: 20, bottom: 32, left: 46 };
  const plotW = W - pad.left - pad.right;
  const plotH = H - pad.top - pad.bottom;

  const xPos = (idx: number) =>
    history.length === 1 ? pad.left + plotW / 2 : pad.left + (idx / (history.length - 1)) * plotW;

  const yAcc = (val: number) => pad.top + (1 - Math.max(0, Math.min(1, val))) * plotH;

  const buildPath = (getter: (m: EpochMetrics) => number) =>
    history
      .map((m, i) => `${i === 0 ? 'M' : 'L'} ${xPos(i).toFixed(1)} ${yAcc(getter(m)).toFixed(1)}`)
      .join(' ');

  const active = hoverIdx !== null && history[hoverIdx] ? history[hoverIdx] : history[history.length - 1];

  return (
    <div className="bg-white border border-slate-200 rounded-lg p-5">
      <div className="flex flex-wrap items-center justify-between gap-3 mb-3">
        <div>
          <h3 className="text-sm font-semibold text-slate-900">
            Validation Metrics Trajectory
          </h3>
          <p className="text-xs text-slate-500">
            Sign classification accuracy alongside binary occlusion precision and recall per epoch
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-4 text-xs font-mono tabular-nums text-slate-700">
          <span className="flex items-center gap-1.5">
            <span className="w-3 h-0.5 bg-blue-600 inline-block" /> Sign Acc {(active.valClassAcc * 100).toFixed(1)}%
          </span>
          <span className="flex items-center gap-1.5">
            <span className="w-3 h-0.5 bg-emerald-600 inline-block" /> Recall {(active.valRecall * 100).toFixed(1)}%
          </span>
          <span className="flex items-center gap-1.5">
            <span className="w-3 h-0.5 bg-amber-600 inline-block" /> Precision {(active.valPrecision * 100).toFixed(1)}%
          </span>
        </div>
      </div>

      <svg
        viewBox={`0 0 ${W} ${H}`}
        className="w-full h-auto cursor-crosshair"
        onMouseLeave={() => setHoverIdx(null)}
      >
        {/* Horizontal Grid */}
        {[0, 0.25, 0.5, 0.75, 1.0].map((tick) => {
          const y = yAcc(tick);
          return (
            <g key={tick}>
              <line x1={pad.left} y1={y} x2={W - pad.right} y2={y} stroke="#E2E8F0" strokeWidth="1" />
              <text x={pad.left - 8} y={y + 3} textAnchor="end" className="fill-slate-400 text-[10px] font-mono tabular-nums">
                {(tick * 100).toFixed(0)}%
              </text>
            </g>
          );
        })}

        {/* Curves */}
        <path d={buildPath((m) => m.valClassAcc)} fill="none" stroke="#2563EB" strokeWidth="2" />
        <path d={buildPath((m) => m.valRecall)} fill="none" stroke="#16A34A" strokeWidth="2" />
        <path d={buildPath((m) => m.valPrecision)} fill="none" stroke="#D97706" strokeWidth="2" strokeDasharray="5 3" />

        {/* Data points & hover hit targets */}
        {history.map((m, i) => {
          const x = xPos(i);
          const isHovered = hoverIdx === i;
          return (
            <g key={m.epoch} onMouseEnter={() => setHoverIdx(i)}>
              {isHovered && (
                <line x1={x} y1={pad.top} x2={x} y2={H - pad.bottom} stroke="#94A3B8" strokeWidth="1" strokeDasharray="3 3" />
              )}
              <circle cx={x} cy={yAcc(m.valClassAcc)} r={isHovered ? 4 : 2.5} fill="#2563EB" />
              <circle cx={x} cy={yAcc(m.valRecall)} r={isHovered ? 4 : 2.5} fill="#16A34A" />
              <circle cx={x} cy={yAcc(m.valPrecision)} r={isHovered ? 4 : 2.5} fill="#D97706" />
              <rect
                x={x - Math.max(8, plotW / Math.max(2, history.length * 2))}
                y={pad.top}
                width={Math.max(16, plotW / Math.max(1, history.length))}
                height={plotH}
                fill="transparent"
              />
              {(history.length <= 12 || i === 0 || i === history.length - 1 || i % 2 === 1) && (
                <text x={x} y={H - 10} textAnchor="middle" className="fill-slate-400 text-[10px] font-mono tabular-nums">
                  E{m.epoch}
                </text>
              )}
            </g>
          );
        })}
      </svg>
    </div>
  );
}

export function PrecisionRecallChart({
  curve,
  activeThreshold,
  prAuc,
  onSelectThreshold,
}: {
  curve: ThresholdMetrics[];
  activeThreshold: number;
  prAuc: number;
  onSelectThreshold: (t: number) => void;
}) {
  const W = 440;
  const H = 260;
  const pad = { top: 20, right: 20, bottom: 38, left: 48 };
  const plotW = W - pad.left - pad.right;
  const plotH = H - pad.top - pad.bottom;

  const sorted = [...curve].sort((a, b) => a.recall - b.recall);
  const xMap = (r: number) => pad.left + Math.max(0, Math.min(1, r)) * plotW;
  const yMap = (p: number) => pad.top + (1 - Math.max(0, Math.min(1, p))) * plotH;

  const pathD = sorted
    .map((pt, i) => `${i === 0 ? 'M' : 'L'} ${xMap(pt.recall).toFixed(1)} ${yMap(pt.precision).toFixed(1)}`)
    .join(' ');

  const areaD =
    sorted.length > 1
      ? `${pathD} L ${xMap(sorted[sorted.length - 1].recall).toFixed(1)} ${yMap(0).toFixed(1)} L ${xMap(sorted[0].recall).toFixed(1)} ${yMap(0).toFixed(1)} Z`
      : '';

  const closest = curve.reduce((prev, curr) =>
    Math.abs(curr.threshold - activeThreshold) < Math.abs(prev.threshold - activeThreshold) ? curr : prev
  );

  return (
    <div className="bg-white border border-slate-200 rounded-lg p-5">
      <div className="flex items-baseline justify-between gap-2 mb-3">
        <div>
          <h3 className="text-sm font-semibold text-slate-900">Precision–Recall Operating Curve</h3>
          <p className="text-xs text-slate-500">Click any threshold point to tune AV safety operating point</p>
        </div>
        <span className="text-xs font-mono tabular-nums text-slate-700">
          PR-AUC {prAuc.toFixed(3)}
        </span>
      </div>

      <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-auto">
        {[0, 0.25, 0.5, 0.75, 1].map((t) => (
          <g key={t}>
            <line x1={pad.left} y1={yMap(t)} x2={W - pad.right} y2={yMap(t)} stroke="#E2E8F0" strokeWidth="1" />
            <line x1={xMap(t)} y1={pad.top} x2={xMap(t)} y2={H - pad.bottom} stroke="#F1F5F9" strokeWidth="1" />
            <text x={pad.left - 8} y={yMap(t) + 3} textAnchor="end" className="fill-slate-400 text-[10px] font-mono tabular-nums">
              {t.toFixed(2)}
            </text>
            <text x={xMap(t)} y={H - pad.bottom + 14} textAnchor="middle" className="fill-slate-400 text-[10px] font-mono tabular-nums">
              {t.toFixed(2)}
            </text>
          </g>
        ))}

        <text x={pad.left + plotW / 2} y={H - 5} textAnchor="middle" className="fill-slate-500 text-[10px]">
          Occlusion Recall (TPR)
        </text>
        <text
          x={14}
          y={pad.top + plotH / 2}
          textAnchor="middle"
          transform={`rotate(-90 14 ${pad.top + plotH / 2})`}
          className="fill-slate-500 text-[10px]"
        >
          Occlusion Precision
        </text>

        {areaD && <path d={areaD} fill="#2563EB" fillOpacity="0.08" />}
        <path d={pathD} fill="none" stroke="#2563EB" strokeWidth="2" />

        {curve.map((pt) => {
          const isSelected = Math.abs(pt.threshold - closest.threshold) < 0.001;
          return (
            <circle
              key={pt.threshold}
              cx={xMap(pt.recall)}
              cy={yMap(pt.precision)}
              r={isSelected ? 6 : 3.5}
              fill={isSelected ? '#D97706' : '#2563EB'}
              stroke="#FFFFFF"
              strokeWidth={1.5}
              className="cursor-pointer"
              onClick={() => onSelectThreshold(pt.threshold)}
            >
              <title>{`τ=${pt.threshold.toFixed(2)} | P=${(pt.precision * 100).toFixed(1)}% R=${(pt.recall * 100).toFixed(1)}%`}</title>
            </circle>
          );
        })}
      </svg>
    </div>
  );
}
