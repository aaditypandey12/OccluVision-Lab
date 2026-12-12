import { useCallback, useEffect, useRef, useState } from 'react';
import * as tf from '@tensorflow/tfjs';
import { DatasetOcclusionView } from './components/DatasetOcclusionView';
import { ModelTrainingView } from './components/ModelTrainingView';
import { PyTorchSourceView } from './components/PyTorchSourceView';
import { SafetyEvaluationView } from './components/SafetyEvaluationView';
import { DualHeadModelHandle, trainDualHeadCNN } from './ml/cnnModel';
import { generateSyntheticGtsrbDataset } from './ml/datasetBuilder';
import { DatasetSample, EpochMetrics, EvaluationSummary, TrainingConfig } from './ml/types';

type WorkbenchTab = 'dataset' | 'training' | 'evaluation' | 'pytorch';

const DEFAULT_CONFIG: TrainingConfig = {
  epochs: 8,
  batchSize: 32,
  learningRate: 0.001,
  occlusionRatio: 0.55,
  occlusionLossWeight: 1.25,
  datasetSize: 320,
  minOcclusionThresholdPct: 12,
  enabledOccluders: ['leaves', 'mud', 'graffiti', 'snow'],
};

export default function App() {
  const [activeTab, setActiveTab] = useState<WorkbenchTab>('dataset');
  const [config, setConfig] = useState<TrainingConfig>(DEFAULT_CONFIG);

  const [dataset, setDataset] = useState<DatasetSample[]>([]);
  const [datasetSeed, setDatasetSeed] = useState<number>(202604);
  const [isGenerating, setIsGenerating] = useState<boolean>(true);
  const [genProgress, setGenProgress] = useState<number>(0);

  const [isTraining, setIsTraining] = useState<boolean>(false);
  const [history, setHistory] = useState<EpochMetrics[]>([]);
  const [modelHandle, setModelHandle] = useState<DualHeadModelHandle | null>(null);
  const [evaluation, setEvaluation] = useState<EvaluationSummary | null>(null);
  const [backendName, setBackendName] = useState<string>('initializing');
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const abortRef = useRef<boolean>(false);

  const buildDataset = useCallback(async (cfg: TrainingConfig, seed: number) => {
    setIsGenerating(true);
    setGenProgress(0);
    setErrorMsg(null);
    try {
      const samples = await generateSyntheticGtsrbDataset(cfg, seed, (pct) => setGenProgress(pct));
      setDataset(samples);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Failed to generate synthetic dataset.');
    } finally {
      setIsGenerating(false);
    }
  }, []);

  useEffect(() => {
    tf.ready().then(() => {
      setBackendName(tf.getBackend() || 'cpu');
    });
    buildDataset(DEFAULT_CONFIG, 202604);
  }, [buildDataset]);

  const handleRegenerateDataset = () => {
    const nextSeed = datasetSeed + 101;
    setDatasetSeed(nextSeed);
    buildDataset(config, nextSeed);
  };

  const handleStartTraining = async () => {
    if (isTraining || isGenerating || dataset.length === 0) return;

    setActiveTab('training');
    setIsTraining(true);
    setErrorMsg(null);
    setHistory([]);
    setEvaluation(null);
    abortRef.current = false;

    // Dispose previous TF.js models cleanly
    if (modelHandle) {
      try {
        modelHandle.model.dispose();
        modelHandle.backboneModel.dispose();
      } catch {
        // Ignore disposal errors if already freed
      }
      setModelHandle(null);
    }

    try {
      const result = await trainDualHeadCNN(
        dataset,
        config,
        (epochMetric, handle) => {
          setHistory((prev) => [...prev, epochMetric]);
          setModelHandle(handle);
          setBackendName(handle.backend);
        },
        () => abortRef.current
      );
      setModelHandle(result.handle);
      setEvaluation(result.evaluation);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Model training failed.');
    } finally {
      setIsTraining(false);
    }
  };

  const handleStopTraining = () => {
    abortRef.current = true;
  };

  const latestEpoch = history.length > 0 ? history[history.length - 1] : null;

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900 flex flex-col">
      {/* Strict 3-Zone Top Bar Contract */}
      <header className="bg-white border-b border-slate-200 sticky top-0 z-30">
        <div className="max-w-[1360px] mx-auto px-6 h-16 flex items-center justify-between gap-8">
          {/* Zone 1: Single-line Brand Wordmark */}
          <a
            href="#top"
            onClick={(e) => {
              e.preventDefault();
              setActiveTab('dataset');
            }}
            className="text-lg font-bold tracking-tight text-slate-900 whitespace-nowrap shrink-0"
          >
            OccluVision Lab
          </a>

          {/* Zone 2: 4 Single-line Navigation Links */}
          <nav className="hidden md:flex items-center gap-7 h-full" aria-label="Primary sections">
            {(
              [
                { id: 'dataset', label: 'Dataset & Occluders' },
                { id: 'training', label: 'Model Training' },
                { id: 'evaluation', label: 'Safety Evaluation' },
                { id: 'pytorch', label: 'PyTorch Source' },
              ] as const
            ).map((tab) => {
              const active = activeTab === tab.id;
              return (
                <button
                  key={tab.id}
                  type="button"
                  onClick={() => setActiveTab(tab.id)}
                  className={`h-full flex items-center text-sm font-medium border-b-2 transition-colors whitespace-nowrap shrink-0 ${
                    active
                      ? 'border-blue-600 text-slate-900'
                      : 'border-transparent text-slate-500 hover:text-slate-900'
                  }`}
                >
                  {tab.label}
                </button>
              );
            })}
          </nav>

          {/* Zone 3: Single Primary Action */}
          <div className="flex items-center shrink-0">
            <button
              type="button"
              disabled={isGenerating || isTraining}
              onClick={handleStartTraining}
              className="px-4 py-2 text-xs font-semibold text-white bg-blue-600 hover:bg-blue-700 disabled:bg-slate-400 rounded-md transition-colors whitespace-nowrap shrink-0"
            >
              {isTraining
                ? `Training Epoch ${latestEpoch ? latestEpoch.epoch : 1}/${config.epochs}`
                : evaluation
                ? 'Retrain Dual-Head CNN'
                : 'Train Dual-Head CNN'}
            </button>
          </div>
        </div>

        {/* Mobile Tab Strip */}
        <div className="md:hidden border-t border-slate-100 px-4 flex items-center gap-4 overflow-x-auto">
          {(
            [
              { id: 'dataset', label: 'Dataset' },
              { id: 'training', label: 'Training' },
              { id: 'evaluation', label: 'Safety Eval' },
              { id: 'pytorch', label: 'PyTorch' },
            ] as const
          ).map((tab) => (
            <button
              key={tab.id}
              type="button"
              onClick={() => setActiveTab(tab.id)}
              className={`py-2.5 text-xs font-medium border-b-2 whitespace-nowrap shrink-0 ${
                activeTab === tab.id ? 'border-blue-600 text-slate-900' : 'border-transparent text-slate-500'
              }`}
            >
              {tab.label}
            </button>
          ))}
        </div>
      </header>

      {/* Main Content Container */}
      <main className="flex-1 max-w-[1360px] w-full mx-auto px-6 py-6 space-y-6">
        {/* Editorial Context Header */}
        <div className="flex flex-wrap items-end justify-between gap-4 pb-5 border-b border-slate-200">
          <div className="max-w-2xl">
            <h1 className="text-2xl font-bold tracking-tight text-slate-900" style={{ textWrap: 'balance' }}>
              Multi-Task Road Sign Occlusion Perception
            </h1>
            <p className="text-sm text-slate-600 mt-1">
              Dual-head convolutional neural network predicting traffic sign identity alongside binary occlusion risk for autonomous driving safety.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2 text-xs text-slate-500 font-mono tabular-nums">
            <span>GTSRB 8-Class Subset</span>
            <span aria-hidden="true">·</span>
            <span>48×48 RGB</span>
            <span aria-hidden="true">·</span>
            <span>{dataset.length} Samples</span>
            <span aria-hidden="true">·</span>
            <span>
              {evaluation
                ? `Class Acc ${(evaluation.classAccuracy * 100).toFixed(1)}% · PR-AUC ${evaluation.prAuc.toFixed(3)}`
                : 'Model Untrained'}
            </span>
          </div>
        </div>

        {errorMsg && (
          <div className="p-3.5 bg-rose-50 border border-rose-200 rounded-md text-xs text-rose-800">
            {errorMsg}
          </div>
        )}

        {activeTab === 'dataset' && (
          <DatasetOcclusionView
            config={config}
            setConfig={setConfig}
            dataset={dataset}
            isGenerating={isGenerating}
            genProgress={genProgress}
            onRegenerateDataset={handleRegenerateDataset}
          />
        )}

        {activeTab === 'training' && (
          <ModelTrainingView
            config={config}
            setConfig={setConfig}
            isTraining={isTraining}
            history={history}
            paramCount={modelHandle?.paramCount ?? null}
            backendName={backendName}
            onStartTraining={handleStartTraining}
            onStopTraining={handleStopTraining}
          />
        )}

        {activeTab === 'evaluation' && (
          <SafetyEvaluationView
            modelHandle={modelHandle}
            evaluation={evaluation}
            isTraining={isTraining}
            onStartTraining={handleStartTraining}
          />
        )}

        {activeTab === 'pytorch' && <PyTorchSourceView />}
      </main>
    </div>
  );
}
