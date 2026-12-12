import * as tf from '@tensorflow/tfjs';
import { INPUT_SIZE } from './datasetBuilder';
import {
  DatasetSample,
  EpochMetrics,
  EvaluationSummary,
  OccluderType,
  SamplePrediction,
  SIGN_CLASSES,
  ThresholdMetrics,
  TrainingConfig,
} from './types';

export interface DualHeadModelHandle {
  model: tf.LayersModel;
  backboneModel: tf.LayersModel;
  paramCount: number;
  backend: string;
}

export function imageDataToTensor3D(imageData: ImageData): tf.Tensor3D {
  return tf.tidy(() => {
    const raw = tf.browser.fromPixels(imageData, 3);
    const resized =
      imageData.width === INPUT_SIZE && imageData.height === INPUT_SIZE
        ? raw
        : tf.image.resizeBilinear(raw, [INPUT_SIZE, INPUT_SIZE]);
    return resized.toFloat().div(255.0) as tf.Tensor3D;
  });
}

export function buildDualHeadCNN(
  numClasses: number,
  learningRate: number,
  occlusionLossWeight: number
): DualHeadModelHandle {
  const input = tf.input({ shape: [INPUT_SIZE, INPUT_SIZE, 3], name: 'road_sign_input' });

  // Shared Convolutional Feature Extractor
  let x = tf.layers
    .conv2d({ filters: 16, kernelSize: 3, padding: 'same', activation: 'relu', name: 'conv1' })
    .apply(input) as tf.SymbolicTensor;
  x = tf.layers.batchNormalization({ name: 'bn1' }).apply(x) as tf.SymbolicTensor;
  x = tf.layers.maxPooling2d({ poolSize: 2, name: 'pool1' }).apply(x) as tf.SymbolicTensor;

  x = tf.layers
    .conv2d({ filters: 32, kernelSize: 3, padding: 'same', activation: 'relu', name: 'conv2' })
    .apply(x) as tf.SymbolicTensor;
  x = tf.layers.batchNormalization({ name: 'bn2' }).apply(x) as tf.SymbolicTensor;
  x = tf.layers.maxPooling2d({ poolSize: 2, name: 'pool2' }).apply(x) as tf.SymbolicTensor;

  const sharedSpatial = tf.layers
    .conv2d({ filters: 48, kernelSize: 3, padding: 'same', activation: 'relu', name: 'conv3_shared' })
    .apply(x) as tf.SymbolicTensor;
  const sharedBn = tf.layers.batchNormalization({ name: 'bn3' }).apply(sharedSpatial) as tf.SymbolicTensor;
  const sharedPool = tf.layers.maxPooling2d({ poolSize: 2, name: 'pool3' }).apply(sharedBn) as tf.SymbolicTensor;

  // Output Head 1: Traffic Sign Classification (Multi-Class Softmax)
  let clsBranch = tf.layers
    .conv2d({ filters: 32, kernelSize: 3, padding: 'same', activation: 'relu', name: 'cls_conv' })
    .apply(sharedPool) as tf.SymbolicTensor;
  clsBranch = tf.layers.flatten({ name: 'cls_flat' }).apply(clsBranch) as tf.SymbolicTensor;
  clsBranch = tf.layers.dense({ units: 64, activation: 'relu', name: 'cls_dense' }).apply(clsBranch) as tf.SymbolicTensor;
  clsBranch = tf.layers.dropout({ rate: 0.25, name: 'cls_drop' }).apply(clsBranch) as tf.SymbolicTensor;
  const signHead = tf.layers
    .dense({ units: numClasses, activation: 'softmax', name: 'sign_class' })
    .apply(clsBranch) as tf.SymbolicTensor;

  // Output Head 2: Binary Occlusion Detection (Sigmoid Probability)
  let occBranch = tf.layers
    .conv2d({ filters: 16, kernelSize: 3, padding: 'same', activation: 'relu', name: 'occ_conv' })
    .apply(sharedPool) as tf.SymbolicTensor;
  occBranch = tf.layers.flatten({ name: 'occ_flat' }).apply(occBranch) as tf.SymbolicTensor;
  occBranch = tf.layers.dense({ units: 32, activation: 'relu', name: 'occ_dense' }).apply(occBranch) as tf.SymbolicTensor;
  occBranch = tf.layers.dropout({ rate: 0.2, name: 'occ_drop' }).apply(occBranch) as tf.SymbolicTensor;
  const occlusionHead = tf.layers
    .dense({ units: 1, activation: 'sigmoid', name: 'occlusion_prob' })
    .apply(occBranch) as tf.SymbolicTensor;

  const model = tf.model({
    inputs: input,
    outputs: [signHead, occlusionHead],
    name: 'SignShieldDualHeadCNN',
  });

  const classLossFn = (yTrue: tf.Tensor, yPred: tf.Tensor): tf.Tensor =>
    tf.metrics.categoricalCrossentropy(yTrue, yPred);
  const weightedBinaryCrossentropy = (yTrue: tf.Tensor, yPred: tf.Tensor): tf.Tensor =>
    tf.metrics.binaryCrossentropy(yTrue, yPred).mul(occlusionLossWeight);

  model.compile({
    optimizer: tf.train.adam(learningRate),
    loss: [classLossFn, weightedBinaryCrossentropy],
    metrics: ['accuracy'],
  });

  const backboneModel = tf.model({
    inputs: input,
    outputs: sharedSpatial,
    name: 'SharedBackboneProbe',
  });

  return {
    model,
    backboneModel,
    paramCount: model.countParams(),
    backend: tf.getBackend() || 'cpu',
  };
}

export function computeMetricsAtThreshold(
  predictions: SamplePrediction[],
  threshold: number
): ThresholdMetrics {
  let tp = 0;
  let fp = 0;
  let tn = 0;
  let fn = 0;

  for (const p of predictions) {
    const predOcc = p.predictedOccProb >= threshold;
    if (p.trueOccluded && predOcc) tp++;
    else if (!p.trueOccluded && predOcc) fp++;
    else if (!p.trueOccluded && !predOcc) tn++;
    else fn++;
  }

  const precision = tp + fp > 0 ? tp / (tp + fp) : 1.0;
  const recall = tp + fn > 0 ? tp / (tp + fn) : 0.0;
  const f1 = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0.0;
  const specificity = tn + fp > 0 ? tn / (tn + fp) : 1.0;
  const occAccuracy = predictions.length > 0 ? (tp + tn) / predictions.length : 0.0;
  const falseNegativeRate = tp + fn > 0 ? fn / (tp + fn) : 0.0;

  return {
    threshold,
    tp,
    fp,
    tn,
    fn,
    precision,
    recall,
    f1,
    specificity,
    occAccuracy,
    falseNegativeRate,
  };
}

function samplesToTensors(samples: DatasetSample[], numClasses: number) {
  return tf.tidy(() => {
    const xsList = samples.map((s) => imageDataToTensor3D(s.imageData));
    const xs = tf.stack(xsList) as tf.Tensor4D;
    const classIndices = tf.tensor1d(
      samples.map((s) => s.classId),
      'int32'
    );
    const yClass = tf.oneHot(classIndices, numClasses).toFloat();
    const yOcc = tf.tensor2d(
      samples.map((s) => [s.isOccluded ? 1 : 0]),
      [samples.length, 1],
      'float32'
    );
    return { xs, yClass, yOcc };
  });
}

export async function trainDualHeadCNN(
  samples: DatasetSample[],
  config: TrainingConfig,
  onEpochEnd: (metrics: EpochMetrics, handle: DualHeadModelHandle) => void,
  shouldAbort: () => boolean
): Promise<{ handle: DualHeadModelHandle; history: EpochMetrics[]; evaluation: EvaluationSummary }> {
  await tf.ready();
  const numClasses = SIGN_CLASSES.length;
  const trainSamples = samples.filter((s) => s.split === 'train');
  const valSamples = samples.filter((s) => s.split === 'val');

  const handle = buildDualHeadCNN(numClasses, config.learningRate, config.occlusionLossWeight);
  const { xs: xTrain, yClass: yTrainClass, yOcc: yTrainOcc } = samplesToTensors(trainSamples, numClasses);
  const { xs: xVal, yClass: yValClass, yOcc: yValOcc } = samplesToTensors(valSamples, numClasses);

  const history: EpochMetrics[] = [];

  try {
    for (let ep = 1; ep <= config.epochs; ep++) {
      if (shouldAbort()) break;
      const t0 = performance.now();

      const res = await handle.model.fit(
        xTrain,
        [yTrainClass, yTrainOcc],
        {
          epochs: 1,
          batchSize: config.batchSize,
          shuffle: true,
          validationData: [xVal, [yValClass, yValOcc]],
          yieldEvery: 'batch',
        }
      );

      // Evaluate precision & recall on validation split at 0.50 threshold
      const valPreds = await runBatchEvaluation(handle.model, valSamples);
      const tm = computeMetricsAtThreshold(valPreds, 0.5);

      const h = res.history;
      const readNum = (key: string): number => {
        const arr = h[key];
        if (!arr || arr.length === 0) return 0;
        const v = arr[arr.length - 1];
        return typeof v === 'number' ? v : 0;
      };

      const classCorrectVal = valPreds.filter((p) => p.predictedClassId === p.classId).length;
      const valClassAcc = valPreds.length > 0 ? classCorrectVal / valPreds.length : 0;

      const epochMetric: EpochMetrics = {
        epoch: ep,
        totalLoss: readNum('loss'),
        classLoss: readNum('sign_class_loss'),
        occLoss: readNum('occlusion_prob_loss'),
        classAcc: readNum('sign_class_acc') || readNum('sign_class_accuracy'),
        occAcc: readNum('occlusion_prob_acc') || readNum('occlusion_prob_accuracy'),
        valClassAcc,
        valOccAcc: tm.occAccuracy,
        valPrecision: tm.precision,
        valRecall: tm.recall,
        valF1: tm.f1,
        durationMs: Math.round(performance.now() - t0),
      };

      history.push(epochMetric);
      onEpochEnd(epochMetric, handle);
      await tf.nextFrame();
    }
  } finally {
    xTrain.dispose();
    yTrainClass.dispose();
    yTrainOcc.dispose();
    xVal.dispose();
    yValClass.dispose();
    yValOcc.dispose();
  }

  const evaluation = await evaluateValidationSet(handle.model, valSamples);
  return { handle, history, evaluation };
}

export async function runBatchEvaluation(
  model: tf.LayersModel,
  samples: DatasetSample[]
): Promise<SamplePrediction[]> {
  if (samples.length === 0) return [];
  const { clsProbsArr, occProbsArr } = tf.tidy(() => {
    const xs = tf.stack(samples.map((s) => imageDataToTensor3D(s.imageData))) as tf.Tensor4D;
    const outputs = model.predict(xs) as [tf.Tensor2D, tf.Tensor2D];
    return {
      clsProbsArr: outputs[0].arraySync() as number[][],
      occProbsArr: outputs[1].arraySync() as number[][],
    };
  });

  return samples.map((s, idx) => {
    const probs = clsProbsArr[idx];
    let bestId = 0;
    let bestProb = probs[0] ?? 0;
    for (let c = 1; c < probs.length; c++) {
      if (probs[c] > bestProb) {
        bestProb = probs[c];
        bestId = c;
      }
    }
    return {
      id: s.id,
      classId: s.classId,
      className: s.className,
      predictedClassId: bestId,
      predictedClassName: SIGN_CLASSES[bestId].name,
      classConfidence: bestProb,
      classProbs: probs,
      trueOccluded: s.isOccluded,
      predictedOccProb: occProbsArr[idx][0],
      occluderType: s.occluderType,
      coveragePct: s.coveragePct,
      dataUrl: s.dataUrl,
    };
  });
}

export async function evaluateValidationSet(
  model: tf.LayersModel,
  valSamples: DatasetSample[]
): Promise<EvaluationSummary> {
  const predictions = await runBatchEvaluation(model, valSamples);
  const classCorrect = predictions.filter((p) => p.predictedClassId === p.classId).length;
  const classAccuracy = predictions.length > 0 ? classCorrect / predictions.length : 0;

  const prCurve: ThresholdMetrics[] = [];
  for (let t = 5; t <= 95; t += 5) {
    prCurve.push(computeMetricsAtThreshold(predictions, t / 100));
  }

  // Trapezoidal PR-AUC (sorted by recall ascending)
  const prSorted = [...prCurve].sort((a, b) => a.recall - b.recall);
  let prAuc = 0;
  for (let i = 1; i < prSorted.length; i++) {
    const dr = prSorted[i].recall - prSorted[i - 1].recall;
    const avgP = (prSorted[i].precision + prSorted[i - 1].precision) / 2;
    prAuc += dr * avgP;
  }

  // Trapezoidal ROC-AUC
  const rocSorted = [...prCurve]
    .map((m) => ({ fpr: 1 - m.specificity, tpr: m.recall }))
    .sort((a, b) => a.fpr - b.fpr);
  let rocAuc = 0;
  for (let i = 1; i < rocSorted.length; i++) {
    const dfpr = rocSorted[i].fpr - rocSorted[i - 1].fpr;
    const avgTpr = (rocSorted[i].tpr + rocSorted[i - 1].tpr) / 2;
    rocAuc += dfpr * avgTpr;
  }

  const occluderTypes: OccluderType[] = ['none', 'leaves', 'mud', 'graffiti', 'snow'];
  const perOccluderStats = occluderTypes
    .map((ot) => {
      const subset = predictions.filter((p) => p.occluderType === ot);
      if (subset.length === 0) return null;
      const clsAcc = subset.filter((p) => p.predictedClassId === p.classId).length / subset.length;
      const occTrue = subset.filter((p) => p.trueOccluded);
      const occRecall =
        occTrue.length > 0
          ? occTrue.filter((p) => p.predictedOccProb >= 0.5).length / occTrue.length
          : 1 - subset.filter((p) => p.predictedOccProb >= 0.5).length / subset.length;
      const meanOccProb = subset.reduce((acc, p) => acc + p.predictedOccProb, 0) / subset.length;
      return { occluderType: ot, count: subset.length, classAcc: clsAcc, occRecall, meanOccProb };
    })
    .filter((x): x is NonNullable<typeof x> => x !== null);

  const perClassStats = SIGN_CLASSES.map((sc) => {
    const sub = predictions.filter((p) => p.classId === sc.id);
    const clearSub = sub.filter((p) => !p.trueOccluded);
    const occSub = sub.filter((p) => p.trueOccluded);
    return {
      classId: sc.id,
      className: sc.name,
      total: sub.length,
      correctClear: clearSub.filter((p) => p.predictedClassId === p.classId).length,
      totalClear: clearSub.length,
      correctOccluded: occSub.filter((p) => p.predictedClassId === p.classId).length,
      totalOccluded: occSub.length,
    };
  });

  return {
    classAccuracy,
    prAuc: Math.max(0, Math.min(1, prAuc)),
    rocAuc: Math.max(0, Math.min(1, rocAuc)),
    predictions,
    prCurve,
    perOccluderStats,
    perClassStats,
  };
}

export interface SingleInferenceResult {
  predictedClassId: number;
  predictedClassName: string;
  classConfidence: number;
  classProbs: number[];
  occlusionProbability: number;
  activationGrid: number[][]; // 12x12 normalized spatial activation energy
}

export function predictSingleImage(
  handle: DualHeadModelHandle,
  imageData: ImageData
): SingleInferenceResult {
  return tf.tidy(() => {
    const x = imageDataToTensor3D(imageData).expandDims(0) as tf.Tensor4D;
    const [clsTensor, occTensor] = handle.model.predict(x) as [tf.Tensor2D, tf.Tensor2D];
    const clsProbs = (clsTensor.arraySync() as number[][])[0];
    const occProb = (occTensor.arraySync() as number[][])[0][0];

    // Extract spatial activation energy from conv3_shared (12x12x48)
    const featMap = handle.backboneModel.predict(x) as tf.Tensor4D; // [1, 12, 12, 48]
    const energy = featMap.mean(-1).squeeze([0]) as tf.Tensor2D; // [12, 12]
    const maxVal = energy.max().arraySync() as number;
    const minVal = energy.min().arraySync() as number;
    const denom = Math.max(1e-6, maxVal - minVal);
    const normEnergy = energy.sub(minVal).div(denom).arraySync() as number[][];

    let bestId = 0;
    let bestProb = clsProbs[0] ?? 0;
    for (let i = 1; i < clsProbs.length; i++) {
      if (clsProbs[i] > bestProb) {
        bestProb = clsProbs[i];
        bestId = i;
      }
    }

    return {
      predictedClassId: bestId,
      predictedClassName: SIGN_CLASSES[bestId].name,
      classConfidence: bestProb,
      classProbs: clsProbs,
      occlusionProbability: occProb,
      activationGrid: normEnergy,
    };
  });
}
