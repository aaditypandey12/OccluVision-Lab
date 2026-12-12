export type OccluderType = 'none' | 'leaves' | 'mud' | 'graffiti' | 'snow';

export interface SignClassSpec {
  id: number;
  gtsrbId: number;
  name: string;
  shortName: string;
  category: 'prohibitory' | 'priority' | 'mandatory' | 'danger';
  criticality: 'high' | 'critical';
}

export const SIGN_CLASSES: SignClassSpec[] = [
  { id: 0, gtsrbId: 1, name: 'Speed Limit 30', shortName: 'Limit 30', category: 'prohibitory', criticality: 'high' },
  { id: 1, gtsrbId: 2, name: 'Speed Limit 50', shortName: 'Limit 50', category: 'prohibitory', criticality: 'high' },
  { id: 2, gtsrbId: 5, name: 'Speed Limit 80', shortName: 'Limit 80', category: 'prohibitory', criticality: 'high' },
  { id: 3, gtsrbId: 13, name: 'Yield', shortName: 'Yield', category: 'priority', criticality: 'critical' },
  { id: 4, gtsrbId: 14, name: 'Stop', shortName: 'Stop', category: 'priority', criticality: 'critical' },
  { id: 5, gtsrbId: 17, name: 'No Entry', shortName: 'No Entry', category: 'prohibitory', criticality: 'critical' },
  { id: 6, gtsrbId: 33, name: 'Turn Right Ahead', shortName: 'Turn Right', category: 'mandatory', criticality: 'high' },
  { id: 7, gtsrbId: 27, name: 'Pedestrian Crossing', shortName: 'Pedestrians', category: 'danger', criticality: 'critical' },
];

export interface DatasetSample {
  id: string;
  classId: number;
  className: string;
  gtsrbId: number;
  isOccluded: boolean;
  occluderType: OccluderType;
  coveragePct: number;
  imageData: ImageData;
  dataUrl: string;
  split: 'train' | 'val';
}

export interface TrainingConfig {
  epochs: number;
  batchSize: number;
  learningRate: number;
  occlusionRatio: number; // 0.0 - 1.0 fraction of dataset with synthetic occluders
  occlusionLossWeight: number; // loss weight on binary occlusion head
  datasetSize: number; // total generated train+val samples
  minOcclusionThresholdPct: number; // minimum sign coverage % to label as occluded=1
  enabledOccluders: Exclude<OccluderType, 'none'>[];
}

export interface EpochMetrics {
  epoch: number;
  totalLoss: number;
  classLoss: number;
  occLoss: number;
  classAcc: number;
  occAcc: number;
  valClassAcc: number;
  valOccAcc: number;
  valPrecision: number;
  valRecall: number;
  valF1: number;
  durationMs: number;
}

export interface SamplePrediction {
  id: string;
  classId: number;
  className: string;
  predictedClassId: number;
  predictedClassName: string;
  classConfidence: number;
  classProbs: number[];
  trueOccluded: boolean;
  predictedOccProb: number;
  occluderType: OccluderType;
  coveragePct: number;
  dataUrl: string;
}

export interface ThresholdMetrics {
  threshold: number;
  tp: number;
  fp: number;
  tn: number;
  fn: number;
  precision: number;
  recall: number;
  f1: number;
  specificity: number;
  occAccuracy: number;
  falseNegativeRate: number;
}

export interface EvaluationSummary {
  classAccuracy: number;
  prAuc: number;
  rocAuc: number;
  predictions: SamplePrediction[];
  prCurve: ThresholdMetrics[];
  perOccluderStats: {
    occluderType: OccluderType;
    count: number;
    classAcc: number;
    occRecall: number;
    meanOccProb: number;
  }[];
  perClassStats: {
    classId: number;
    className: string;
    total: number;
    correctClear: number;
    totalClear: number;
    correctOccluded: number;
    totalOccluded: number;
  }[];
}
