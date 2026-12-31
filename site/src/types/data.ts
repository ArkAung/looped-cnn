export interface EpochPoint {
  epoch: number;
  trainLoss: number;
  trainAcc: number;
  valLoss: number;
  valAcc: number;
}

export interface ModelDynamics {
  steps: number[];
  stepAccuracies: number[];
  relResiduals: number[];
  cosToFinal: number[];
  actMeans: number[];
  actStds: number[];
  ckaMatrix: number[][];
}

export interface Act1ModelRecord {
  id: string;
  label: string;
  family: string;
  kind: string;
  group: string;
  description: string;
  defaultSteps: number;
  params: number;
  flops: number;
  bestValAcc: number;
  finalValAcc: number;
  trainSeconds: number;
  history: EpochPoint[];
  dynamics: ModelDynamics;
}

export interface Act1BenchmarksData {
  status: string;
  hardware: string;
  dataset: string;
  imageSize: number;
  epochs: number;
  defaultSteps: number;
  dim: number;
  models: Act1ModelRecord[];
}

export interface Act1AblationsData {
  status: string;
  hardware: string;
  epochs: number;
  defaultSteps: number;
  dim: number;
  ablations: Act1ModelRecord[];
}

export interface SampleStepPrediction {
  step: number;
  predIdx: number;
  predClass: string;
  predProb: number;
  top5: { classIdx: number; className: string; prob: number }[];
  energyMap: number[][];
}

export interface Act1SamplesData {
  classes: string[];
  samples: {
    id: string;
    imageUrl: string;
    trueLabel: number;
    trueClass: string;
  }[];
  models: Record<
    string,
    {
      steps: number;
      samples: SampleStepPrediction[][];
    }
  >;
}

export interface MazeEvalResult {
  steps: number;
  exactAcc: number;
  pathF1: number;
  count: number;
}

export interface MazeOodEntry {
  gridSize: number;
  meanPathLen: number;
  results: MazeEvalResult[];
  relResiduals: number[];
}

export interface Act2ModelRecord {
  id: string;
  label: string;
  isLooped: boolean;
  params: number;
  flops13x13: number;
  trainSeconds: number;
  history: { epoch: number; trainLoss: number; valExact13: number; valF1_13: number }[];
  ood: Record<string, MazeOodEntry>;
}

export interface Act2MazesData {
  status: string;
  hardware: string;
  trainSizes: number[];
  testSizes: number[];
  trainSteps: number;
  evalLoopBudgets: number[];
  models: Act2ModelRecord[];
}

export interface Act2Sample {
  id: string;
  size: number;
  pathLen: number;
  openGrid: number[][];
  target: number[][];
  start: [number, number];
  goal: [number, number];
  models: Record<
    string,
    {
      steps: number;
      snapshots: { step: number; probs: number[][] }[];
      relResiduals: number[];
    }
  >;
}

export interface Act2SamplesData {
  samples: Act2Sample[];
}

export interface MetaData {
  act1Status?: string;
  act1Hardware?: string;
  act1Epochs?: number;
  act1AblationsStatus?: string;
  act2Status?: string;
  act2Hardware?: string;
  act2OnnxSizesKB?: Record<string, number>;
  act2OnnxParity?: { maxDiffLooped: number; maxDiffNormal: number };
  updatedAt?: string;
}
