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

export interface InjectionBalance {
  hShare: number;
  x0Share: number;
  gammaMean?: number;
  gammaMax?: number;
  gammaMin?: number;
  gammaAttnMean?: number;
  gammaMlpMean?: number;
}

export interface Act1FiltersData {
  cnnStemRgb?: number[][][][];
  cnnLoopDw5x5?: number[][][];
  cnnInjectionBalance?: InjectionBalance;
  vitPatchRgb?: number[][][][];
  vitInjectionBalance?: InjectionBalance;
}

export interface LoopingTransitions {
  wrongToRight: number;
  rightToWrong: number;
  stayedRight: number;
  stayedWrong: number;
}

export interface LoopingMoreSweep {
  steps: number[];
  accuracy: number[];
  meanConfidence?: number[];
  meanEntropy: number[];
  flipRate: number[];
  stateNorm?: number[];
  absDelta?: number[];
  relResidual?: number[];
  effectiveX0Share?: number[];
  numVal: number;
  caliperSteps?: number[];
  transitionsGrid?: Record<string, LoopingTransitions>;
  transitions_1_to_8?: LoopingTransitions;
  transitions_8_to_16?: LoopingTransitions;
  transitions_8_to_24?: LoopingTransitions;
  ckaMatrix?: number[][];
  bestValAcc?: number;
  params?: number;
}

export interface MicroscopeSampleMeta {
  id: string;
  valIndex: number;
  imageUrl: string;
  trueLabel: number;
  trueClass: string;
  isFlipCandidate: boolean;
}

export interface MicroscopeStepMeta {
  step: number;
  predIdx: number;
  predClass: string;
  entropy: number;
  top3: { classIdx: number; className: string; prob: number }[];
}

export interface MicroscopeSampleEntry {
  energyMaps: number[][][];
  deltaMaps: number[][][];
  spatialLogitTrue?: number[][][];
  erfMaps?: Record<string, number[][]>;
  channelIds: number[];
  channelsByStep: Record<string, number[][][]>;
  stepsMeta: MicroscopeStepMeta[];
  attnReceived?: number[][][];
  attnGrid8x8?: Record<string, number[][]>;
  rolloutGrid8x8?: Record<string, number[][]>;
  peakPatch?: [number, number];
  headMapsByStep?: Record<string, number[][][]>;
}

export interface HeadTrajectoryStat {
  headIdx: number;
  meanDist: number[];
  meanEntropy: number[];
}

export interface ModelInternalsRecord {
  substepNorms: Record<string, number>[];
  samples: MicroscopeSampleEntry[];
  headStats?: HeadTrajectoryStat[];
}

export interface Act1InternalsData {
  schemaVersion?: number;
  status: string;
  hardware: string;
  epochs: number;
  trainSteps: number;
  bestValAccs: Record<string, number>;
  channelSteps: number[];
  attnSteps: number[];
  headSteps: number[];
  erfSteps?: number[];
  filters: Act1FiltersData;
  loopingMore: Record<string, LoopingMoreSweep>;
  microscopeMeta: MicroscopeSampleMeta[];
  models: Record<string, ModelInternalsRecord>;
  onnxParity?: { maxDiffCnn: number; maxDiffVit: number };
  onnxSizesKB?: Record<string, number>;
}

export interface Act1CompareData {
  status: string;
  hardware: string;
  epochs: number;
  trainSteps: number;
  deepLayers: {
    layerAccuracies: number[];
    ckaMatrix: number[][];
    filtersByLayer: Record<string, number[][][]>;
    numVal: number;
    bestValAcc: number;
    params: number;
  };
  stabilizedSweep: LoopingMoreSweep;
}

export interface MetaData {
  act1Status?: string;
  act1Hardware?: string;
  act1Epochs?: number;
  act1AblationsStatus?: string;
  act1InternalsStatus?: string;
  act1InternalsHardware?: string;
  act1InternalsVersion?: number;
  act1CompareStatus?: string;
  act1CompareHardware?: string;
  act1OnnxSizesKB?: Record<string, number>;
  act1OnnxParity?: { maxDiffCnn: number; maxDiffVit: number };
  act2Status?: string;
  act2Hardware?: string;
  act2OnnxSizesKB?: Record<string, number>;
  act2OnnxParity?: { maxDiffLooped: number; maxDiffNormal: number };
  updatedAt?: string;
}


