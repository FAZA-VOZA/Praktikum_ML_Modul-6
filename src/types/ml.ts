export type NavTab =
  | 'overview'
  | 'image'
  | 'text'
  | 'tabular'
  | 'bonus';

export interface EpochMetric {
  epoch: number;
  loss: number;
  acc: number;
  valLoss: number;
  valAcc: number;
}

export interface ClassReportRow {
  label: string;
  precision: number;
  recall: number;
  f1: number;
  support: number;
}

export interface EvaluationSummary {
  accuracy: number;
  macroPrecision: number;
  macroRecall: number;
  macroF1: number;
  weightedF1: number;
  totalSamples: number;
  correctSamples: number;
  labels: string[];
  confusionMatrix: number[][];
  rows: ClassReportRow[];
}

export interface TextRow {
  cleaned_review: string;
  sentiments: string;
  review_score?: number;
}

export interface TabularRow {
  age: number;
  workclass: string;
  education: string;
  'education-num': number;
  'marital-status': string;
  occupation: string;
  sex: string;
  'capital-gain': number;
  'hours-per-week': number;
  'income_>50K': number;
  [key: string]: string | number;
}

export interface BonusDatasetRow {
  features: number[];
  label: string;
}

export interface BonusDataset {
  id: 'iris' | 'wine' | 'custom';
  name: string;
  description: string;
  featureNames: string[];
  classNames: string[];
  rows: BonusDatasetRow[];
}

export interface BenchmarkResult {
  id: string;
  name: string;
  architecture: string;
  params: number;
  trainTimeMs: number;
  history: EpochMetric[];
  evaluation: EvaluationSummary;
  finalLoss: number;
}
