import type { ClassReportRow, EvaluationSummary } from '../types/ml';

/**
 * Deterministic PRNG (Mulberry32) mirroring SEED = 42 reproducibility in Module 5.
 */
export function createSeededRng(seed = 42): () => number {
  let state = seed >>> 0;
  return () => {
    state += 0x6d2b79f5;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t ^= t + Math.imul(t ^ (t >>> 7), 61 | t);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function seededShuffle<T>(items: T[], seed = 42): T[] {
  const arr = [...items];
  const rng = createSeededRng(seed);
  for (let i = arr.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [arr[i], arr[j]] = [arr[j], arr[i]];
  }
  return arr;
}

/**
 * Stratified 70% / 15% / 15% train/val/test split matching Module 5 notebook logic.
 */
export function stratifiedSplit<T>(
  rows: T[],
  getLabel: (row: T) => string | number,
  trainRatio = 0.7,
  valRatio = 0.15,
  seed = 42
): { train: T[]; val: T[]; test: T[] } {
  const groups = new Map<string, T[]>();
  for (const row of rows) {
    const key = String(getLabel(row));
    const bucket = groups.get(key) ?? [];
    bucket.push(row);
    groups.set(key, bucket);
  }

  const train: T[] = [];
  const val: T[] = [];
  const test: T[] = [];

  Array.from(groups.keys())
    .sort()
    .forEach((key, idx) => {
      const shuffled = seededShuffle(groups.get(key) ?? [], seed + idx * 17);
      const n = shuffled.length;
      const nTrain = Math.max(1, Math.floor(n * trainRatio));
      const nVal = Math.max(n >= 3 ? 1 : 0, Math.floor(n * valRatio));
      train.push(...shuffled.slice(0, nTrain));
      val.push(...shuffled.slice(nTrain, nTrain + nVal));
      test.push(...shuffled.slice(nTrain + nVal));
    });

  return {
    train: seededShuffle(train, seed + 1),
    val: seededShuffle(val, seed + 2),
    test: seededShuffle(test, seed + 3),
  };
}

/**
 * Compute balanced inverse-frequency class weights: N / (K * count_k)
 * matching sklearn compute_class_weight('balanced') and Task 2 PyTorch formula.
 */
export function computeClassWeights(labels: number[], numClasses: number): number[] {
  const counts = new Array<number>(numClasses).fill(0);
  for (const lbl of labels) {
    if (lbl >= 0 && lbl < numClasses) counts[lbl] += 1;
  }
  const total = labels.length;
  return counts.map((c) => (c > 0 ? total / (numClasses * c) : 1));
}

export function buildEvaluationSummary(
  yTrue: number[],
  yPred: number[],
  labels: string[]
): EvaluationSummary {
  const k = labels.length;
  const cm: number[][] = Array.from({ length: k }, () => new Array<number>(k).fill(0));
  let correct = 0;

  for (let i = 0; i < yTrue.length; i++) {
    const t = yTrue[i];
    const p = yPred[i];
    if (t >= 0 && t < k && p >= 0 && p < k) {
      cm[t][p] += 1;
      if (t === p) correct += 1;
    }
  }

  const rows: ClassReportRow[] = labels.map((label, idx) => {
    const tp = cm[idx][idx];
    const fp = cm.reduce((acc, row, rIdx) => acc + (rIdx === idx ? 0 : row[idx]), 0);
    const fn = cm[idx].reduce((acc, val, cIdx) => acc + (cIdx === idx ? 0 : val), 0);
    const support = cm[idx].reduce((acc, val) => acc + val, 0);

    const precision = tp + fp > 0 ? tp / (tp + fp) : 0;
    const recall = tp + fn > 0 ? tp / (tp + fn) : 0;
    const f1 = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;
    return { label, precision, recall, f1, support };
  });

  const totalSamples = yTrue.length;
  const accuracy = totalSamples > 0 ? correct / totalSamples : 0;
  const macroPrecision = rows.reduce((s, r) => s + r.precision, 0) / Math.max(1, k);
  const macroRecall = rows.reduce((s, r) => s + r.recall, 0) / Math.max(1, k);
  const macroF1 = rows.reduce((s, r) => s + r.f1, 0) / Math.max(1, k);
  const weightedF1 =
    totalSamples > 0
      ? rows.reduce((s, r) => s + r.f1 * r.support, 0) / totalSamples
      : 0;

  return {
    accuracy,
    macroPrecision,
    macroRecall,
    macroF1,
    weightedF1,
    totalSamples,
    correctSamples: correct,
    labels,
    confusionMatrix: cm,
    rows,
  };
}

/**
 * Robust RFC-4180-style CSV parser that handles quoted commas and trimmed headers.
 */
export function parseCSV(text: string): { headers: string[]; rows: Record<string, string>[] } {
  const cleanText = text.replace(/^\uFEFF/, '');
  const lines: string[] = [];
  let current = '';
  let inQuotes = false;

  for (let i = 0; i < cleanText.length; i++) {
    const ch = cleanText[i];
    const next = cleanText[i + 1];
    if (ch === '"') {
      if (inQuotes && next === '"') {
        current += '"';
        i++;
      } else {
        inQuotes = !inQuotes;
      }
    } else if ((ch === '\n' || ch === '\r') && !inQuotes) {
      if (ch === '\r' && next === '\n') i++;
      if (current.trim().length > 0) lines.push(current);
      current = '';
    } else {
      current += ch;
    }
  }
  if (current.trim().length > 0) lines.push(current);

  if (lines.length === 0) return { headers: [], rows: [] };

  const splitRow = (line: string): string[] => {
    const result: string[] = [];
    let field = '';
    let quoted = false;
    for (let i = 0; i < line.length; i++) {
      const ch = line[i];
      const next = line[i + 1];
      if (ch === '"') {
        if (quoted && next === '"') {
          field += '"';
          i++;
        } else {
          quoted = !quoted;
        }
      } else if (ch === ',' && !quoted) {
        result.push(field.trim());
        field = '';
      } else {
        field += ch;
      }
    }
    result.push(field.trim());
    return result;
  };

  const headers = splitRow(lines[0]).map((h) => h.trim());
  const rows: Record<string, string>[] = [];

  for (let i = 1; i < lines.length; i++) {
    const values = splitRow(lines[i]);
    if (values.length === 0 || values.every((v) => v === '')) continue;
    const obj: Record<string, string> = {};
    headers.forEach((h, idx) => {
      obj[h] = values[idx] ?? '';
    });
    rows.push(obj);
  }

  return { headers, rows };
}

/**
 * Text cleaning mirroring Task 2 clean_text()
 */
export function cleanReviewText(text: string): string {
  return text.toLowerCase().replace(/[^a-z0-9\s']/g, ' ').replace(/\s+/g, ' ').trim();
}

/**
 * Exact random_adjacent_swap augmentation mirroring Task 2 Colab notebook.
 */
export function randomAdjacentSwap(text: string, rng: () => number): string {
  const words = text.split(/\s+/).filter(Boolean);
  if (words.length < 4) return text;
  const idx = Math.floor(rng() * (words.length - 1));
  const copy = [...words];
  const tmp = copy[idx];
  copy[idx] = copy[idx + 1];
  copy[idx + 1] = tmp;
  return copy.join(' ');
}

export function gaussianNoise(rng: () => number): number {
  const u1 = Math.max(1e-7, rng());
  const u2 = rng();
  return Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2);
}

export function formatPct(val: number, digits = 1): string {
  return `${(val * 100).toFixed(digits)}%`;
}

export function formatNum(val: number, digits = 4): string {
  return Number.isFinite(val) ? val.toFixed(digits) : '—';
}
