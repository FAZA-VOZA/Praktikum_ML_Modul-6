import { useEffect, useMemo, useRef, useState } from 'react';
import * as tf from '@tensorflow/tfjs';
import { Play, RotateCcw, Upload } from 'lucide-react';
import { MODULE5_SPECS } from '../data/module5Specs';
import {
  EDUCATION_OPTIONS,
  MARITAL_OPTIONS,
  OCCUPATION_OPTIONS,
  SAMPLE_TABULAR_DATASET,
  WORKCLASS_OPTIONS,
} from '../data/sampleDatasets';
import type { EpochMetric, EvaluationSummary, TabularRow } from '../types/ml';
import {
  buildEvaluationSummary,
  computeClassWeights,
  createSeededRng,
  formatNum,
  formatPct,
  gaussianNoise,
  parseCSV,
  stratifiedSplit,
} from '../utils/metrics';
import {
  ClassificationReportTable,
  ConfusionMatrixGrid,
  DistributionBarChart,
  TrainingCurves,
} from './MetricCharts';

interface TabularPreprocessor {
  numCols: string[];
  catCols: string[];
  numMedians: number[];
  numMeans: number[];
  numStds: number[];
  catModes: string[];
  catCategories: string[][];
}

interface ErrorRow {
  age: number;
  education: string;
  occupation: string;
  hours: number;
  trueLabel: number;
  predLabel: number;
  probGt50K: number;
  correct: boolean;
}

function fitPreprocessor(trainRows: TabularRow[], numCols: string[], catCols: string[]): TabularPreprocessor {
  const numMedians = numCols.map((col) => {
    const vals = trainRows.map((r) => Number(r[col])).filter(Number.isFinite).sort((a, b) => a - b);
    return vals.length ? vals[Math.floor(vals.length / 2)] : 0;
  });
  const numMeans: number[] = [];
  const numStds: number[] = [];
  numCols.forEach((col, i) => {
    const vals = trainRows.map((r) => {
      const v = Number(r[col]);
      return Number.isFinite(v) ? v : numMedians[i];
    });
    const mean = vals.reduce((a, b) => a + b, 0) / Math.max(1, vals.length);
    const std = Math.sqrt(vals.reduce((a, b) => a + (b - mean) ** 2, 0) / Math.max(1, vals.length));
    numMeans.push(mean);
    numStds.push(std || 1);
  });

  const catModes: string[] = [];
  const catCategories: string[][] = [];
  catCols.forEach((col) => {
    const counts = new Map<string, number>();
    trainRows.forEach((r) => {
      const raw = String(r[col] ?? '').trim();
      if (!raw || raw === '?') return;
      counts.set(raw, (counts.get(raw) ?? 0) + 1);
    });
    const sorted = Array.from(counts.entries()).sort((a, b) => b[1] - a[1]);
    catModes.push(sorted[0]?.[0] ?? 'Unknown');
    catCategories.push(Array.from(counts.keys()).sort());
  });
  return { numCols, catCols, numMedians, numMeans, numStds, catModes, catCategories };
}

function transformRow(row: TabularRow, prep: TabularPreprocessor): number[] {
  const vec: number[] = [];
  prep.numCols.forEach((col, i) => {
    const raw = Number(row[col]);
    vec.push(((Number.isFinite(raw) ? raw : prep.numMedians[i]) - prep.numMeans[i]) / prep.numStds[i]);
  });
  prep.catCols.forEach((col, i) => {
    const raw = String(row[col] ?? '').trim();
    const imputed = !raw || raw === '?' ? prep.catModes[i] : raw;
    prep.catCategories[i].forEach((cat) => vec.push(imputed === cat ? 1 : 0));
  });
  return vec;
}

const DEFAULT_NUM_COLS = ['age', 'education-num', 'capital-gain', 'hours-per-week'];
const DEFAULT_CAT_COLS = ['workclass', 'education', 'marital-status', 'occupation', 'sex'];
const CLASS_NAMES = ['<=50K (0)', '>50K (1)'];
const ATTACHED_TABULAR_URL = '/assets/aistudio/tabular_16987297.csv';

function normalizeTabularRecords(rawRows: Record<string, string>[]): TabularRow[] {
  const mapped: TabularRow[] = [];
  for (const r of rawRows) {
    const age = Number(r['age']);
    const eduNum = Number(r['educational-num'] ?? r['education-num']);
    const hours = Number(r['hours-per-week']);
    const capGain = Number(r['capital-gain'] || 0);
    if (!Number.isFinite(age) || !Number.isFinite(hours)) continue;
    mapped.push({
      age,
      workclass: (r['workclass'] ?? '').trim() || '?',
      education: (r['education'] ?? '').trim() || '?',
      'education-num': Number.isFinite(eduNum) ? eduNum : 9,
      'marital-status': (r['marital-status'] ?? '').trim() || '?',
      occupation: (r['occupation'] ?? '').trim() || '?',
      sex: (r['gender'] ?? r['sex'] ?? '').trim() || '?',
      'capital-gain': Number.isFinite(capGain) ? capGain : 0,
      'hours-per-week': hours,
      'income_>50K': Number(r['income_>50K']) === 1 ? 1 : 0,
    });
  }
  return mapped;
}

function sampleStratified(data: TabularRow[], maxRows: number): TabularRow[] {
  if (data.length <= maxRows) return data;
  const rng = createSeededRng(42);
  const pos = data.filter((r) => Number(r['income_>50K']) === 1);
  const neg = data.filter((r) => Number(r['income_>50K']) === 0);
  const shuffle = (arr: TabularRow[]) => {
    const out = [...arr];
    for (let i = out.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      [out[i], out[j]] = [out[j], out[i]];
    }
    return out;
  };
  const ratioPos = pos.length / data.length;
  const nPos = Math.max(10, Math.round(maxRows * ratioPos));
  const nNeg = Math.max(10, maxRows - nPos);
  return shuffle([...shuffle(pos).slice(0, nPos), ...shuffle(neg).slice(0, nNeg)]);
}

export function TabularLabView() {
  const spec = MODULE5_SPECS.find((s) => s.id === 'task3')!;
  const fileRef = useRef<HTMLInputElement | null>(null);

  const [rows, setRows] = useState<TabularRow[]>(SAMPLE_TABULAR_DATASET);
  const [sourceName, setSourceName] = useState('Memuat tabular.csv…');
  const [loadingDefault, setLoadingDefault] = useState(false);
  const [trainSampleLimit, setTrainSampleLimit] = useState(2000);
  const [uploadError, setUploadError] = useState<string | null>(null);

  const [arch, setArch] = useState<'residual' | 'mlp' | 'linear'>('residual');
  const [useNoiseAug, setUseNoiseAug] = useState(true);
  const [useClassWeights, setUseClassWeights] = useState(true);
  const [epochs, setEpochs] = useState(20);
  const [training, setTraining] = useState(false);

  const loadAttachedTabular = async () => {
    setLoadingDefault(true);
    setUploadError(null);
    try {
      const res = await fetch(ATTACHED_TABULAR_URL);
      if (!res.ok) throw new Error('File tabular.csv bawaan tidak ditemukan.');
      const text = await res.text();
      const parsed = parseCSV(text);
      const mapped = normalizeTabularRecords(parsed.rows);
      if (mapped.length < 20) throw new Error('Isi tabular.csv tidak mencukupi.');
      setRows(mapped);
      setSourceName(`tabular.csv asli (${mapped.length.toLocaleString('id-ID')} baris)`);
      setEvaluation(null);
      setHistory([]);
      setErrorRows([]);
      setProfileProb(null);
    } catch {
      setRows(SAMPLE_TABULAR_DATASET);
      setSourceName(`Sampel bawaan (${SAMPLE_TABULAR_DATASET.length} baris)`);
    } finally {
      setLoadingDefault(false);
    }
  };

  useEffect(() => {
    loadAttachedTabular();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const modelRef = useRef<tf.LayersModel | null>(null);
  const [prepState, setPrepState] = useState<TabularPreprocessor | null>(null);
  const [history, setHistory] = useState<EpochMetric[]>([]);
  const [evaluation, setEvaluation] = useState<EvaluationSummary | null>(null);
  const [errorRows, setErrorRows] = useState<ErrorRow[]>([]);
  const [showErrorsOnly, setShowErrorsOnly] = useState(false);

  const [profile, setProfile] = useState<TabularRow>({
    age: 42,
    workclass: 'Private',
    education: 'Bachelors',
    'education-num': 13,
    'marital-status': 'Married-civ-spouse',
    occupation: 'Exec-managerial',
    sex: 'Male',
    'capital-gain': 5000,
    'hours-per-week': 45,
    'income_>50K': 1,
  });
  const [profileProb, setProfileProb] = useState<number | null>(null);
  const [subTab, setSubTab] = useState<'lab' | 'notebook'>('lab');

  const eda = useMemo(() => {
    const classCounts = [0, 0];
    let missingCells = 0;
    const ageBins = [
      { label: '<25', count: 0 },
      { label: '25–34', count: 0 },
      { label: '35–44', count: 0 },
      { label: '45–54', count: 0 },
      { label: '55+', count: 0 },
    ];
    rows.forEach((r) => {
      classCounts[Number(r['income_>50K']) === 1 ? 1 : 0] += 1;
      DEFAULT_CAT_COLS.forEach((c) => {
        const val = String(r[c] ?? '').trim();
        if (!val || val === '?') missingCells += 1;
      });
      const age = Number(r.age);
      if (age < 25) ageBins[0].count++;
      else if (age < 35) ageBins[1].count++;
      else if (age < 45) ageBins[2].count++;
      else if (age < 55) ageBins[3].count++;
      else ageBins[4].count++;
    });
    return {
      total: rows.length,
      missingCells,
      classDist: [
        { label: '<=50K (0)', count: classCounts[0], color: '#0D9488' },
        { label: '>50K (1)', count: classCounts[1], color: '#D97706' },
      ],
      ageBins,
    };
  }, [rows]);

  const handleUploadCSV = async (file: File | undefined) => {
    if (!file) return;
    setUploadError(null);
    try {
      const parsed = parseCSV(await file.text());
      if (parsed.rows.length < 20) {
        setUploadError('Minimal dibutuhkan 20 baris valid.');
        return;
      }
      if (!parsed.headers.includes('income_>50K')) {
        setUploadError('CSV wajib memiliki kolom target "income_>50K".');
        return;
      }
      const mapped = normalizeTabularRecords(parsed.rows);
      if (mapped.length < 20) {
        setUploadError('Minimal dibutuhkan 20 baris valid.');
        return;
      }
      setRows(mapped);
      setSourceName(`${file.name} (${mapped.length.toLocaleString('id-ID')} baris)`);
      setEvaluation(null);
      setHistory([]);
      setErrorRows([]);
      setProfileProb(null);
    } catch (err) {
      setUploadError(err instanceof Error ? err.message : 'Gagal membaca CSV.');
    }
  };

  const predictSingleProfile = async (
    model: tf.LayersModel | null,
    prep: TabularPreprocessor | null,
    row: TabularRow
  ) => {
    if (!model || !prep) return;
    const vec = transformRow(row, prep);
    const x = tf.tensor2d([vec], [1, vec.length]);
    const out = model.predict(x) as tf.Tensor;
    const data = await out.data();
    x.dispose();
    out.dispose();
    setProfileProb(data[1] ?? 0);
  };

  const buildModel = (inFeatures: number): tf.LayersModel => {
    if (arch === 'linear') {
      return tf.sequential({
        layers: [tf.layers.dense({ inputShape: [inFeatures], units: 2, activation: 'softmax' })],
      });
    }
    if (arch === 'mlp') {
      return tf.sequential({
        layers: [
          tf.layers.dense({ inputShape: [inFeatures], units: 64, activation: 'relu' }),
          tf.layers.dropout({ rate: 0.25 }),
          tf.layers.dense({ units: 32, activation: 'relu' }),
          tf.layers.dense({ units: 2, activation: 'softmax' }),
        ],
      });
    }
    const input = tf.input({ shape: [inFeatures] });
    let h = tf.layers.dense({ units: 64, activation: 'elu' }).apply(input) as tf.SymbolicTensor;
    h = tf.layers.batchNormalization().apply(h) as tf.SymbolicTensor;
    h = tf.layers.dropout({ rate: 0.25 }).apply(h) as tf.SymbolicTensor;
    let block = tf.layers.dense({ units: 64, activation: 'elu' }).apply(h) as tf.SymbolicTensor;
    block = tf.layers.batchNormalization().apply(block) as tf.SymbolicTensor;
    block = tf.layers.dropout({ rate: 0.25 }).apply(block) as tf.SymbolicTensor;
    block = tf.layers.dense({ units: 64 }).apply(block) as tf.SymbolicTensor;
    block = tf.layers.batchNormalization().apply(block) as tf.SymbolicTensor;
    const sum = tf.layers.add().apply([h, block]) as tf.SymbolicTensor;
    const act = tf.layers.activation({ activation: 'elu' }).apply(sum) as tf.SymbolicTensor;
    const output = tf.layers.dense({ units: 2, activation: 'softmax' }).apply(act) as tf.SymbolicTensor;
    return tf.model({ inputs: input, outputs: output });
  };

  const trainModel = async () => {
    setTraining(true);
    setUploadError(null);
    setHistory([]);
    try {
      await tf.ready();
      const workingRows = sampleStratified(rows, trainSampleLimit);
      const { train, val, test } = stratifiedSplit(
        workingRows,
        (r) => r['income_>50K'],
        0.7,
        0.15,
        42
      );
      const prep = fitPreprocessor(train, DEFAULT_NUM_COLS, DEFAULT_CAT_COLS);
      setPrepState(prep);

      const xTrainBase = train.map((r) => transformRow(r, prep));
      const yTrainBase = train.map((r) => (Number(r['income_>50K']) === 1 ? 1 : 0));
      let xTrainFinal = xTrainBase;
      let yTrainFinal = yTrainBase;
      if (useNoiseAug) {
        const rng = createSeededRng(42);
        const nNum = DEFAULT_NUM_COLS.length;
        xTrainFinal = [
          ...xTrainBase,
          ...xTrainBase.map((vec) => vec.map((v, idx) => (idx < nNum ? v + gaussianNoise(rng) * 0.05 : v))),
        ];
        yTrainFinal = [...yTrainBase, ...yTrainBase];
      }

      const xTrainT = tf.tensor2d(xTrainFinal);
      const yTrainT = tf.oneHot(tf.tensor1d(yTrainFinal, 'int32'), 2);
      const xValT = tf.tensor2d(val.map((r) => transformRow(r, prep)));
      const yValT = tf.oneHot(
        tf.tensor1d(val.map((r) => (Number(r['income_>50K']) === 1 ? 1 : 0)), 'int32'),
        2
      );
      const xTestT = tf.tensor2d(test.map((r) => transformRow(r, prep)));
      const yTest = test.map((r) => (Number(r['income_>50K']) === 1 ? 1 : 0));

      const wArr = computeClassWeights(yTrainFinal, 2);
      if (modelRef.current) modelRef.current.dispose();
      const model = buildModel(xTrainFinal[0].length);
      model.compile({
        optimizer: tf.train.adam(arch === 'linear' ? 0.02 : 0.005),
        loss: 'categoricalCrossentropy',
        metrics: ['accuracy'],
      });

      const hist: EpochMetric[] = [];
      await model.fit(xTrainT, yTrainT, {
        epochs,
        batchSize: Math.min(32, Math.max(8, xTrainFinal.length)),
        shuffle: true,
        validationData: [xValT, yValT],
        classWeight: useClassWeights ? { 0: wArr[0], 1: wArr[1] } : undefined,
        callbacks: {
          onEpochEnd: (epoch, logs) => {
            hist.push({
              epoch: epoch + 1,
              loss: Number(logs?.loss ?? 0),
              acc: Number(logs?.acc ?? 0),
              valLoss: Number(logs?.val_loss ?? 0),
              valAcc: Number(logs?.val_acc ?? 0),
            });
            setHistory([...hist]);
          },
        },
      });

      const predTensor = model.predict(xTestT) as tf.Tensor;
      const predData = await predTensor.data();
      const yPred: number[] = [];
      const detailed: ErrorRow[] = [];
      for (let i = 0; i < test.length; i++) {
        const p1 = predData[i * 2 + 1];
        const pred = p1 >= predData[i * 2] ? 1 : 0;
        yPred.push(pred);
        detailed.push({
          age: test[i].age,
          education: test[i].education,
          occupation: test[i].occupation,
          hours: test[i]['hours-per-week'],
          trueLabel: yTest[i],
          predLabel: pred,
          probGt50K: p1,
          correct: pred === yTest[i],
        });
      }

      setEvaluation(buildEvaluationSummary(yTest, yPred, CLASS_NAMES));
      setErrorRows(detailed);
      modelRef.current = model;
      await predictSingleProfile(model, prep, profile);

      xTrainT.dispose();
      yTrainT.dispose();
      xValT.dispose();
      yValT.dispose();
      xTestT.dispose();
      predTensor.dispose();
    } catch (err) {
      setUploadError(err instanceof Error ? err.message : 'Proses training gagal.');
    } finally {
      setTraining(false);
    }
  };

  const updateProfile = <K extends keyof TabularRow>(key: K, val: TabularRow[K]) => {
    const next = { ...profile, [key]: val };
    if (key === 'education') {
      const match = EDUCATION_OPTIONS.find((e) => e.label === val);
      if (match) next['education-num'] = match.num;
    }
    setProfile(next);
    predictSingleProfile(modelRef.current, prepState, next);
  };

  const visibleRows = showErrorsOnly ? errorRows.filter((r) => !r.correct) : errorRows;

  return (
    <div className="space-y-6">
      <div className="flex flex-col gap-4 rounded-xl border border-amber-200/80 bg-gradient-to-br from-amber-50 via-white to-orange-50/70 p-5 sm:flex-row sm:items-center sm:justify-between dark:border-amber-500/30 dark:from-[#2B2012] dark:via-[#131C32] dark:to-[#281A12]">
        <div>
          <p className="text-[11.5px] font-semibold text-amber-800 dark:text-amber-300">
            Task 3 · TabNet / Residual MLP
          </p>
          <h1 className="mt-0.5 text-[24px] font-bold tracking-tight text-slate-900 dark:text-white">
            Tabular Classification Lab
          </h1>
          <p className="mt-1 text-[13.5px] text-slate-600 dark:text-slate-300">
            Prediksi pendapatan income_&gt;50K dengan simulasi profil interaktif.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2 shrink-0">
          {!sourceName.startsWith('tabular.csv asli') && (
            <button
              type="button"
              onClick={loadAttachedTabular}
              disabled={loadingDefault}
              className="inline-flex items-center gap-1.5 rounded-lg border border-amber-200 bg-white px-3 py-2 text-[12.5px] font-medium text-amber-900 hover:bg-amber-50 dark:border-amber-500/40 dark:bg-[#261D13] dark:text-amber-200 dark:hover:bg-amber-950 whitespace-nowrap"
            >
              <RotateCcw className="h-3.5 w-3.5" />
              Muat tabular.csv
            </button>
          )}
          <button
            type="button"
            onClick={() => fileRef.current?.click()}
            className="inline-flex items-center gap-1.5 rounded-lg border border-amber-200 bg-white px-3 py-2 text-[12.5px] font-medium text-amber-900 hover:bg-amber-50 dark:border-amber-500/40 dark:bg-[#261D13] dark:text-amber-200 dark:hover:bg-amber-950 whitespace-nowrap"
          >
            <Upload className="h-3.5 w-3.5" />
            Upload CSV
          </button>
          <input
            ref={fileRef}
            type="file"
            accept=".csv,text/csv"
            className="hidden"
            onChange={(e) => handleUploadCSV(e.target.files?.[0])}
          />
          <div className="inline-flex rounded-lg border border-amber-200/80 bg-white/80 p-1 dark:border-amber-500/30 dark:bg-[#0B1325]/80">
            {[
              { id: 'lab', label: 'Lab' },
              { id: 'notebook', label: 'Alur Colab' },
            ].map((t) => (
              <button
                key={t.id}
                type="button"
                onClick={() => setSubTab(t.id as 'lab' | 'notebook')}
                className={`rounded-md px-3 py-1 text-[12.5px] font-medium whitespace-nowrap ${
                  subTab === t.id
                    ? 'bg-amber-600 text-white shadow-sm dark:bg-amber-400 dark:text-slate-950'
                    : 'text-slate-600 hover:text-amber-900 dark:text-slate-300 dark:hover:text-amber-200'
                }`}
              >
                {t.label}
              </button>
            ))}
          </div>
        </div>
      </div>

      {uploadError && (
        <div className="rounded-lg border border-rose-200 bg-rose-50 px-4 py-3 text-[13px] text-rose-800 dark:border-rose-900/70 dark:bg-rose-950/50 dark:text-rose-200">
          {uploadError}
        </div>
      )}

      {subTab === 'lab' ? (
        <div className="space-y-6">
          <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
            <div className="rounded-xl border border-slate-200/90 bg-white p-6 space-y-4 lg:col-span-7 dark:border-slate-700/60 dark:bg-[#131C32]">
              <div className="flex flex-wrap items-baseline justify-between gap-2">
                <h2 className="text-[15px] font-semibold text-slate-900 dark:text-white">
                  1. Ringkasan dataset (EDA)
                </h2>
                <span className="font-mono text-[12px] tabular-nums text-amber-800 dark:text-amber-300">
                  {sourceName} · {eda.missingCells.toLocaleString('id-ID')} kosong/“?”
                </span>
              </div>
              <div className="grid grid-cols-1 gap-5 sm:grid-cols-2">
                <div>
                  <p className="mb-1.5 text-[12px] font-medium text-slate-600 dark:text-slate-400">
                    Distribusi target
                  </p>
                  <DistributionBarChart data={eda.classDist} height={175} />
                </div>
                <div>
                  <p className="mb-1.5 text-[12px] font-medium text-slate-600 dark:text-slate-400">
                    Distribusi usia
                  </p>
                  <DistributionBarChart
                    data={eda.ageBins.map((b) => ({ ...b, color: '#6366F1' }))}
                    height={175}
                  />
                </div>
              </div>
            </div>

            <div className="rounded-xl border border-slate-200/90 bg-white p-6 space-y-4 lg:col-span-5 dark:border-slate-700/60 dark:bg-[#131C32]">
              <h2 className="text-[15px] font-semibold text-slate-900 dark:text-white">
                2. Pengaturan training
              </h2>
              <div className="space-y-3 text-[13px]">
                <div className="grid grid-cols-2 gap-3">
                  <label className="block text-[12.5px] text-slate-700 dark:text-slate-300">
                    Arsitektur
                    <select
                      value={arch}
                      onChange={(e) => setArch(e.target.value as typeof arch)}
                      className="mt-1 w-full rounded-lg border border-slate-200 bg-white px-2.5 py-2 text-[12.5px] text-slate-900 dark:border-slate-700 dark:bg-[#0B1325] dark:text-slate-100"
                    >
                      <option value="residual">Residual MLP</option>
                      <option value="mlp">Compact Dense MLP</option>
                      <option value="linear">Logistic Linear</option>
                    </select>
                  </label>

                  <label className="block text-[12.5px] text-slate-700 dark:text-slate-300">
                    Sampel training
                    <select
                      value={trainSampleLimit}
                      onChange={(e) => setTrainSampleLimit(Number(e.target.value))}
                      className="mt-1 w-full rounded-lg border border-slate-200 bg-white px-2.5 py-2 text-[12.5px] font-mono text-slate-900 dark:border-slate-700 dark:bg-[#0B1325] dark:text-slate-100"
                    >
                      <option value={1000}>1.000 baris</option>
                      <option value={2000}>2.000 baris</option>
                      <option value={4000}>4.000 baris</option>
                      <option value={8000}>8.000 baris</option>
                    </select>
                  </label>
                </div>

                <label className="flex items-center justify-between gap-2 text-slate-700 dark:text-slate-300">
                  <span>Gaussian noise (σ = 0.05)</span>
                  <input
                    type="checkbox"
                    checked={useNoiseAug}
                    onChange={(e) => setUseNoiseAug(e.target.checked)}
                    className="h-4 w-4 accent-amber-600"
                  />
                </label>

                <label className="flex items-center justify-between gap-2 text-slate-700 dark:text-slate-300">
                  <span>Balanced class weights</span>
                  <input
                    type="checkbox"
                    checked={useClassWeights}
                    onChange={(e) => setUseClassWeights(e.target.checked)}
                    className="h-4 w-4 accent-amber-600"
                  />
                </label>

                <label className="block text-[12.5px] text-slate-700 dark:text-slate-300">
                  <span className="flex justify-between">
                    <span>Epochs</span>
                    <span className="font-mono tabular-nums">{epochs}</span>
                  </span>
                  <input
                    type="range"
                    min={8}
                    max={40}
                    step={2}
                    value={epochs}
                    onChange={(e) => setEpochs(Number(e.target.value))}
                    className="mt-1 w-full accent-amber-600"
                  />
                </label>
              </div>

              <button
                type="button"
                onClick={trainModel}
                disabled={training}
                className="flex w-full items-center justify-center gap-2 rounded-lg bg-amber-600 px-4 py-2.5 text-[13.5px] font-semibold text-white shadow-sm hover:bg-amber-700 disabled:opacity-60 dark:bg-amber-400 dark:text-slate-950 dark:hover:bg-amber-300"
              >
                <Play className="h-4 w-4" />
                {training ? 'Melatih model…' : 'Latih Model Tabular'}
              </button>
            </div>
          </div>

          <div className="rounded-xl border border-slate-200/90 bg-white p-6 space-y-5 dark:border-slate-700/60 dark:bg-[#131C32]">
            <div className="flex flex-wrap items-baseline justify-between gap-2">
              <h2 className="text-[15px] font-semibold text-slate-900 dark:text-white">
                3. Simulasi profil pendapatan
              </h2>
              {profileProb !== null && (
                <div className="text-right">
                  <span className="font-mono text-[22px] font-bold tabular-nums text-slate-900 dark:text-white">
                    {formatPct(profileProb, 1)}
                  </span>
                  <span
                    className={`ml-2 text-[12.5px] font-semibold ${
                      profileProb >= 0.5
                        ? 'text-amber-700 dark:text-amber-300'
                        : 'text-teal-700 dark:text-teal-300'
                    }`}
                  >
                    {profileProb >= 0.5 ? '>50K (1)' : '<=50K (0)'}
                  </span>
                </div>
              )}
            </div>

            <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4 text-[12.5px]">
              <label className="block text-slate-600 dark:text-slate-400">
                <span className="flex justify-between">
                  <span>Age</span>
                  <span className="font-mono tabular-nums text-slate-900 dark:text-white">{profile.age}</span>
                </span>
                <input
                  type="range"
                  min={18}
                  max={70}
                  value={profile.age}
                  onChange={(e) => updateProfile('age', Number(e.target.value))}
                  className="mt-1.5 w-full accent-amber-600"
                />
              </label>

              <label className="block text-slate-600 dark:text-slate-400">
                <span className="flex justify-between">
                  <span>Hours per week</span>
                  <span className="font-mono tabular-nums text-slate-900 dark:text-white">
                    {profile['hours-per-week']}
                  </span>
                </span>
                <input
                  type="range"
                  min={10}
                  max={80}
                  value={profile['hours-per-week']}
                  onChange={(e) => updateProfile('hours-per-week', Number(e.target.value))}
                  className="mt-1.5 w-full accent-amber-600"
                />
              </label>

              <label className="block text-slate-600 dark:text-slate-400">
                <span className="flex justify-between">
                  <span>Capital gain ($)</span>
                  <span className="font-mono tabular-nums text-slate-900 dark:text-white">
                    {profile['capital-gain']}
                  </span>
                </span>
                <input
                  type="range"
                  min={0}
                  max={20000}
                  step={500}
                  value={profile['capital-gain']}
                  onChange={(e) => updateProfile('capital-gain', Number(e.target.value))}
                  className="mt-1.5 w-full accent-amber-600"
                />
              </label>

              <label className="block text-slate-600 dark:text-slate-400">
                Education
                <select
                  value={profile.education}
                  onChange={(e) => updateProfile('education', e.target.value)}
                  className="mt-1 w-full rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-slate-900 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-100"
                >
                  {EDUCATION_OPTIONS.map((opt) => (
                    <option key={opt.label} value={opt.label}>
                      {opt.label}
                    </option>
                  ))}
                </select>
              </label>

              <label className="block text-slate-600 dark:text-slate-400">
                Occupation
                <select
                  value={profile.occupation}
                  onChange={(e) => updateProfile('occupation', e.target.value)}
                  className="mt-1 w-full rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-slate-900 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-100"
                >
                  {OCCUPATION_OPTIONS.map((opt) => (
                    <option key={opt} value={opt}>
                      {opt}
                    </option>
                  ))}
                </select>
              </label>

              <label className="block text-slate-600 dark:text-slate-400">
                Workclass
                <select
                  value={profile.workclass}
                  onChange={(e) => updateProfile('workclass', e.target.value)}
                  className="mt-1 w-full rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-slate-900 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-100"
                >
                  {WORKCLASS_OPTIONS.map((opt) => (
                    <option key={opt} value={opt}>
                      {opt}
                    </option>
                  ))}
                </select>
              </label>

              <label className="block text-slate-600 dark:text-slate-400">
                Marital status
                <select
                  value={profile['marital-status']}
                  onChange={(e) => updateProfile('marital-status', e.target.value)}
                  className="mt-1 w-full rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-slate-900 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-100"
                >
                  {MARITAL_OPTIONS.map((opt) => (
                    <option key={opt} value={opt}>
                      {opt}
                    </option>
                  ))}
                </select>
              </label>

              <label className="block text-slate-600 dark:text-slate-400">
                Sex
                <select
                  value={profile.sex}
                  onChange={(e) => updateProfile('sex', e.target.value)}
                  className="mt-1 w-full rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-slate-900 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-100"
                >
                  <option value="Male">Male</option>
                  <option value="Female">Female</option>
                </select>
              </label>
            </div>

            {profileProb === null ? (
              <p className="text-[12.5px] text-slate-500 dark:text-slate-400">
                Latih model terlebih dahulu untuk mengaktifkan simulasi profil.
              </p>
            ) : (
              <div className="h-2.5 w-full overflow-hidden rounded-full bg-slate-100 dark:bg-slate-800">
                <div
                  className={`h-full rounded-full transition-all duration-300 ${
                    profileProb >= 0.5
                      ? 'bg-amber-500 dark:bg-amber-400'
                      : 'bg-teal-600 dark:bg-teal-400'
                  }`}
                  style={{ width: `${Math.max(2, profileProb * 100)}%` }}
                />
              </div>
            )}
          </div>

          <div className="rounded-xl border border-slate-200/90 bg-white p-6 space-y-4 dark:border-slate-700/60 dark:bg-[#131C32]">
            <h2 className="text-[15px] font-semibold text-slate-900 dark:text-white">
              Kurva training & validation
            </h2>
            <TrainingCurves history={history} height={220} />
          </div>

          {evaluation && (
            <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
              <div className="rounded-xl border border-slate-200/90 bg-white p-6 space-y-4 lg:col-span-5 dark:border-slate-700/60 dark:bg-[#131C32]">
                <h2 className="text-[15px] font-semibold text-slate-900 dark:text-white">
                  Confusion Matrix
                </h2>
                <ConfusionMatrixGrid evaluation={evaluation} />
              </div>
              <div className="rounded-xl border border-slate-200/90 bg-white p-6 space-y-4 lg:col-span-7 dark:border-slate-700/60 dark:bg-[#131C32]">
                <div className="flex items-baseline justify-between">
                  <h2 className="text-[15px] font-semibold text-slate-900 dark:text-white">
                    Classification Report
                  </h2>
                  <span className="font-mono text-[12px] tabular-nums text-amber-800 dark:text-amber-300">
                    {evaluation.correctSamples} / {evaluation.totalSamples} benar
                  </span>
                </div>
                <ClassificationReportTable evaluation={evaluation} />
              </div>
            </div>
          )}

          {errorRows.length > 0 && (
            <div className="rounded-xl border border-slate-200/90 bg-white overflow-hidden dark:border-slate-700/60 dark:bg-[#131C32]">
              <div className="flex flex-wrap items-center justify-between gap-2 px-6 py-4 border-b border-slate-200 dark:border-slate-800">
                <h2 className="text-[15px] font-semibold text-slate-900 dark:text-white">
                  Hasil prediksi data test
                </h2>
                <div className="inline-flex rounded-lg bg-amber-50 p-0.5 text-[12px] dark:bg-amber-950/50">
                  <button
                    type="button"
                    onClick={() => setShowErrorsOnly(false)}
                    className={`rounded-md px-2.5 py-1 font-medium ${
                      !showErrorsOnly
                        ? 'bg-amber-600 text-white shadow-sm dark:bg-amber-400 dark:text-slate-950'
                        : 'text-amber-900 dark:text-amber-200/80'
                    }`}
                  >
                    Semua ({errorRows.length})
                  </button>
                  <button
                    type="button"
                    onClick={() => setShowErrorsOnly(true)}
                    className={`rounded-md px-2.5 py-1 font-medium ${
                      showErrorsOnly
                        ? 'bg-rose-600 text-white shadow-sm dark:bg-rose-500'
                        : 'text-amber-900 dark:text-amber-200/80'
                    }`}
                  >
                    Salah ({errorRows.filter((r) => !r.correct).length})
                  </button>
                </div>
              </div>
              <div className="overflow-x-auto">
                <table className="w-full text-left border-collapse text-[13px]">
                  <thead>
                    <tr className="bg-slate-50 border-b border-slate-200 text-[11.5px] font-semibold text-slate-600 dark:bg-slate-800/70 dark:border-slate-700 dark:text-slate-400">
                      <th className="py-2.5 px-6 text-right">Age</th>
                      <th className="py-2.5 px-3">Education</th>
                      <th className="py-2.5 px-3">Occupation</th>
                      <th className="py-2.5 px-3 text-right">Hours/wk</th>
                      <th className="py-2.5 px-3 text-right">Asli</th>
                      <th className="py-2.5 px-3 text-right">Prediksi</th>
                      <th className="py-2.5 px-3 text-right">P(&gt;50K)</th>
                      <th className="py-2.5 px-6 text-right">Hasil</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 dark:divide-slate-800 tabular-nums">
                    {visibleRows.slice(0, 20).map((r, i) => (
                      <tr key={i} className="hover:bg-slate-50/70 dark:hover:bg-slate-800/40">
                        <td className="py-2.5 px-6 text-right font-mono text-slate-700 dark:text-slate-300">{r.age}</td>
                        <td className="py-2.5 px-3 text-slate-800 dark:text-slate-200">{r.education}</td>
                        <td className="py-2.5 px-3 text-slate-700 dark:text-slate-300">{r.occupation}</td>
                        <td className="py-2.5 px-3 text-right font-mono text-slate-700 dark:text-slate-300">{r.hours}</td>
                        <td className="py-2.5 px-3 text-right font-mono text-slate-600 dark:text-slate-400">{r.trueLabel}</td>
                        <td className="py-2.5 px-3 text-right font-mono font-semibold text-slate-900 dark:text-white">{r.predLabel}</td>
                        <td className="py-2.5 px-3 text-right font-mono text-slate-600 dark:text-slate-400">
                          {formatNum(r.probGt50K, 4)}
                        </td>
                        <td
                          className={`py-2.5 px-6 text-right font-semibold ${
                            r.correct ? 'text-emerald-700 dark:text-emerald-400' : 'text-rose-700 dark:text-rose-400'
                          }`}
                        >
                          {r.correct ? 'BENAR' : 'SALAH'}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </div>
      ) : (
        <div className="rounded-xl border border-slate-200/90 bg-white p-6 space-y-6 dark:border-slate-700/60 dark:bg-[#131C32]">
          <p className="text-[13.5px] text-slate-600 dark:text-slate-300 leading-relaxed">
            {spec.webDeploymentNote}
          </p>
          <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
            <div>
              <h3 className="text-[13px] font-semibold text-slate-800 dark:text-slate-200 mb-3">
                Langkah utama
              </h3>
              <ol className="space-y-2 text-[13px] text-slate-700 dark:text-slate-300 list-decimal pl-5 leading-relaxed">
                {spec.pipelineSteps.map((step) => (
                  <li key={step}>{step}</li>
                ))}
              </ol>
            </div>
            <div>
              <h3 className="text-[13px] font-semibold text-slate-800 dark:text-slate-200 mb-3">
                Hyperparameters
              </h3>
              <dl className="divide-y divide-slate-100 border border-slate-200 rounded-lg text-[13px] dark:divide-slate-800 dark:border-slate-700">
                {spec.hyperparams.map((h) => (
                  <div key={h.key} className="flex justify-between gap-4 px-4 py-2.5">
                    <dt className="text-slate-500 dark:text-slate-400">{h.key}</dt>
                    <dd className="font-mono text-[12.5px] text-slate-900 dark:text-slate-100 text-right">
                      {h.value}
                    </dd>
                  </div>
                ))}
              </dl>
            </div>
          </div>
          <pre className="overflow-x-auto rounded-lg bg-slate-950 p-4 text-[12px] leading-relaxed text-slate-100 font-mono">
            <code>{spec.codeExcerpt}</code>
          </pre>
        </div>
      )}
    </div>
  );
}
