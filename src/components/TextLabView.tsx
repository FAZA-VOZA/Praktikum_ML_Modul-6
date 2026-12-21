import { useMemo, useRef, useState } from 'react';
import * as tf from '@tensorflow/tfjs';
import { Play, RefreshCw, Upload } from 'lucide-react';
import { MODULE5_SPECS } from '../data/module5Specs';
import { SAMPLE_TEXT_DATASET } from '../data/sampleDatasets';
import type { EpochMetric, EvaluationSummary, TextRow } from '../types/ml';
import {
  buildEvaluationSummary,
  cleanReviewText,
  computeClassWeights,
  createSeededRng,
  formatNum,
  formatPct,
  parseCSV,
  randomAdjacentSwap,
  stratifiedSplit,
} from '../utils/metrics';
import {
  ClassificationReportTable,
  ConfusionMatrixGrid,
  DistributionBarChart,
  TrainingCurves,
} from './MetricCharts';

interface TextVocabState {
  tokens: string[];
  idf: number[];
  labels: string[];
}

interface TextErrorRow {
  text: string;
  trueLabel: string;
  predLabel: string;
  confidence: number;
  correct: boolean;
}

const STOP_WORDS = new Set([
  'the', 'a', 'an', 'and', 'or', 'of', 'to', 'in', 'is', 'it', 'this', 'that', 'for', 'on', 'with',
  'as', 'at', 'by', 'be', 'are', 'was', 'were', 'from', 'my', 'i', 'me', 'have', 'has', 'had', 'so',
]);

function extractNgrams(cleaned: string): string[] {
  const words = cleaned.split(/\s+/).filter((w) => w.length > 1 && !STOP_WORDS.has(w));
  const feats = [...words];
  for (let i = 0; i < words.length - 1; i++) {
    feats.push(`${words[i]}_${words[i + 1]}`);
  }
  return feats;
}

function buildTfidfVocab(trainTexts: string[], labels: string[], maxFeatures = 260): TextVocabState {
  const dfMap = new Map<string, number>();
  for (const t of trainTexts) {
    new Set(extractNgrams(t)).forEach((tok) => dfMap.set(tok, (dfMap.get(tok) ?? 0) + 1));
  }
  const sorted = Array.from(dfMap.entries())
    .sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]))
    .slice(0, maxFeatures);
  const n = Math.max(1, trainTexts.length);
  return {
    tokens: sorted.map(([tok]) => tok),
    idf: sorted.map(([, df]) => Math.log((1 + n) / (1 + df)) + 1),
    labels,
  };
}

function vectorizeText(cleaned: string, vocab: TextVocabState): number[] {
  const vec = new Array<number>(vocab.tokens.length).fill(0);
  const counts = new Map<string, number>();
  for (const f of extractNgrams(cleaned)) counts.set(f, (counts.get(f) ?? 0) + 1);
  let normSq = 0;
  vocab.tokens.forEach((tok, idx) => {
    const tfVal = counts.get(tok) ?? 0;
    if (tfVal > 0) {
      const val = tfVal * vocab.idf[idx];
      vec[idx] = val;
      normSq += val * val;
    }
  });
  const norm = Math.sqrt(normSq);
  if (norm > 0) {
    for (let i = 0; i < vec.length; i++) vec[i] /= norm;
  }
  return vec;
}

export function TextLabView() {
  const spec = MODULE5_SPECS.find((s) => s.id === 'task2')!;
  const fileRef = useRef<HTMLInputElement | null>(null);

  const [rows, setRows] = useState<TextRow[]>(SAMPLE_TEXT_DATASET);
  const [sourceName, setSourceName] = useState('Sampel bawaan (teks.csv)');
  const [uploadError, setUploadError] = useState<string | null>(null);

  const [useAug, setUseAug] = useState(true);
  const [augFraction, setAugFraction] = useState(0.25);
  const [useClassWeights, setUseClassWeights] = useState(true);
  const [epochs, setEpochs] = useState(18);
  const [learningRate, setLearningRate] = useState(0.015);
  const [training, setTraining] = useState(false);

  const modelRef = useRef<tf.LayersModel | null>(null);
  const [vocabState, setVocabState] = useState<TextVocabState | null>(null);
  const [history, setHistory] = useState<EpochMetric[]>([]);
  const [evaluation, setEvaluation] = useState<EvaluationSummary | null>(null);
  const [testRows, setTestRows] = useState<TextErrorRow[]>([]);
  const [errorFilter, setErrorFilter] = useState<'all' | 'wrong'>('all');

  const [sampleInput, setSampleInput] = useState(
    'Battery lasts all day and shipping was super fast, really happy with this purchase!'
  );
  const [swapSeed, setSwapSeed] = useState(1);
  const [livePred, setLivePred] = useState<Array<{ label: string; prob: number }>>([]);
  const [subTab, setSubTab] = useState<'lab' | 'notebook'>('lab');

  const eda = useMemo(() => {
    const cleaned = rows
      .map((r) => ({ ...r, clean: cleanReviewText(r.cleaned_review), sent: r.sentiments.trim().toLowerCase() }))
      .filter((r) => r.clean.length > 0 && r.sent.length > 0);
    const counts = new Map<string, number>();
    cleaned.forEach((r) => counts.set(r.sent, (counts.get(r.sent) ?? 0) + 1));
    const preferredOrder = ['negative', 'neutral', 'positive'];
    const labels = Array.from(counts.keys()).every((k) => preferredOrder.includes(k))
      ? preferredOrder.filter((k) => counts.has(k))
      : Array.from(counts.keys()).sort();
    const colorMap: Record<string, string> = {
      negative: '#DC2626',
      neutral: '#D97706',
      positive: '#16A34A',
    };
    return {
      total: cleaned.length,
      labels,
      dist: labels.map((label) => ({
        label,
        count: counts.get(label) ?? 0,
        color: colorMap[label] ?? '#1D4ED8',
      })),
    };
  }, [rows]);

  const swapPreview = useMemo(() => {
    const rng = createSeededRng(42 + swapSeed * 13);
    return randomAdjacentSwap(cleanReviewText(sampleInput), rng);
  }, [sampleInput, swapSeed]);

  const handleUploadCSV = async (file: File | undefined) => {
    if (!file) return;
    setUploadError(null);
    try {
      const parsed = parseCSV(await file.text());
      if (parsed.rows.length === 0) {
        setUploadError('File CSV kosong.');
        return;
      }
      const lowerHeaders = parsed.headers.map((h) => h.toLowerCase());
      const textKey =
        parsed.headers[lowerHeaders.findIndex((h) => ['cleaned_review', 'review', 'text', 'comment'].includes(h))] ??
        parsed.headers[0];
      const labelKey =
        parsed.headers[lowerHeaders.findIndex((h) => ['sentiments', 'sentiment', 'label', 'target'].includes(h))] ??
        parsed.headers[1];
      const mapped = parsed.rows
        .map((r) => ({
          cleaned_review: (r[textKey] ?? '').trim(),
          sentiments: (r[labelKey] ?? '').trim().toLowerCase(),
        }))
        .filter((r) => r.cleaned_review && r.sentiments)
        .slice(0, 1500);
      if (mapped.length < 15) {
        setUploadError('Minimal dibutuhkan 15 baris valid.');
        return;
      }
      setRows(mapped);
      setSourceName(`${file.name} (${mapped.length} baris)`);
      setEvaluation(null);
      setHistory([]);
      setTestRows([]);
    } catch (err) {
      setUploadError(err instanceof Error ? err.message : 'Gagal membaca CSV.');
    }
  };

  const runLivePrediction = async (model: tf.LayersModel | null, vocab: TextVocabState | null, rawText: string) => {
    if (!model || !vocab) return;
    const x = tf.tensor2d([vectorizeText(cleanReviewText(rawText), vocab)], [1, vocab.tokens.length]);
    const out = model.predict(x) as tf.Tensor;
    const probs = await out.data();
    x.dispose();
    out.dispose();
    setLivePred(
      vocab.labels
        .map((label, idx) => ({ label, prob: probs[idx] ?? 0 }))
        .sort((a, b) => b.prob - a.prob)
    );
  };

  const trainModel = async () => {
    setTraining(true);
    setUploadError(null);
    setHistory([]);
    try {
      await tf.ready();
      const seen = new Set<string>();
      const cleanedRows: Array<{ text: string; label: string }> = [];
      for (const r of rows) {
        const text = cleanReviewText(r.cleaned_review);
        const label = r.sentiments.trim().toLowerCase();
        if (!text || !label || seen.has(text)) continue;
        seen.add(text);
        cleanedRows.push({ text, label });
      }

      const labels = eda.labels;
      const label2id = new Map(labels.map((l, i) => [l, i]));
      const numClasses = labels.length;
      const { train, val, test } = stratifiedSplit(cleanedRows, (r) => r.label, 0.7, 0.15, 42);

      let augTrain = [...train];
      if (useAug && numClasses >= 2) {
        const counts = new Map<string, number>();
        train.forEach((r) => counts.set(r.label, (counts.get(r.label) ?? 0) + 1));
        const minorityLabel = labels.includes('negative')
          ? 'negative'
          : Array.from(counts.entries()).sort((a, b) => a[1] - b[1])[0][0];
        const minRows = train.filter((r) => r.label === minorityLabel);
        const nAug = Math.max(1, Math.round(minRows.length * augFraction));
        const rng = createSeededRng(42);
        augTrain = [
          ...train,
          ...minRows.slice(0, nAug).map((r) => ({ text: randomAdjacentSwap(r.text, rng), label: r.label })),
        ];
      }

      const vocab = buildTfidfVocab(augTrain.map((r) => r.text), labels, 260);
      setVocabState(vocab);

      const xTrain = tf.tensor2d(augTrain.map((r) => vectorizeText(r.text, vocab)));
      const yTrainArr = augTrain.map((r) => label2id.get(r.label) ?? 0);
      const yTrain = tf.oneHot(tf.tensor1d(yTrainArr, 'int32'), numClasses);
      const xVal = tf.tensor2d(val.map((r) => vectorizeText(r.text, vocab)));
      const yVal = tf.oneHot(tf.tensor1d(val.map((r) => label2id.get(r.label) ?? 0), 'int32'), numClasses);
      const xTest = tf.tensor2d(test.map((r) => vectorizeText(r.text, vocab)));
      const yTestArr = test.map((r) => label2id.get(r.label) ?? 0);

      const weightsArr = computeClassWeights(yTrainArr, numClasses);
      const classWeightObj: Record<number, number> = {};
      weightsArr.forEach((w, i) => {
        classWeightObj[i] = w;
      });

      if (modelRef.current) modelRef.current.dispose();
      const model = tf.sequential({
        layers: [
          tf.layers.dense({
            inputShape: [vocab.tokens.length],
            units: 48,
            activation: 'relu',
            kernelRegularizer: tf.regularizers.l2({ l2: 0.005 }),
          }),
          tf.layers.dropout({ rate: 0.35 }),
          tf.layers.dense({ units: numClasses, activation: 'softmax' }),
        ],
      });
      model.compile({
        optimizer: tf.train.adam(learningRate),
        loss: 'categoricalCrossentropy',
        metrics: ['accuracy'],
      });

      const hist: EpochMetric[] = [];
      await model.fit(xTrain, yTrain, {
        epochs,
        batchSize: Math.min(16, Math.max(4, augTrain.length)),
        shuffle: true,
        validationData: [xVal, yVal],
        classWeight: useClassWeights ? classWeightObj : undefined,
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

      const predTensor = model.predict(xTest) as tf.Tensor;
      const predData = await predTensor.data();
      const yPred: number[] = [];
      const detailedRows: TextErrorRow[] = [];
      for (let i = 0; i < test.length; i++) {
        let bestIdx = 0;
        let bestProb = -1;
        for (let c = 0; c < numClasses; c++) {
          const p = predData[i * numClasses + c];
          if (p > bestProb) {
            bestProb = p;
            bestIdx = c;
          }
        }
        yPred.push(bestIdx);
        detailedRows.push({
          text: test[i].text,
          trueLabel: labels[yTestArr[i]],
          predLabel: labels[bestIdx],
          confidence: bestProb,
          correct: bestIdx === yTestArr[i],
        });
      }

      setEvaluation(buildEvaluationSummary(yTestArr, yPred, labels));
      setTestRows(detailedRows);
      modelRef.current = model;
      await runLivePrediction(model, vocab, sampleInput);

      xTrain.dispose();
      yTrain.dispose();
      xVal.dispose();
      yVal.dispose();
      xTest.dispose();
      predTensor.dispose();
    } catch (err) {
      setUploadError(err instanceof Error ? err.message : 'Proses training gagal.');
    } finally {
      setTraining(false);
    }
  };

  const visibleTestRows = errorFilter === 'wrong' ? testRows.filter((r) => !r.correct) : testRows;

  return (
    <div className="space-y-6">
      <div className="flex flex-col gap-4 rounded-xl border border-teal-200/80 bg-gradient-to-br from-teal-50 via-white to-emerald-50/80 p-5 sm:flex-row sm:items-center sm:justify-between dark:border-teal-500/30 dark:from-[#0E282A] dark:via-[#131C32] dark:to-[#102620]">
        <div>
          <p className="text-[11.5px] font-semibold text-teal-700 dark:text-teal-300">
            Task 2 · Sentiment NLP
          </p>
          <h1 className="mt-0.5 text-[24px] font-bold tracking-tight text-slate-900 dark:text-white">
            Text Classification Lab
          </h1>
          <p className="mt-1 text-[13.5px] text-slate-600 dark:text-slate-300">
            Klasifikasi sentiment ulasan dengan TF.js Neural Network.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2 shrink-0">
          <button
            type="button"
            onClick={() => fileRef.current?.click()}
            className="inline-flex items-center gap-1.5 rounded-lg border border-teal-200 bg-white px-3 py-2 text-[12.5px] font-medium text-teal-800 hover:bg-teal-50 dark:border-teal-500/40 dark:bg-[#0E2226] dark:text-teal-200 dark:hover:bg-teal-950 whitespace-nowrap"
          >
            <Upload className="h-3.5 w-3.5" />
            Upload teks.csv
          </button>
          <input
            ref={fileRef}
            type="file"
            accept=".csv,text/csv"
            className="hidden"
            onChange={(e) => handleUploadCSV(e.target.files?.[0])}
          />
          <div className="inline-flex rounded-lg border border-teal-200/80 bg-white/80 p-1 dark:border-teal-500/30 dark:bg-[#0B1325]/80">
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
                    ? 'bg-teal-700 text-white shadow-sm dark:bg-teal-500 dark:text-slate-950'
                    : 'text-slate-600 hover:text-teal-800 dark:text-slate-300 dark:hover:text-teal-200'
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
                  1. Sebaran kelas dataset
                </h2>
                <span className="font-mono text-[12px] tabular-nums text-teal-700 dark:text-teal-300">
                  {sourceName} · {eda.total} baris
                </span>
              </div>
              <DistributionBarChart data={eda.dist} height={190} />
            </div>

            <div className="rounded-xl border border-slate-200/90 bg-white p-6 space-y-4 lg:col-span-5 dark:border-slate-700/60 dark:bg-[#131C32]">
              <h2 className="text-[15px] font-semibold text-slate-900 dark:text-white">
                2. Pengaturan training
              </h2>

              <div className="space-y-3 text-[13px]">
                <label className="flex items-center justify-between gap-2 text-slate-700 dark:text-slate-300">
                  <span>Swap augmentation</span>
                  <input
                    type="checkbox"
                    checked={useAug}
                    onChange={(e) => setUseAug(e.target.checked)}
                    className="h-4 w-4 accent-teal-600"
                  />
                </label>

                <label className="block text-[12.5px] text-slate-700 dark:text-slate-300">
                  <span className="flex justify-between">
                    <span>Fraksi augmentasi</span>
                    <span className="font-mono tabular-nums">{Math.round(augFraction * 100)}%</span>
                  </span>
                  <input
                    type="range"
                    min={0.1}
                    max={0.6}
                    step={0.05}
                    disabled={!useAug}
                    value={augFraction}
                    onChange={(e) => setAugFraction(Number(e.target.value))}
                    className="mt-1 w-full accent-teal-600 disabled:opacity-40"
                  />
                </label>

                <label className="flex items-center justify-between gap-2 text-slate-700 dark:text-slate-300">
                  <span>Balanced class weights</span>
                  <input
                    type="checkbox"
                    checked={useClassWeights}
                    onChange={(e) => setUseClassWeights(e.target.checked)}
                    className="h-4 w-4 accent-teal-600"
                  />
                </label>

                <div className="grid grid-cols-2 gap-3 pt-1">
                  <label className="block text-[12px] text-slate-600 dark:text-slate-400">
                    Epochs
                    <input
                      type="number"
                      min={5}
                      max={40}
                      value={epochs}
                      onChange={(e) => setEpochs(Math.max(5, Math.min(40, Number(e.target.value))))}
                      className="mt-1 w-full rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 font-mono text-[13px] text-slate-900 dark:border-slate-700 dark:bg-[#0B1325] dark:text-slate-100"
                    />
                  </label>
                  <label className="block text-[12px] text-slate-600 dark:text-slate-400">
                    Learning rate
                    <select
                      value={learningRate}
                      onChange={(e) => setLearningRate(Number(e.target.value))}
                      className="mt-1 w-full rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 font-mono text-[13px] text-slate-900 dark:border-slate-700 dark:bg-[#0B1325] dark:text-slate-100"
                    >
                      <option value={0.005}>0.005</option>
                      <option value={0.015}>0.015</option>
                      <option value={0.03}>0.030</option>
                    </select>
                  </label>
                </div>
              </div>

              <button
                type="button"
                onClick={trainModel}
                disabled={training}
                className="flex w-full items-center justify-center gap-2 rounded-lg bg-teal-700 px-4 py-2.5 text-[13.5px] font-semibold text-white shadow-sm hover:bg-teal-800 disabled:opacity-60 dark:bg-teal-500 dark:text-slate-950 dark:hover:bg-teal-400"
              >
                <Play className="h-4 w-4" />
                {training ? 'Melatih model…' : 'Latih Model Sentiment'}
              </button>
            </div>
          </div>

          {/* Uji Review Langsung */}
          <div className="rounded-xl border border-slate-200/90 bg-white p-6 space-y-4 dark:border-slate-700/60 dark:bg-[#131C32]">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h2 className="text-[15px] font-semibold text-slate-900 dark:text-white">
                3. Uji teks ulasan secara langsung
              </h2>
              <button
                type="button"
                onClick={() => setSwapSeed((s) => s + 1)}
                className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 px-2.5 py-1.5 text-[12px] font-medium text-slate-700 hover:bg-slate-50 dark:border-slate-700 dark:text-slate-200 dark:hover:bg-slate-800"
              >
                <RefreshCw className="h-3.5 w-3.5" />
                Acak swap
              </button>
            </div>

            <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
              <div className="space-y-2.5 lg:col-span-7">
                <textarea
                  rows={3}
                  value={sampleInput}
                  onChange={(e) => {
                    const next = e.target.value;
                    setSampleInput(next);
                    runLivePrediction(modelRef.current, vocabState, next);
                  }}
                  placeholder="Ketik ulasan produk di sini…"
                  className="w-full rounded-lg border border-slate-200 bg-white p-3 text-[13.5px] text-slate-900 focus:border-teal-600 focus:outline-none dark:border-slate-700 dark:bg-[#0B1325] dark:text-slate-100 dark:focus:border-teal-400"
                />
                <p className="text-[12px] text-slate-500 dark:text-slate-400">
                  Hasil <span className="font-mono">random_adjacent_swap</span>:{' '}
                  <span className="font-mono text-slate-700 dark:text-slate-300">{swapPreview}</span>
                </p>
              </div>

              <div className="space-y-2.5 lg:col-span-5">
                {livePred.length === 0 ? (
                  <div className="flex h-full min-h-[104px] items-center justify-center rounded-lg border border-dashed border-slate-200 bg-slate-50/70 px-4 text-center text-[12.5px] text-slate-500 dark:border-slate-700 dark:bg-slate-800/40 dark:text-slate-400">
                    Latih model di atas untuk menguji ulasan.
                  </div>
                ) : (
                  livePred.map((p, idx) => (
                    <div key={p.label} className="space-y-1">
                      <div className="flex justify-between text-[13px]">
                        <span
                          className={`capitalize ${
                            idx === 0
                              ? 'font-semibold text-slate-900 dark:text-white'
                              : 'text-slate-600 dark:text-slate-400'
                          }`}
                        >
                          {p.label}
                        </span>
                        <span className="font-mono tabular-nums text-slate-700 dark:text-slate-300">
                          {formatPct(p.prob, 1)}
                        </span>
                      </div>
                      <div className="h-2.5 w-full overflow-hidden rounded-full bg-slate-100 dark:bg-slate-800">
                        <div
                          className={`h-full rounded-full ${
                            p.label === 'positive'
                              ? 'bg-emerald-600'
                              : p.label === 'negative'
                              ? 'bg-rose-600'
                              : 'bg-amber-500'
                          }`}
                          style={{ width: `${Math.max(2, p.prob * 100)}%` }}
                        />
                      </div>
                    </div>
                  ))
                )}
              </div>
            </div>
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
                  <span className="font-mono text-[12px] tabular-nums text-teal-700 dark:text-teal-300">
                    {evaluation.correctSamples} / {evaluation.totalSamples} benar
                  </span>
                </div>
                <ClassificationReportTable evaluation={evaluation} />
              </div>
            </div>
          )}

          {testRows.length > 0 && (
            <div className="rounded-xl border border-slate-200/90 bg-white overflow-hidden dark:border-slate-700/60 dark:bg-[#131C32]">
              <div className="flex flex-wrap items-center justify-between gap-2 px-6 py-4 border-b border-slate-200 dark:border-slate-800">
                <h2 className="text-[15px] font-semibold text-slate-900 dark:text-white">
                  Hasil prediksi data test
                </h2>
                <div className="inline-flex rounded-lg bg-teal-50 p-0.5 text-[12px] dark:bg-teal-950/50">
                  <button
                    type="button"
                    onClick={() => setErrorFilter('all')}
                    className={`rounded-md px-2.5 py-1 font-medium ${
                      errorFilter === 'all'
                        ? 'bg-teal-700 text-white shadow-sm dark:bg-teal-500 dark:text-slate-950'
                        : 'text-teal-900 dark:text-teal-200/80'
                    }`}
                  >
                    Semua ({testRows.length})
                  </button>
                  <button
                    type="button"
                    onClick={() => setErrorFilter('wrong')}
                    className={`rounded-md px-2.5 py-1 font-medium ${
                      errorFilter === 'wrong'
                        ? 'bg-rose-600 text-white shadow-sm dark:bg-rose-500'
                        : 'text-teal-900 dark:text-teal-200/80'
                    }`}
                  >
                    Salah ({testRows.filter((r) => !r.correct).length})
                  </button>
                </div>
              </div>
              <div className="overflow-x-auto">
                <table className="w-full text-left border-collapse text-[13px]">
                  <thead>
                    <tr className="bg-slate-50 border-b border-slate-200 text-[11.5px] font-semibold text-slate-600 dark:bg-slate-800/70 dark:border-slate-700 dark:text-slate-400">
                      <th className="py-2.5 px-6">Cleaned review</th>
                      <th className="py-2.5 px-3">Asli</th>
                      <th className="py-2.5 px-3">Prediksi</th>
                      <th className="py-2.5 px-3 text-right">Conf</th>
                      <th className="py-2.5 px-6 text-right">Hasil</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
                    {visibleTestRows.length === 0 ? (
                      <tr>
                        <td colSpan={5} className="py-6 text-center text-slate-500 dark:text-slate-400">
                          Tidak ada kesalahan prediksi pada test split ini.
                        </td>
                      </tr>
                    ) : (
                      visibleTestRows.slice(0, 20).map((r, i) => (
                        <tr key={`${i}-${r.text.slice(0, 12)}`} className="hover:bg-slate-50/70 dark:hover:bg-slate-800/40">
                          <td className="py-2.5 px-6 max-w-md truncate text-slate-800 dark:text-slate-200" title={r.text}>
                            {r.text}
                          </td>
                          <td className="py-2.5 px-3 capitalize text-slate-600 dark:text-slate-400">{r.trueLabel}</td>
                          <td className="py-2.5 px-3 capitalize font-medium text-slate-900 dark:text-white">{r.predLabel}</td>
                          <td className="py-2.5 px-3 text-right font-mono tabular-nums text-slate-600 dark:text-slate-400">
                            {formatNum(r.confidence, 3)}
                          </td>
                          <td
                            className={`py-2.5 px-6 text-right font-semibold ${
                              r.correct ? 'text-emerald-700 dark:text-emerald-400' : 'text-rose-700 dark:text-rose-400'
                            }`}
                          >
                            {r.correct ? 'BENAR' : 'SALAH'}
                          </td>
                        </tr>
                      ))
                    )}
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
