import { useEffect, useMemo, useRef, useState } from 'react';
import * as tf from '@tensorflow/tfjs';
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { Play, Upload } from 'lucide-react';
import { useTheme } from '../context/ThemeContext';
import { IRIS_DATASET, WINE_DATASET } from '../data/sampleDatasets';
import type { BenchmarkResult, BonusDataset, EpochMetric } from '../types/ml';
import {
  buildEvaluationSummary,
  formatNum,
  formatPct,
  parseCSV,
  stratifiedSplit,
} from '../utils/metrics';
import { ConfusionMatrixGrid } from './MetricCharts';

const CLASS_COLORS = ['#2563EB', '#0D9488', '#F59E0B', '#E11D48', '#7C3AED'];
const MODEL_LINE_COLORS: Record<string, { light: string; dark: string }> = {
  linear: { light: '#D97706', dark: '#FBBF24' },
  mlp: { light: '#2563EB', dark: '#60A5FA' },
  resnet: { light: '#0D9488', dark: '#2DD4BF' },
};

interface Scaler {
  means: number[];
  stds: number[];
}

function fitScaler(features: number[][]): Scaler {
  const dims = features[0]?.length ?? 0;
  const means: number[] = [];
  const stds: number[] = [];
  for (let d = 0; d < dims; d++) {
    const col = features.map((f) => f[d]);
    const mean = col.reduce((a, b) => a + b, 0) / Math.max(1, col.length);
    const std = Math.sqrt(
      col.reduce((a, b) => a + (b - mean) ** 2, 0) / Math.max(1, col.length)
    );
    means.push(mean);
    stds.push(std || 1);
  }
  return { means, stds };
}

function applyScaler(features: number[], scaler: Scaler): number[] {
  return features.map((v, i) => (v - scaler.means[i]) / scaler.stds[i]);
}

export function BonusLabView() {
  const { isDark } = useTheme();
  const fileRef = useRef<HTMLInputElement | null>(null);
  const boundaryCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const modelsRef = useRef<Map<string, tf.LayersModel>>(new Map());

  const [dataset, setDataset] = useState<BonusDataset>(IRIS_DATASET);
  const [xFeatureIdx, setXFeatureIdx] = useState(2);
  const [yFeatureIdx, setYFeatureIdx] = useState(3);
  const [epochs, setEpochs] = useState(35);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const [results, setResults] = useState<BenchmarkResult[]>([]);
  const [selectedModelId, setSelectedModelId] = useState<string>('resnet');
  const [scalerState, setScalerState] = useState<Scaler | null>(null);

  useEffect(() => {
    return () => {
      modelsRef.current.forEach((m) => m.dispose());
      modelsRef.current.clear();
    };
  }, []);

  const switchDataset = (next: BonusDataset) => {
    setDataset(next);
    setResults([]);
    setError(null);
    setScalerState(null);
    modelsRef.current.forEach((m) => m.dispose());
    modelsRef.current.clear();
    if (next.id === 'iris') {
      setXFeatureIdx(2);
      setYFeatureIdx(3);
    } else if (next.id === 'wine') {
      setXFeatureIdx(0);
      setYFeatureIdx(3);
    } else {
      setXFeatureIdx(0);
      setYFeatureIdx(Math.min(1, next.featureNames.length - 1));
    }
  };

  const handleUploadCSV = async (file: File | undefined) => {
    if (!file) return;
    setError(null);
    try {
      const parsed = parseCSV(await file.text());
      if (parsed.headers.length < 3 || parsed.rows.length < 15) {
        setError('CSV kustom membutuhkan minimal 2 fitur numerik, 1 label (kolom terakhir), dan 15 baris.');
        return;
      }
      const featureNames = parsed.headers.slice(0, -1);
      const labelCol = parsed.headers[parsed.headers.length - 1];
      const validRows = parsed.rows
        .map((r) => ({
          features: featureNames.map((fn) => Number(r[fn])),
          label: String(r[labelCol] ?? '').trim(),
        }))
        .filter((r) => r.label && r.features.every((v) => Number.isFinite(v)))
        .slice(0, 600);
      const classNames = Array.from(new Set(validRows.map((r) => r.label))).sort();
      if (validRows.length < 15 || classNames.length < 2) {
        setError('Pastikan seluruh fitur berupa angka dan ada minimal 2 kelas.');
        return;
      }
      switchDataset({
        id: 'custom',
        name: file.name.replace(/\.csv$/i, ''),
        description: `Dataset unggahan (${validRows.length} baris, ${featureNames.length} fitur).`,
        featureNames,
        classNames,
        rows: validRows,
      });
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Gagal membaca CSV.');
    }
  };

  const buildArchitecture = (id: string, numFeatures: number, numClasses: number): tf.LayersModel => {
    if (id === 'linear') {
      return tf.sequential({
        layers: [tf.layers.dense({ inputShape: [numFeatures], units: numClasses, activation: 'softmax' })],
      });
    }
    if (id === 'mlp') {
      return tf.sequential({
        layers: [
          tf.layers.dense({ inputShape: [numFeatures], units: 32, activation: 'relu' }),
          tf.layers.dropout({ rate: 0.15 }),
          tf.layers.dense({ units: 16, activation: 'relu' }),
          tf.layers.dense({ units: numClasses, activation: 'softmax' }),
        ],
      });
    }
    const inp = tf.input({ shape: [numFeatures] });
    const h = tf.layers.dense({ units: 32, activation: 'elu' }).apply(inp) as tf.SymbolicTensor;
    let block = tf.layers.dense({ units: 32, activation: 'elu' }).apply(h) as tf.SymbolicTensor;
    block = tf.layers.dense({ units: 32 }).apply(block) as tf.SymbolicTensor;
    const sum = tf.layers.add().apply([h, block]) as tf.SymbolicTensor;
    const act = tf.layers.activation({ activation: 'elu' }).apply(sum) as tf.SymbolicTensor;
    const out = tf.layers.dense({ units: numClasses, activation: 'softmax' }).apply(act) as tf.SymbolicTensor;
    return tf.model({ inputs: inp, outputs: out });
  };

  const runBenchmark = async () => {
    setRunning(true);
    setError(null);
    setResults([]);
    modelsRef.current.forEach((m) => m.dispose());
    modelsRef.current.clear();

    try {
      await tf.ready();
      const { train, val, test } = stratifiedSplit(dataset.rows, (r) => r.label, 0.7, 0.15, 42);
      const numClasses = dataset.classNames.length;
      const numFeatures = dataset.featureNames.length;
      const label2id = new Map(dataset.classNames.map((l, i) => [l, i]));

      const scaler = fitScaler(train.map((r) => r.features));
      setScalerState(scaler);

      const xTrainT = tf.tensor2d(train.map((r) => applyScaler(r.features, scaler)));
      const yTrainT = tf.oneHot(tf.tensor1d(train.map((r) => label2id.get(r.label) ?? 0), 'int32'), numClasses);
      const xValT = tf.tensor2d(val.map((r) => applyScaler(r.features, scaler)));
      const yValT = tf.oneHot(tf.tensor1d(val.map((r) => label2id.get(r.label) ?? 0), 'int32'), numClasses);
      const xTestT = tf.tensor2d(test.map((r) => applyScaler(r.features, scaler)));
      const yTestArr = test.map((r) => label2id.get(r.label) ?? 0);

      const specs = [
        { id: 'linear', name: 'Linear Softmax', architecture: 'Dense(K, softmax)', lr: 0.05 },
        { id: 'mlp', name: 'Deep Dense MLP', architecture: '32 → Dropout → 16 → K', lr: 0.02 },
        { id: 'resnet', name: 'Residual ELUNet', architecture: '32 + Skip[32→32] → K', lr: 0.02 },
      ];

      const collected: BenchmarkResult[] = [];
      for (const s of specs) {
        const model = buildArchitecture(s.id, numFeatures, numClasses);
        model.compile({
          optimizer: tf.train.adam(s.lr),
          loss: 'categoricalCrossentropy',
          metrics: ['accuracy'],
        });

        const hist: EpochMetric[] = [];
        const t0 = performance.now();
        await model.fit(xTrainT, yTrainT, {
          epochs,
          batchSize: Math.min(16, Math.max(4, train.length)),
          shuffle: true,
          validationData: [xValT, yValT],
          callbacks: {
            onEpochEnd: (ep, logs) => {
              hist.push({
                epoch: ep + 1,
                loss: Number(logs?.loss ?? 0),
                acc: Number(logs?.acc ?? 0),
                valLoss: Number(logs?.val_loss ?? 0),
                valAcc: Number(logs?.val_acc ?? 0),
              });
            },
          },
        });
        const trainTimeMs = performance.now() - t0;

        const predTensor = model.predict(xTestT) as tf.Tensor;
        const predData = await predTensor.data();
        const yPred: number[] = [];
        for (let i = 0; i < test.length; i++) {
          let best = 0;
          let bestP = -1;
          for (let c = 0; c < numClasses; c++) {
            const p = predData[i * numClasses + c];
            if (p > bestP) {
              bestP = p;
              best = c;
            }
          }
          yPred.push(best);
        }
        predTensor.dispose();

        modelsRef.current.set(s.id, model);
        collected.push({
          id: s.id,
          name: s.name,
          architecture: s.architecture,
          params: model.countParams(),
          trainTimeMs,
          history: hist,
          evaluation: buildEvaluationSummary(yTestArr, yPred, dataset.classNames),
          finalLoss: hist[hist.length - 1]?.valLoss ?? 0,
        });
        setResults([...collected]);
      }

      xTrainT.dispose();
      yTrainT.dispose();
      xValT.dispose();
      yValT.dispose();
      xTestT.dispose();

      const winner = [...collected].sort(
        (a, b) =>
          b.evaluation.accuracy - a.evaluation.accuracy ||
          b.evaluation.macroF1 - a.evaluation.macroF1
      )[0];
      if (winner) setSelectedModelId(winner.id);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Benchmark gagal dijalankan.');
    } finally {
      setRunning(false);
    }
  };

  useEffect(() => {
    const canvas = boundaryCanvasRef.current;
    const model = modelsRef.current.get(selectedModelId);
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const w = canvas.width;
    const h = canvas.height;
    const bgHex = isDark ? '#0E172B' : '#F8FAFC';
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = bgHex;
    ctx.fillRect(0, 0, w, h);

    const xVals = dataset.rows.map((r) => r.features[xFeatureIdx] ?? 0);
    const yVals = dataset.rows.map((r) => r.features[yFeatureIdx] ?? 0);
    const minX = Math.min(...xVals);
    const maxX = Math.max(...xVals);
    const minY = Math.min(...yVals);
    const maxY = Math.max(...yVals);
    const loX = minX - ((maxX - minX) * 0.1 || 0.5);
    const hiX = maxX + ((maxX - minX) * 0.1 || 0.5);
    const loY = minY - ((maxY - minY) * 0.1 || 0.5);
    const hiY = maxY + ((maxY - minY) * 0.1 || 0.5);

    const drawPoints = () => {
      dataset.rows.forEach((r) => {
        const px = ((r.features[xFeatureIdx] - loX) / (hiX - loX)) * w;
        const py = h - ((r.features[yFeatureIdx] - loY) / (hiY - loY)) * h;
        const clsIdx = dataset.classNames.indexOf(r.label);
        ctx.beginPath();
        ctx.arc(px, py, 4.5, 0, Math.PI * 2);
        ctx.fillStyle = CLASS_COLORS[clsIdx % CLASS_COLORS.length];
        ctx.fill();
        ctx.lineWidth = 1.5;
        ctx.strokeStyle = isDark ? '#0F172A' : '#FFFFFF';
        ctx.stroke();
      });
    };

    if (!model || !scalerState) {
      drawPoints();
      return;
    }

    const gridRes = 42;
    const cellW = w / gridRes;
    const cellH = h / gridRes;
    const mesh: number[][] = [];
    for (let gy = 0; gy < gridRes; gy++) {
      const yData = loY + ((gridRes - 1 - gy + 0.5) / gridRes) * (hiY - loY);
      for (let gx = 0; gx < gridRes; gx++) {
        const xData = loX + ((gx + 0.5) / gridRes) * (hiX - loX);
        const raw = [...scalerState.means];
        raw[xFeatureIdx] = xData;
        raw[yFeatureIdx] = yData;
        mesh.push(applyScaler(raw, scalerState).slice(0, dataset.featureNames.length));
      }
    }

    const meshT = tf.tensor2d(mesh);
    const predT = model.predict(meshT) as tf.Tensor;
    predT.argMax(1).data().then((classes) => {
      ctx.fillStyle = bgHex;
      ctx.fillRect(0, 0, w, h);
      const alpha = isDark ? '44' : '2E';
      for (let gy = 0; gy < gridRes; gy++) {
        for (let gx = 0; gx < gridRes; gx++) {
          const cls = classes[gy * gridRes + gx];
          ctx.fillStyle = CLASS_COLORS[cls % CLASS_COLORS.length] + alpha;
          ctx.fillRect(gx * cellW, gy * cellH, cellW + 0.5, cellH + 0.5);
        }
      }
      drawPoints();
      meshT.dispose();
      predT.dispose();
    });
  }, [dataset, xFeatureIdx, yFeatureIdx, selectedModelId, results, scalerState, isDark]);

  const overlayChartData = useMemo(() => {
    if (results.length === 0) return [];
    const maxEp = Math.max(...results.map((r) => r.history.length));
    return Array.from({ length: maxEp }, (_, idx) => {
      const pt: Record<string, number> = { epoch: idx + 1 };
      results.forEach((r) => {
        if (r.history[idx]) pt[r.id] = r.history[idx].valAcc;
      });
      return pt;
    });
  }, [results]);

  const activeResult = results.find((r) => r.id === selectedModelId) ?? results[0] ?? null;
  const gridColor = isDark ? '#24324E' : '#E2E8F0';
  const tickColor = isDark ? '#A5B4CF' : '#475569';
  const axisColor = isDark ? '#33466A' : '#CBD5E1';

  return (
    <div className="space-y-6">
      <div className="flex flex-col gap-4 rounded-xl border border-rose-200/80 bg-gradient-to-br from-rose-50 via-white to-orange-50/70 p-5 sm:flex-row sm:items-center sm:justify-between dark:border-rose-500/30 dark:from-[#2D1626] dark:via-[#131C32] dark:to-[#1E1A36]">
        <div>
          <p className="text-[11.5px] font-semibold text-rose-700 dark:text-rose-300">
            Bonus · Eksperimen Multi-Model
          </p>
          <h1 className="mt-0.5 text-[24px] font-bold tracking-tight text-slate-900 dark:text-white">
            Bonus Benchmark Lab
          </h1>
          <p className="mt-1 text-[13.5px] text-slate-600 dark:text-slate-300">
            Bandingkan 3 arsitektur TensorFlow.js pada dataset Iris, Wine, atau CSV Anda.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2 shrink-0">
          <div className="inline-flex rounded-lg border border-rose-200/80 bg-white/80 p-1 dark:border-rose-500/30 dark:bg-[#0B1325]/80">
            {[IRIS_DATASET, WINE_DATASET].map((ds) => (
              <button
                key={ds.id}
                type="button"
                onClick={() => switchDataset(ds)}
                className={`rounded-md px-3 py-1 text-[12.5px] font-medium whitespace-nowrap ${
                  dataset.id === ds.id
                    ? 'bg-rose-600 text-white shadow-sm dark:bg-rose-500'
                    : 'text-slate-600 hover:text-rose-800 dark:text-slate-300 dark:hover:text-rose-200'
                }`}
              >
                {ds.id === 'iris' ? 'Iris' : 'Wine'}
              </button>
            ))}
          </div>
          <button
            type="button"
            onClick={() => fileRef.current?.click()}
            className="inline-flex items-center gap-1.5 rounded-lg border border-rose-200 bg-white px-3 py-2 text-[12.5px] font-medium text-rose-800 hover:bg-rose-50 dark:border-rose-500/40 dark:bg-[#241625] dark:text-rose-200 dark:hover:bg-rose-950 whitespace-nowrap"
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
        </div>
      </div>

      {error && (
        <div className="rounded-lg border border-rose-200 bg-rose-50 px-4 py-3 text-[13px] text-rose-800 dark:border-rose-900/70 dark:bg-rose-950/50 dark:text-rose-200">
          {error}
        </div>
      )}

      <div className="flex flex-col gap-4 rounded-xl border border-slate-200/90 bg-white p-5 sm:flex-row sm:items-center sm:justify-between dark:border-slate-700/60 dark:bg-[#131C32]">
        <div>
          <h2 className="text-[15px] font-semibold text-slate-900 dark:text-white">{dataset.name}</h2>
          <p className="mt-0.5 text-[12.5px] text-slate-500 dark:text-slate-400">{dataset.description}</p>
        </div>
        <div className="flex flex-wrap items-center gap-3">
          <label className="flex items-center gap-2 text-[12.5px] text-slate-600 dark:text-slate-400">
            Epochs
            <input
              type="number"
              min={10}
              max={80}
              value={epochs}
              onChange={(e) => setEpochs(Math.max(10, Math.min(80, Number(e.target.value))))}
              className="w-16 rounded-lg border border-slate-200 bg-white px-2 py-1.5 font-mono text-[13px] text-slate-900 dark:border-slate-700 dark:bg-[#0B1325] dark:text-slate-100"
            />
          </label>
          <button
            type="button"
            onClick={runBenchmark}
            disabled={running}
            className="inline-flex items-center gap-2 rounded-lg bg-rose-600 px-4 py-2.5 text-[13.5px] font-semibold text-white shadow-sm hover:bg-rose-700 disabled:opacity-60 dark:bg-rose-500 dark:hover:bg-rose-400 whitespace-nowrap"
          >
            <Play className="h-4 w-4" />
            {running ? 'Melatih 3 model…' : 'Jalankan Benchmark'}
          </button>
        </div>
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <div className="rounded-xl border border-slate-200/90 bg-white p-6 space-y-4 lg:col-span-6 dark:border-slate-700/60 dark:bg-[#131C32]">
          <div>
            <h2 className="text-[15px] font-semibold text-slate-900 dark:text-white">
              Decision boundary 2D
            </h2>
            <p className="text-[12px] text-slate-500 dark:text-slate-400">
              {activeResult
                ? `Wilayah prediksi dari ${activeResult.name}`
                : 'Jalankan benchmark untuk melihat wilayah prediksi model'}
            </p>
          </div>

          <canvas
            ref={boundaryCanvasRef}
            width={420}
            height={300}
            className="w-full h-auto rounded-lg border border-slate-200 dark:border-slate-700"
          />

          <div className="grid grid-cols-1 gap-3 sm:grid-cols-3 text-[12px]">
            <label className="block text-slate-600 dark:text-slate-400">
              Sumbu X
              <select
                value={xFeatureIdx}
                onChange={(e) => setXFeatureIdx(Number(e.target.value))}
                className="mt-1 w-full rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-slate-900 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-100"
              >
                {dataset.featureNames.map((fn, i) => (
                  <option key={fn} value={i}>
                    {fn}
                  </option>
                ))}
              </select>
            </label>
            <label className="block text-slate-600 dark:text-slate-400">
              Sumbu Y
              <select
                value={yFeatureIdx}
                onChange={(e) => setYFeatureIdx(Number(e.target.value))}
                className="mt-1 w-full rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-slate-900 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-100"
              >
                {dataset.featureNames.map((fn, i) => (
                  <option key={fn} value={i}>
                    {fn}
                  </option>
                ))}
              </select>
            </label>
            <label className="block text-slate-600 dark:text-slate-400">
              Model
              <select
                value={selectedModelId}
                onChange={(e) => setSelectedModelId(e.target.value)}
                disabled={results.length === 0}
                className="mt-1 w-full rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-slate-900 disabled:opacity-50 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-100"
              >
                {results.length === 0 ? (
                  <option>Belum dilatih</option>
                ) : (
                  results.map((r) => (
                    <option key={r.id} value={r.id}>
                      {r.name}
                    </option>
                  ))
                )}
              </select>
            </label>
          </div>

          <div className="flex flex-wrap items-center gap-4 pt-1 text-[12px] text-slate-600 dark:text-slate-400">
            {dataset.classNames.map((cn, idx) => (
              <span key={cn} className="inline-flex items-center gap-1.5">
                <span
                  className="inline-block h-2.5 w-2.5 rounded-full"
                  style={{ backgroundColor: CLASS_COLORS[idx % CLASS_COLORS.length] }}
                />
                {cn}
              </span>
            ))}
          </div>
        </div>

        <div className="space-y-6 lg:col-span-6">
          <div className="rounded-xl border border-slate-200/90 bg-white p-6 space-y-3 dark:border-slate-700/60 dark:bg-[#131C32]">
            <h2 className="text-[15px] font-semibold text-slate-900 dark:text-white">
              Perbandingan validation accuracy
            </h2>
            {overlayChartData.length === 0 ? (
              <div className="flex h-[220px] items-center justify-center rounded-lg border border-dashed border-rose-200/80 bg-rose-50/40 px-4 text-center text-[13px] text-slate-500 dark:border-rose-500/30 dark:bg-rose-950/20 dark:text-slate-400">
                Jalankan benchmark untuk melihat kurva perbandingan 3 model.
              </div>
            ) : (
              <div className="h-[220px] w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={overlayChartData} margin={{ top: 8, right: 12, left: -12, bottom: 0 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke={gridColor} />
                    <XAxis dataKey="epoch" tick={{ fontSize: 11, fill: tickColor }} stroke={axisColor} />
                    <YAxis
                      domain={[0, 1]}
                      tickFormatter={(v) => `${Math.round(v * 100)}%`}
                      tick={{ fontSize: 11, fill: tickColor }}
                      stroke={axisColor}
                    />
                    <Tooltip
                      formatter={(value) => formatPct(typeof value === 'number' ? value : Number(value ?? 0), 2)}
                      contentStyle={{
                        fontSize: 12,
                        borderRadius: 8,
                        backgroundColor: isDark ? '#131C32' : '#FFFFFF',
                        border: `1px solid ${isDark ? '#33466A' : '#CBD5E1'}`,
                        color: isDark ? '#F1F5F9' : '#0F172A',
                      }}
                    />
                    <Legend wrapperStyle={{ fontSize: 12, color: tickColor }} />
                    {results.map((r) => {
                      const c = MODEL_LINE_COLORS[r.id];
                      return (
                        <Line
                          key={r.id}
                          type="monotone"
                          dataKey={r.id}
                          name={r.name}
                          stroke={c ? (isDark ? c.dark : c.light) : '#E11D48'}
                          strokeWidth={2.25}
                          dot={false}
                          isAnimationActive={false}
                        />
                      );
                    })}
                  </LineChart>
                </ResponsiveContainer>
              </div>
            )}
          </div>

          {activeResult && (
            <div className="rounded-xl border border-slate-200/90 bg-white p-6 space-y-3 dark:border-slate-700/60 dark:bg-[#131C32]">
              <div className="flex items-baseline justify-between">
                <h2 className="text-[15px] font-semibold text-slate-900 dark:text-white">
                  Confusion Matrix · {activeResult.name}
                </h2>
                <span className="font-mono text-[12px] tabular-nums text-rose-700 dark:text-rose-300">
                  {formatPct(activeResult.evaluation.accuracy, 1)}
                </span>
              </div>
              <ConfusionMatrixGrid evaluation={activeResult.evaluation} />
            </div>
          )}
        </div>
      </div>

      <div className="rounded-xl border border-slate-200/90 bg-white overflow-hidden dark:border-slate-700/60 dark:bg-[#131C32]">
        <div className="px-6 py-4 border-b border-slate-200 dark:border-slate-800">
          <h2 className="text-[15px] font-semibold text-slate-900 dark:text-white">
            Leaderboard model
          </h2>
          <p className="text-[12px] text-slate-500 dark:text-slate-400">
            Klik baris untuk menampilkan decision boundary model tersebut
          </p>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse text-[13px]">
            <thead>
              <tr className="bg-slate-50 border-b border-slate-200 text-[11.5px] font-semibold text-slate-600 dark:bg-slate-800/70 dark:border-slate-700 dark:text-slate-400">
                <th className="py-3 px-6">Model</th>
                <th className="py-3 px-4">Arsitektur</th>
                <th className="py-3 px-3 text-right">Params</th>
                <th className="py-3 px-3 text-right">Test Acc</th>
                <th className="py-3 px-3 text-right">Macro F1</th>
                <th className="py-3 px-3 text-right">Val Loss</th>
                <th className="py-3 px-6 text-right">Waktu</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 dark:divide-slate-800 tabular-nums">
              {results.length === 0 ? (
                <tr>
                  <td colSpan={7} className="py-8 text-center text-slate-500 dark:text-slate-400">
                    Belum ada hasil. Klik “Jalankan Benchmark” di atas.
                  </td>
                </tr>
              ) : (
                results.map((r) => {
                  const active = r.id === selectedModelId;
                  return (
                    <tr
                      key={r.id}
                      onClick={() => setSelectedModelId(r.id)}
                      className={`cursor-pointer transition-colors ${
                        active
                          ? 'bg-rose-50/80 dark:bg-rose-950/40'
                          : 'hover:bg-slate-50/70 dark:hover:bg-slate-800/40'
                      }`}
                    >
                      <td className="py-3 px-6 font-semibold text-slate-900 dark:text-white">{r.name}</td>
                      <td className="py-3 px-4 font-mono text-[12px] text-slate-600 dark:text-slate-400">
                        {r.architecture}
                      </td>
                      <td className="py-3 px-3 text-right font-mono text-slate-700 dark:text-slate-300">
                        {r.params}
                      </td>
                      <td className="py-3 px-3 text-right font-mono font-semibold text-rose-700 dark:text-rose-300">
                        {formatPct(r.evaluation.accuracy, 1)}
                      </td>
                      <td className="py-3 px-3 text-right font-mono text-slate-800 dark:text-slate-200">
                        {formatNum(r.evaluation.macroF1, 4)}
                      </td>
                      <td className="py-3 px-3 text-right font-mono text-slate-600 dark:text-slate-400">
                        {formatNum(r.finalLoss, 4)}
                      </td>
                      <td className="py-3 px-6 text-right font-mono text-slate-600 dark:text-slate-400">
                        {r.trainTimeMs.toFixed(0)} ms
                      </td>
                    </tr>
                  );
                })
              )}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
