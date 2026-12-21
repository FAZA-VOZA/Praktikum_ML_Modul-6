import { useEffect, useRef, useState } from 'react';
import * as tf from '@tensorflow/tfjs';
import * as mobilenet from '@tensorflow-models/mobilenet';
import { Camera, Eraser, FolderUp, Play, Plus, RefreshCw, Trash2, Upload } from 'lucide-react';
import { MODULE5_SPECS } from '../data/module5Specs';
import type { EpochMetric, EvaluationSummary } from '../types/ml';
import { buildEvaluationSummary, formatNum, formatPct, stratifiedSplit } from '../utils/metrics';
import { ConfusionMatrixGrid, TrainingCurves } from './MetricCharts';

interface Prediction {
  className: string;
  probability: number;
}

interface CustomSample {
  id: string;
  className: string;
  embedding: number[];
  thumbDataUrl: string;
}

type InputMode = 'upload' | 'sketch' | 'camera';

const VALID_EXTS = ['.jpg', '.jpeg', '.png', '.bmp', '.webp'];
const DEFAULT_RPS_CLASSES = ['Batu', 'Gunting', 'Kertas'];

function normalizeRpsLabel(raw: string): string {
  const s = raw.trim().toLowerCase();
  if (s === 'rock' || s === 'batu') return 'Batu';
  if (s === 'scissors' || s === 'scissor' || s === 'gunting') return 'Gunting';
  if (s === 'paper' || s === 'kertas') return 'Kertas';
  return raw.trim();
}

export function ImageLabView() {
  const spec = MODULE5_SPECS.find((s) => s.id === 'task1')!;

  const [inputMode, setInputMode] = useState<InputMode>('upload');
  const [modelLoading, setModelLoading] = useState(false);
  const [modelReady, setModelReady] = useState(false);
  const [modelError, setModelError] = useState<string | null>(null);
  const netRef = useRef<mobilenet.MobileNet | null>(null);

  const [imageUrl, setImageUrl] = useState<string | null>(null);
  const [imageMeta, setImageMeta] = useState<{ name: string; dims: string } | null>(null);
  const imgRef = useRef<HTMLImageElement | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const sketchRef = useRef<HTMLCanvasElement | null>(null);
  const drawingRef = useRef(false);
  const [brushColor, setBrushColor] = useState('#0F172A');

  const videoRef = useRef<HTMLVideoElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const [cameraActive, setCameraActive] = useState(false);
  const [cameraError, setCameraError] = useState<string | null>(null);

  const augCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const [augFlip, setAugFlip] = useState(true);
  const [augRotate, setAugRotate] = useState(0.08);
  const [augZoom, setAugZoom] = useState(0.15);
  const [augContrast, setAugContrast] = useState(0.1);
  const [augSeed, setAugSeed] = useState(1);

  const [predicting, setPredicting] = useState(false);
  const [predictions, setPredictions] = useState<Prediction[]>([]);
  const [inferenceMs, setInferenceMs] = useState<number | null>(null);

  const [customClasses, setCustomClasses] = useState<string[]>(DEFAULT_RPS_CLASSES);
  const [newClassName, setNewClassName] = useState('');
  const [samples, setSamples] = useState<CustomSample[]>([]);
  const [maxPerClass, setMaxPerClass] = useState(30);
  const [importProgress, setImportProgress] = useState<{ done: number; total: number; label: string } | null>(null);
  const [trainingHead, setTrainingHead] = useState(false);
  const [headHistory, setHeadHistory] = useState<EpochMetric[]>([]);
  const [headEval, setHeadEval] = useState<EvaluationSummary | null>(null);
  const [headPreds, setHeadPreds] = useState<Prediction[]>([]);
  const headModelRef = useRef<tf.LayersModel | null>(null);
  const folderInputRef = useRef<HTMLInputElement | null>(null);
  const classUploadRefs = useRef<Record<string, HTMLInputElement | null>>({});

  const [activeSubTab, setActiveSubTab] = useState<'inference' | 'transfer' | 'notebook'>('transfer');

  useEffect(() => {
    const c = sketchRef.current;
    if (!c) return;
    const ctx = c.getContext('2d');
    if (!ctx) return;
    drawStarterSketch(ctx, c.width, c.height);
  }, [inputMode]);

  useEffect(() => {
    return () => {
      if (streamRef.current) streamRef.current.getTracks().forEach((t) => t.stop());
      if (headModelRef.current) headModelRef.current.dispose();
    };
  }, []);

  const drawStarterSketch = (ctx: CanvasRenderingContext2D, w: number, h: number) => {
    ctx.save();
    ctx.fillStyle = '#FFFFFF';
    ctx.fillRect(0, 0, w, h);
    ctx.strokeStyle = '#1E293B';
    ctx.lineWidth = 5;
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    const cx = w / 2;
    const cy = h / 2;
    ctx.beginPath();
    ctx.arc(cx, cy, 78, 0, Math.PI * 2);
    ctx.fillStyle = '#F8FAFC';
    ctx.fill();
    ctx.stroke();
    for (let i = 0; i < 12; i++) {
      const ang = (i * Math.PI) / 6;
      ctx.beginPath();
      ctx.moveTo(cx + Math.cos(ang) * 64, cy + Math.sin(ang) * 64);
      ctx.lineTo(cx + Math.cos(ang) * 72, cy + Math.sin(ang) * 72);
      ctx.stroke();
    }
    ctx.lineWidth = 6;
    ctx.beginPath();
    ctx.moveTo(cx, cy);
    ctx.lineTo(cx, cy - 42);
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(cx, cy);
    ctx.lineTo(cx + 34, cy + 16);
    ctx.stroke();
    ctx.restore();
  };

  const ensureModel = async (): Promise<mobilenet.MobileNet | null> => {
    if (netRef.current) return netRef.current;
    setModelLoading(true);
    setModelError(null);
    try {
      await tf.ready();
      const loaded = await mobilenet.load({ version: 2, alpha: 1.0 });
      netRef.current = loaded;
      setModelReady(true);
      return loaded;
    } catch (err) {
      setModelError(
        err instanceof Error
          ? `Gagal memuat MobileNetV2: ${err.message}.`
          : 'Gagal memuat bobot MobileNetV2.'
      );
      return null;
    } finally {
      setModelLoading(false);
    }
  };

  const getActiveVisualSource = () => {
    if (inputMode === 'upload') {
      return imgRef.current && imgRef.current.complete && imgRef.current.naturalWidth > 0
        ? imgRef.current
        : null;
    }
    if (inputMode === 'sketch') return sketchRef.current;
    if (inputMode === 'camera' && cameraActive) return videoRef.current;
    return null;
  };

  const renderAugPreview = () => {
    const src = getActiveVisualSource();
    const out = augCanvasRef.current;
    if (!src || !out) return;
    const ctx = out.getContext('2d');
    if (!ctx) return;

    const size = 224;
    ctx.save();
    ctx.clearRect(0, 0, size, size);
    ctx.fillStyle = '#F8FAFC';
    ctx.fillRect(0, 0, size, size);
    const contrastPct = 100 + Math.sin(augSeed * 1.9) * augContrast * 100;
    ctx.filter = `contrast(${Math.max(60, Math.min(140, contrastPct)).toFixed(0)}%)`;
    ctx.translate(size / 2, size / 2);
    if (augFlip && augSeed % 2 === 1) ctx.scale(-1, 1);
    ctx.rotate(Math.sin(augSeed * 2.7) * augRotate * Math.PI);
    const zoom = 1 + Math.abs(Math.cos(augSeed * 1.3)) * augZoom;
    ctx.scale(zoom, zoom);
    ctx.drawImage(src, -size / 2, -size / 2, size, size);
    ctx.restore();
  };

  useEffect(() => {
    renderAugPreview();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [imageUrl, inputMode, augFlip, augRotate, augZoom, augContrast, augSeed, cameraActive]);

  const handleFileChange = (file: File | undefined) => {
    if (!file) return;
    const dot = file.name.lastIndexOf('.');
    const ext = dot >= 0 ? file.name.slice(dot).toLowerCase() : '';
    if (!VALID_EXTS.includes(ext)) {
      setModelError(`Ekstensi "${ext}" tidak didukung. Gunakan: ${VALID_EXTS.join(', ')}`);
      return;
    }
    setModelError(null);
    setPredictions([]);
    setHeadPreds([]);
    if (imageUrl) URL.revokeObjectURL(imageUrl);
    setImageUrl(URL.createObjectURL(file));
    setImageMeta({ name: file.name, dims: 'Memuat…' });
    setInputMode('upload');
  };

  const handleClassify = async () => {
    const src = getActiveVisualSource();
    if (!src) {
      setModelError('Pilih gambar, gunakan sketsa, atau aktifkan kamera terlebih dahulu.');
      return;
    }
    setPredicting(true);
    setModelError(null);
    try {
      const net = await ensureModel();
      if (!net) return;
      const t0 = performance.now();
      const preds = await net.classify(src, 5);
      setInferenceMs(performance.now() - t0);
      setPredictions(preds);

      if (headModelRef.current && customClasses.length >= 2) {
        const emb = net.infer(src, true) as tf.Tensor;
        const emb2d = emb.shape.length === 1 ? emb.expandDims(0) : emb;
        const probTensor = headModelRef.current.predict(emb2d) as tf.Tensor;
        const probs = await probTensor.data();
        setHeadPreds(
          customClasses
            .map((cls, idx) => ({ className: cls, probability: probs[idx] ?? 0 }))
            .sort((a, b) => b.probability - a.probability)
        );
        emb.dispose();
        if (emb2d !== emb) emb2d.dispose();
        probTensor.dispose();
      }
      renderAugPreview();
    } catch (err) {
      setModelError(err instanceof Error ? err.message : 'Inferensi gagal.');
    } finally {
      setPredicting(false);
    }
  };

  const toggleCamera = async () => {
    if (cameraActive && streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
      setCameraActive(false);
      return;
    }
    setCameraError(null);
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'environment' } });
      streamRef.current = stream;
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play();
      }
      setCameraActive(true);
      setInputMode('camera');
    } catch (err) {
      setCameraError(
        err instanceof Error ? `Kamera tidak tersedia: ${err.message}` : 'Izin kamera ditolak.'
      );
    }
  };

  const captureEmbeddingSample = async (targetClass: string) => {
    const src = getActiveVisualSource();
    if (!src) {
      setModelError('Sediakan gambar, sketsa, atau frame kamera sebelum menambah sampel.');
      return;
    }
    setModelError(null);
    const net = await ensureModel();
    if (!net) return;
    const emb = net.infer(src, true) as tf.Tensor;
    const data = Array.from(await emb.data());
    emb.dispose();

    const thumbCanvas = document.createElement('canvas');
    thumbCanvas.width = 56;
    thumbCanvas.height = 56;
    const tctx = thumbCanvas.getContext('2d');
    if (tctx) tctx.drawImage(src, 0, 0, 56, 56);

    setSamples((prev) => [
      ...prev,
      {
        id: `${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
        className: targetClass,
        embedding: data,
        thumbDataUrl: thumbCanvas.toDataURL('image/jpeg', 0.75),
      },
    ]);
  };

  const extractFromImageFile = async (
    file: File,
    net: mobilenet.MobileNet
  ): Promise<{ embedding: number[]; thumbDataUrl: string } | null> => {
    const objectUrl = URL.createObjectURL(file);
    try {
      const img = await new Promise<HTMLImageElement>((resolve, reject) => {
        const el = new Image();
        el.onload = () => resolve(el);
        el.onerror = () => reject(new Error('Gambar gagal dibaca.'));
        el.src = objectUrl;
      });
      const emb = net.infer(img, true) as tf.Tensor;
      const data = Array.from(await emb.data());
      emb.dispose();

      const thumbCanvas = document.createElement('canvas');
      thumbCanvas.width = 56;
      thumbCanvas.height = 56;
      const tctx = thumbCanvas.getContext('2d');
      if (tctx) tctx.drawImage(img, 0, 0, 56, 56);
      return {
        embedding: data,
        thumbDataUrl: thumbCanvas.toDataURL('image/jpeg', 0.72),
      };
    } catch {
      return null;
    } finally {
      URL.revokeObjectURL(objectUrl);
    }
  };

  const handleBulkUploadForClass = async (targetClass: string, fileList: FileList | null) => {
    if (!fileList || fileList.length === 0) return;
    const validFiles = Array.from(fileList)
      .filter((f) => {
        const dot = f.name.lastIndexOf('.');
        const ext = dot >= 0 ? f.name.slice(dot).toLowerCase() : '';
        return VALID_EXTS.includes(ext) || f.type.startsWith('image/');
      })
      .slice(0, maxPerClass);
    if (validFiles.length === 0) {
      setModelError('Tidak ada file gambar valid yang dipilih.');
      return;
    }
    setModelError(null);
    const net = await ensureModel();
    if (!net) return;
    setImportProgress({ done: 0, total: validFiles.length, label: targetClass });
    const added: CustomSample[] = [];
    for (let i = 0; i < validFiles.length; i++) {
      const res = await extractFromImageFile(validFiles[i], net);
      if (res) {
        added.push({
          id: `${Date.now()}-${i}-${Math.random().toString(36).slice(2, 6)}`,
          className: targetClass,
          embedding: res.embedding,
          thumbDataUrl: res.thumbDataUrl,
        });
      }
      setImportProgress({ done: i + 1, total: validFiles.length, label: targetClass });
    }
    setSamples((prev) => [...prev, ...added]);
    setImportProgress(null);
  };

  const handleFolderDatasetUpload = async (fileList: FileList | null) => {
    if (!fileList || fileList.length === 0) return;
    const grouped = new Map<string, File[]>();
    for (const f of Array.from(fileList)) {
      const dot = f.name.lastIndexOf('.');
      const ext = dot >= 0 ? f.name.slice(dot).toLowerCase() : '';
      if (!VALID_EXTS.includes(ext) && !f.type.startsWith('image/')) continue;
      const rel = (f as File & { webkitRelativePath?: string }).webkitRelativePath || '';
      const parts = rel.split('/').filter(Boolean);
      const rawFolder = parts.length >= 2 ? parts[parts.length - 2] : '';
      if (!rawFolder) continue;
      const clsName = normalizeRpsLabel(rawFolder);
      if (!grouped.has(clsName)) grouped.set(clsName, []);
      const arr = grouped.get(clsName)!;
      if (arr.length < maxPerClass) arr.push(f);
    }

    if (grouped.size === 0) {
      setModelError('Pastikan folder berisi subfolder kelas gambar (mis. Batu/, Gunting/, Kertas/).');
      return;
    }

    const total = Array.from(grouped.values()).reduce((sum, arr) => sum + arr.length, 0);
    setModelError(null);
    const net = await ensureModel();
    if (!net) return;

    const detectedClasses = Array.from(grouped.keys());
    setCustomClasses((prev) => Array.from(new Set([...prev.filter((c) => samples.some((s) => s.className === c)), ...detectedClasses])));

    let done = 0;
    const added: CustomSample[] = [];
    for (const [clsName, files] of grouped.entries()) {
      for (let i = 0; i < files.length; i++) {
        setImportProgress({ done, total, label: clsName });
        const res = await extractFromImageFile(files[i], net);
        if (res) {
          added.push({
            id: `${Date.now()}-${clsName}-${i}-${Math.random().toString(36).slice(2, 6)}`,
            className: clsName,
            embedding: res.embedding,
            thumbDataUrl: res.thumbDataUrl,
          });
        }
        done += 1;
        setImportProgress({ done, total, label: clsName });
      }
    }
    setSamples((prev) => [...prev, ...added]);
    setHeadEval(null);
    setImportProgress(null);
  };

  const trainCustomHead = async () => {
    const classCounts = customClasses.map((c) => samples.filter((s) => s.className === c).length);
    if (customClasses.length < 2 || classCounts.some((c) => c < 2)) {
      setModelError('Tambahkan minimal 2 sampel gambar pada setiap kelas sebelum melatih model.');
      return;
    }
    setTrainingHead(true);
    setModelError(null);
    setHeadHistory([]);
    setHeadEval(null);
    try {
      const embDim = samples[0].embedding.length;
      const numClasses = customClasses.length;
      const { train, val, test } = stratifiedSplit(
        samples.filter((s) => customClasses.includes(s.className)),
        (s) => s.className,
        0.7,
        0.15,
        42
      );

      const xTrain = tf.tensor2d(train.map((s) => s.embedding), [train.length, embDim]);
      const yTrain = tf.oneHot(
        tf.tensor1d(train.map((s) => customClasses.indexOf(s.className)), 'int32'),
        numClasses
      );
      const hasVal = val.length >= numClasses;
      const xVal = hasVal ? tf.tensor2d(val.map((s) => s.embedding), [val.length, embDim]) : null;
      const yVal = hasVal
        ? tf.oneHot(tf.tensor1d(val.map((s) => customClasses.indexOf(s.className)), 'int32'), numClasses)
        : null;

      if (headModelRef.current) headModelRef.current.dispose();

      const head = tf.sequential({
        layers: [
          tf.layers.dense({ inputShape: [embDim], units: 64, activation: 'relu' }),
          tf.layers.dropout({ rate: 0.3 }),
          tf.layers.dense({ units: numClasses, activation: 'softmax' }),
        ],
      });
      head.compile({
        optimizer: tf.train.adam(0.001),
        loss: 'categoricalCrossentropy',
        metrics: ['accuracy'],
      });

      const hist: EpochMetric[] = [];
      await head.fit(xTrain, yTrain, {
        epochs: 20,
        batchSize: Math.min(16, Math.max(2, train.length)),
        shuffle: true,
        validationData: xVal && yVal ? [xVal, yVal] : undefined,
        callbacks: {
          onEpochEnd: (epoch, logs) => {
            hist.push({
              epoch: epoch + 1,
              loss: Number(logs?.loss ?? 0),
              acc: Number(logs?.acc ?? 0),
              valLoss: Number(logs?.val_loss ?? logs?.loss ?? 0),
              valAcc: Number(logs?.val_acc ?? logs?.acc ?? 0),
            });
            setHeadHistory([...hist]);
          },
        },
      });

      const evalPool = test.length >= 2 ? test : samples.filter((s) => customClasses.includes(s.className));
      const xEval = tf.tensor2d(evalPool.map((s) => s.embedding), [evalPool.length, embDim]);
      const pTensor = head.predict(xEval) as tf.Tensor;
      const pData = await pTensor.data();
      const yTrue = evalPool.map((s) => customClasses.indexOf(s.className));
      const yPred: number[] = [];
      for (let i = 0; i < evalPool.length; i++) {
        let best = 0;
        let bestP = -1;
        for (let c = 0; c < numClasses; c++) {
          const valP = pData[i * numClasses + c];
          if (valP > bestP) {
            bestP = valP;
            best = c;
          }
        }
        yPred.push(best);
      }
      setHeadEval(buildEvaluationSummary(yTrue, yPred, customClasses));

      headModelRef.current = head;
      xTrain.dispose();
      yTrain.dispose();
      xVal?.dispose();
      yVal?.dispose();
      xEval.dispose();
      pTensor.dispose();
    } catch (err) {
      setModelError(err instanceof Error ? err.message : 'Training transfer head gagal.');
    } finally {
      setTrainingHead(false);
    }
  };

  const getCanvasPoint = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    return {
      x: ((e.clientX - rect.left) / rect.width) * e.currentTarget.width,
      y: ((e.clientY - rect.top) / rect.height) * e.currentTarget.height,
    };
  };

  const handleSketchStart = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const ctx = sketchRef.current?.getContext('2d');
    if (!ctx) return;
    drawingRef.current = true;
    const p = getCanvasPoint(e);
    ctx.strokeStyle = brushColor;
    ctx.lineWidth = 5;
    ctx.lineCap = 'round';
    ctx.beginPath();
    ctx.moveTo(p.x, p.y);
  };

  const handleSketchMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (!drawingRef.current) return;
    const ctx = sketchRef.current?.getContext('2d');
    if (!ctx) return;
    const p = getCanvasPoint(e);
    ctx.lineTo(p.x, p.y);
    ctx.stroke();
  };

  const clearSketch = () => {
    const c = sketchRef.current;
    const ctx = c?.getContext('2d');
    if (!c || !ctx) return;
    ctx.fillStyle = '#FFFFFF';
    ctx.fillRect(0, 0, c.width, c.height);
    renderAugPreview();
  };

  const addCustomClass = () => {
    const trimmed = newClassName.trim();
    if (!trimmed || customClasses.includes(trimmed)) return;
    setCustomClasses((prev) => [...prev, trimmed]);
    setNewClassName('');
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-col gap-4 rounded-xl border border-blue-200/80 bg-gradient-to-br from-blue-50 via-white to-sky-50/80 p-5 sm:flex-row sm:items-center sm:justify-between dark:border-blue-500/30 dark:from-[#122042] dark:via-[#131C32] dark:to-[#0F233A]">
        <div>
          <p className="text-[11.5px] font-semibold text-blue-700 dark:text-blue-300">
            Task 1 · MobileNetV2 · Batu / Gunting / Kertas
          </p>
          <h1 className="mt-0.5 text-[24px] font-bold tracking-tight text-slate-900 dark:text-white">
            Image Classification Lab
          </h1>
          <p className="mt-1 text-[13.5px] text-slate-600 dark:text-slate-300">
            Upload folder dataset Batu-Gunting-Kertas atau uji foto, sketsa, dan kamera secara live.
          </p>
        </div>

        <div className="inline-flex items-center rounded-lg border border-blue-200/80 bg-white/80 p-1 dark:border-blue-500/30 dark:bg-[#0B1325]/80 shrink-0">
          {[
            { id: 'inference', label: 'Prediksi Live' },
            { id: 'transfer', label: 'Transfer Head' },
            { id: 'notebook', label: 'Alur Colab' },
          ].map((tab) => (
            <button
              key={tab.id}
              type="button"
              onClick={() => setActiveSubTab(tab.id as typeof activeSubTab)}
              className={`rounded-md px-3 py-1.5 text-[12.5px] font-medium transition-colors whitespace-nowrap shrink-0 ${
                activeSubTab === tab.id
                  ? 'bg-blue-600 text-white shadow-sm dark:bg-blue-500'
                  : 'text-slate-600 hover:text-blue-800 dark:text-slate-300 dark:hover:text-blue-200'
              }`}
            >
              {tab.label}
            </button>
          ))}
        </div>
      </div>

      {modelError && (
        <div className="rounded-lg border border-rose-200 bg-rose-50 px-4 py-3 text-[13px] text-rose-800 dark:border-rose-900/70 dark:bg-rose-950/50 dark:text-rose-200">
          {modelError}
        </div>
      )}

      {activeSubTab !== 'notebook' && (
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
          <div className="space-y-6 lg:col-span-6">
            <div className="rounded-xl border border-slate-200/90 bg-white p-6 space-y-4 dark:border-slate-700/60 dark:bg-[#131C32]">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <h2 className="text-[15px] font-semibold text-slate-900 dark:text-white">
                  1. Sumber input
                </h2>
                <div className="inline-flex rounded-lg bg-blue-50 p-0.5 dark:bg-blue-950/60">
                  {(
                    [
                      { id: 'upload', label: 'Upload' },
                      { id: 'sketch', label: 'Sketsa' },
                      { id: 'camera', label: 'Kamera' },
                    ] as const
                  ).map((mode) => (
                    <button
                      key={mode.id}
                      type="button"
                      onClick={() => {
                        setInputMode(mode.id);
                        if (mode.id === 'camera' && !cameraActive) toggleCamera();
                      }}
                      className={`rounded-md px-2.5 py-1 text-[12px] font-medium whitespace-nowrap ${
                        inputMode === mode.id
                          ? 'bg-blue-600 text-white shadow-sm dark:bg-blue-500'
                          : 'text-blue-800 hover:text-blue-950 dark:text-blue-200/80 dark:hover:text-white'
                      }`}
                    >
                      {mode.label}
                    </button>
                  ))}
                </div>
              </div>

              {inputMode === 'upload' && (
                <div
                  onDragOver={(e) => e.preventDefault()}
                  onDrop={(e) => {
                    e.preventDefault();
                    handleFileChange(e.dataTransfer.files?.[0]);
                  }}
                  className="flex flex-col items-center justify-center rounded-lg border border-dashed border-blue-200 bg-blue-50/40 p-4 min-h-[250px] dark:border-blue-500/35 dark:bg-blue-950/20"
                >
                  {imageUrl ? (
                    <div className="w-full space-y-3">
                      <img
                        ref={imgRef}
                        src={imageUrl}
                        alt={imageMeta?.name ?? 'Gambar input'}
                        onLoad={(e) => {
                          const el = e.currentTarget;
                          setImageMeta((prev) =>
                            prev ? { ...prev, dims: `${el.naturalWidth} × ${el.naturalHeight}` } : prev
                          );
                          renderAugPreview();
                        }}
                        className="mx-auto max-h-[230px] w-auto rounded-md object-contain"
                      />
                      <div className="flex items-center justify-between text-[12px] text-slate-500 dark:text-slate-400">
                        <span className="truncate">{imageMeta?.name}</span>
                        <span className="font-mono tabular-nums shrink-0">{imageMeta?.dims}</span>
                      </div>
                    </div>
                  ) : (
                    <div className="text-center space-y-1.5 py-6">
                      <Upload className="mx-auto h-6 w-6 text-slate-400" />
                      <p className="text-[13.5px] font-medium text-slate-800 dark:text-slate-200">
                        Pilih atau tarik gambar ke sini
                      </p>
                      <p className="text-[12px] text-slate-500 dark:text-slate-400">
                        .jpg · .jpeg · .png · .bmp · .webp
                      </p>
                    </div>
                  )}
                  <div className="mt-3">
                    <button
                      type="button"
                      onClick={() => fileInputRef.current?.click()}
                      className="rounded-lg border border-slate-200 bg-white px-3.5 py-2 text-[12.5px] font-medium text-slate-800 hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200 dark:hover:bg-slate-700"
                    >
                      {imageUrl ? 'Ganti gambar' : 'Pilih gambar'}
                    </button>
                    <input
                      ref={fileInputRef}
                      type="file"
                      accept=".jpg,.jpeg,.png,.bmp,.webp,image/*"
                      className="hidden"
                      onChange={(e) => handleFileChange(e.target.files?.[0])}
                    />
                  </div>
                </div>
              )}

              {inputMode === 'sketch' && (
                <div className="space-y-3">
                  <div className="flex justify-center rounded-lg border border-slate-200 bg-white p-2 dark:border-slate-700">
                    <canvas
                      ref={sketchRef}
                      width={260}
                      height={260}
                      onPointerDown={handleSketchStart}
                      onPointerMove={handleSketchMove}
                      onPointerUp={() => {
                        drawingRef.current = false;
                        renderAugPreview();
                      }}
                      onPointerLeave={() => {
                        drawingRef.current = false;
                        renderAugPreview();
                      }}
                      className="h-[235px] w-[235px] cursor-crosshair touch-none rounded border border-slate-100"
                    />
                  </div>
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex items-center gap-1.5">
                      {['#0F172A', '#1D4ED8', '#DC2626', '#16A34A', '#D97706'].map((col) => (
                        <button
                          key={col}
                          type="button"
                          aria-label={`Warna kuas ${col}`}
                          onClick={() => setBrushColor(col)}
                          className={`h-6 w-6 rounded-full border ${
                            brushColor === col
                              ? 'ring-2 ring-blue-600 ring-offset-1 dark:ring-offset-slate-900'
                              : 'border-slate-300 dark:border-slate-600'
                          }`}
                          style={{ backgroundColor: col }}
                        />
                      ))}
                    </div>
                    <button
                      type="button"
                      onClick={clearSketch}
                      className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 px-3 py-1.5 text-[12px] font-medium text-slate-700 hover:bg-slate-50 dark:border-slate-700 dark:text-slate-200 dark:hover:bg-slate-800"
                    >
                      <Eraser className="h-3.5 w-3.5" />
                      Hapus
                    </button>
                  </div>
                </div>
              )}

              {inputMode === 'camera' && (
                <div className="space-y-3">
                  <div className="relative flex min-h-[240px] items-center justify-center overflow-hidden rounded-lg bg-slate-900">
                    <video
                      ref={videoRef}
                      playsInline
                      muted
                      className={`max-h-[260px] w-full object-cover ${cameraActive ? 'block' : 'hidden'}`}
                    />
                    {!cameraActive && (
                      <div className="p-6 text-center text-slate-300">
                        <Camera className="mx-auto h-7 w-7 opacity-70" />
                        <p className="mt-2 text-[13px]">{cameraError ?? 'Kamera sedang dijeda.'}</p>
                      </div>
                    )}
                  </div>
                  <button
                    type="button"
                    onClick={toggleCamera}
                    className="rounded-lg border border-slate-200 px-3.5 py-2 text-[12.5px] font-medium text-slate-800 hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200 dark:hover:bg-slate-700"
                  >
                    {cameraActive ? 'Hentikan kamera' : 'Aktifkan kamera'}
                  </button>
                </div>
              )}

              <button
                type="button"
                onClick={handleClassify}
                disabled={predicting || modelLoading}
                className="flex w-full items-center justify-center gap-2 rounded-lg bg-blue-600 px-4 py-2.5 text-[13.5px] font-semibold text-white shadow-sm transition-colors hover:bg-blue-700 disabled:opacity-60 dark:bg-blue-500 dark:hover:bg-blue-400"
              >
                <Play className="h-4 w-4" />
                {modelLoading
                  ? 'Memuat MobileNetV2…'
                  : predicting
                  ? 'Mengklasifikasi…'
                  : 'Klasifikasi Sekarang'}
              </button>
            </div>

            {/* Augmentation Preview */}
            <div className="rounded-xl border border-slate-200/90 bg-white p-6 space-y-4 dark:border-slate-700/60 dark:bg-[#131C32]">
              <div className="flex items-center justify-between gap-2">
                <h2 className="text-[15px] font-semibold text-slate-900 dark:text-white">
                  Preview Data Augmentation
                </h2>
                <button
                  type="button"
                  onClick={() => setAugSeed((s) => s + 1)}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 px-2.5 py-1.5 text-[12px] font-medium text-slate-700 hover:bg-slate-50 dark:border-slate-700 dark:text-slate-200 dark:hover:bg-slate-800"
                >
                  <RefreshCw className="h-3.5 w-3.5" />
                  Acak
                </button>
              </div>

              <div className="grid grid-cols-1 gap-4 sm:grid-cols-[148px_1fr] items-center">
                <canvas
                  ref={augCanvasRef}
                  width={224}
                  height={224}
                  className="h-[148px] w-[148px] rounded-lg border border-slate-200 bg-slate-50 dark:border-slate-700"
                />
                <div className="space-y-3 text-[12.5px]">
                  <label className="flex items-center justify-between gap-2 text-slate-700 dark:text-slate-300">
                    <span>RandomFlip</span>
                    <input
                      type="checkbox"
                      checked={augFlip}
                      onChange={(e) => setAugFlip(e.target.checked)}
                      className="h-4 w-4 accent-blue-700"
                    />
                  </label>
                  <label className="block text-slate-700 dark:text-slate-300">
                    <span className="flex justify-between">
                      <span>RandomRotation</span>
                      <span className="font-mono tabular-nums">{augRotate.toFixed(2)}</span>
                    </span>
                    <input
                      type="range"
                      min={0}
                      max={0.25}
                      step={0.01}
                      value={augRotate}
                      onChange={(e) => setAugRotate(Number(e.target.value))}
                      className="mt-1 w-full accent-blue-700"
                    />
                  </label>
                  <label className="block text-slate-700 dark:text-slate-300">
                    <span className="flex justify-between">
                      <span>RandomZoom</span>
                      <span className="font-mono tabular-nums">{augZoom.toFixed(2)}</span>
                    </span>
                    <input
                      type="range"
                      min={0}
                      max={0.35}
                      step={0.01}
                      value={augZoom}
                      onChange={(e) => setAugZoom(Number(e.target.value))}
                      className="mt-1 w-full accent-blue-700"
                    />
                  </label>
                  <label className="block text-slate-700 dark:text-slate-300">
                    <span className="flex justify-between">
                      <span>RandomContrast</span>
                      <span className="font-mono tabular-nums">{augContrast.toFixed(2)}</span>
                    </span>
                    <input
                      type="range"
                      min={0}
                      max={0.3}
                      step={0.01}
                      value={augContrast}
                      onChange={(e) => setAugContrast(Number(e.target.value))}
                      className="mt-1 w-full accent-blue-700"
                    />
                  </label>
                </div>
              </div>
            </div>
          </div>

          <div className="space-y-6 lg:col-span-6">
            {activeSubTab === 'inference' ? (
              <div className="rounded-xl border border-slate-200/90 bg-white p-6 space-y-5 dark:border-slate-700/60 dark:bg-[#131C32]">
                <div className="flex items-baseline justify-between gap-2">
                  <div>
                    <h2 className="text-[15px] font-semibold text-slate-900 dark:text-white">
                      2. Hasil prediksi (Top-5)
                    </h2>
                    <p className="text-[12px] text-slate-500 dark:text-slate-400">
                      MobileNetV2 · {modelReady ? 'Siap' : 'Dimuat saat dijalankan'}
                    </p>
                  </div>
                  {inferenceMs !== null && (
                    <span className="font-mono text-[12px] tabular-nums text-blue-700 dark:text-blue-300">
                      {inferenceMs.toFixed(0)} ms
                    </span>
                  )}
                </div>

                {predictions.length === 0 ? (
                  <div className="rounded-lg border border-dashed border-blue-200/90 bg-blue-50/40 px-5 py-12 text-center dark:border-blue-500/30 dark:bg-blue-950/20">
                    <p className="text-[13.5px] font-medium text-slate-800 dark:text-slate-200">
                      Belum ada hasil
                    </p>
                    <p className="mt-1 text-[12.5px] text-slate-500 dark:text-slate-400">
                      Klik “Klasifikasi Sekarang” untuk melihat prediksi.
                    </p>
                  </div>
                ) : (
                  <div className="space-y-3.5">
                    {predictions.map((p, idx) => (
                      <div key={p.className} className="space-y-1.5">
                        <div className="flex items-baseline justify-between gap-3 text-[13px]">
                          <span
                            className={`font-medium ${
                              idx === 0
                                ? 'text-blue-800 dark:text-blue-200'
                                : 'text-slate-700 dark:text-slate-300'
                            }`}
                          >
                            {p.className}
                          </span>
                          <span className="font-mono tabular-nums text-slate-600 dark:text-slate-300">
                            {formatPct(p.probability, 1)}
                          </span>
                        </div>
                        <div className="h-2.5 w-full overflow-hidden rounded-full bg-slate-100 dark:bg-slate-800">
                          <div
                            className={`h-full rounded-full transition-all duration-300 ${
                              idx === 0
                                ? 'bg-blue-600 dark:bg-blue-400'
                                : idx === 1
                                ? 'bg-sky-500 dark:bg-sky-400/80'
                                : idx === 2
                                ? 'bg-teal-500/80 dark:bg-teal-400/70'
                                : 'bg-slate-400 dark:bg-slate-600'
                            }`}
                            style={{ width: `${Math.max(2, p.probability * 100)}%` }}
                          />
                        </div>
                      </div>
                    ))}
                  </div>
                )}

                {headPreds.length > 0 && (
                  <div className="pt-4 border-t border-slate-200 dark:border-slate-800 space-y-2.5">
                    <h3 className="text-[13px] font-semibold text-slate-900 dark:text-white">
                      Hasil Transfer Head kustom
                    </h3>
                    {headPreds.map((p, idx) => (
                      <div key={p.className} className="flex justify-between text-[13px]">
                        <span
                          className={
                            idx === 0
                              ? 'font-semibold text-emerald-700 dark:text-emerald-400'
                              : 'text-slate-700 dark:text-slate-300'
                          }
                        >
                          {p.className}
                        </span>
                        <span className="font-mono tabular-nums text-slate-600 dark:text-slate-400">
                          {formatPct(p.probability, 1)}
                        </span>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            ) : (
              <div className="rounded-xl border border-slate-200/90 bg-white p-6 space-y-5 dark:border-slate-700/60 dark:bg-[#131C32]">
                <div className="flex flex-wrap items-start justify-between gap-3">
                  <div>
                    <h2 className="text-[15px] font-semibold text-slate-900 dark:text-white">
                      2. Dataset Batu · Gunting · Kertas
                    </h2>
                    <p className="mt-0.5 text-[12.5px] text-slate-500 dark:text-slate-400">
                      Upload folder dataset (subfolder Batu/Gunting/Kertas atau rock/paper/scissors) atau pilih foto per kelas.
                    </p>
                  </div>
                  <label className="flex items-center gap-1.5 text-[12px] text-slate-600 dark:text-slate-400 shrink-0">
                    Maks/kelas
                    <select
                      value={maxPerClass}
                      onChange={(e) => setMaxPerClass(Number(e.target.value))}
                      className="rounded-md border border-slate-200 bg-white px-2 py-1 font-mono text-[12px] text-slate-900 dark:border-slate-700 dark:bg-[#0B1325] dark:text-slate-100"
                    >
                      <option value={15}>15</option>
                      <option value={30}>30</option>
                      <option value={60}>60</option>
                    </select>
                  </label>
                </div>

                {/* Upload Folder Dataset */}
                <div className="flex flex-wrap items-center gap-2 rounded-lg border border-dashed border-blue-200 bg-blue-50/40 p-3.5 dark:border-blue-500/35 dark:bg-blue-950/20">
                  <button
                    type="button"
                    disabled={Boolean(importProgress) || modelLoading}
                    onClick={() => folderInputRef.current?.click()}
                    className="inline-flex items-center gap-2 rounded-lg bg-blue-600 px-3.5 py-2 text-[12.5px] font-semibold text-white hover:bg-blue-700 disabled:opacity-60 dark:bg-blue-500 dark:hover:bg-blue-400 whitespace-nowrap"
                  >
                    <FolderUp className="h-4 w-4" />
                    Upload Folder Dataset
                  </button>
                  <input
                    ref={folderInputRef}
                    type="file"
                    multiple
                    className="hidden"
                    {...({ webkitdirectory: '', directory: '' } as React.InputHTMLAttributes<HTMLInputElement>)}
                    onChange={(e) => {
                      handleFolderDatasetUpload(e.target.files);
                      e.target.value = '';
                    }}
                  />
                  <span className="text-[12px] text-slate-600 dark:text-slate-300">
                    Otomatis mengenali subfolder <span className="font-mono">batu/rock</span>,{' '}
                    <span className="font-mono">gunting/scissors</span>,{' '}
                    <span className="font-mono">kertas/paper</span>.
                  </span>
                </div>

                {importProgress && (
                  <div className="space-y-1.5">
                    <div className="flex justify-between text-[12px] text-blue-800 dark:text-blue-200">
                      <span>Mengekstrak embedding MobileNetV2 ({importProgress.label})…</span>
                      <span className="font-mono tabular-nums">
                        {importProgress.done} / {importProgress.total}
                      </span>
                    </div>
                    <div className="h-2 w-full overflow-hidden rounded-full bg-blue-100 dark:bg-blue-950">
                      <div
                        className="h-full rounded-full bg-blue-600 dark:bg-blue-400 transition-all"
                        style={{
                          width: `${Math.max(4, (importProgress.done / Math.max(1, importProgress.total)) * 100)}%`,
                        }}
                      />
                    </div>
                  </div>
                )}

                <div className="flex gap-2">
                  <input
                    type="text"
                    value={newClassName}
                    onChange={(e) => setNewClassName(e.target.value)}
                    placeholder="Tambah kelas kustom lain…"
                    className="flex-1 rounded-lg border border-slate-200 bg-white px-3 py-2 text-[13px] text-slate-900 placeholder:text-slate-400 focus:border-blue-600 focus:outline-none dark:border-slate-700 dark:bg-[#0B1325] dark:text-slate-100"
                  />
                  <button
                    type="button"
                    onClick={addCustomClass}
                    className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3 py-2 text-[12.5px] font-medium text-slate-800 hover:bg-slate-50 dark:border-slate-700 dark:bg-[#0B1325] dark:text-slate-200 dark:hover:bg-slate-800"
                  >
                    <Plus className="h-3.5 w-3.5" />
                    Tambah
                  </button>
                </div>

                <div className="divide-y divide-slate-100 border border-slate-200 rounded-lg dark:divide-slate-800 dark:border-slate-700">
                  {customClasses.map((cls) => {
                    const clsSamples = samples.filter((s) => s.className === cls);
                    return (
                      <div key={cls} className="p-3 space-y-2">
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <div>
                            <span className="text-[13px] font-semibold text-slate-900 dark:text-white">
                              {cls}
                            </span>
                            <span className="ml-2 font-mono text-[11.5px] tabular-nums text-blue-700 dark:text-blue-300">
                              {clsSamples.length} foto
                            </span>
                          </div>
                          <div className="flex items-center gap-1.5">
                            <button
                              type="button"
                              disabled={Boolean(importProgress) || modelLoading}
                              onClick={() => classUploadRefs.current[cls]?.click()}
                              className="inline-flex items-center gap-1 rounded-md border border-blue-200 bg-blue-50 px-2.5 py-1 text-[12px] font-medium text-blue-800 hover:bg-blue-100 disabled:opacity-60 dark:border-blue-500/40 dark:bg-blue-950/60 dark:text-blue-200 dark:hover:bg-blue-900/60 whitespace-nowrap"
                            >
                              <Upload className="h-3 w-3" />
                              Upload Foto
                            </button>
                            <input
                              ref={(el) => {
                                classUploadRefs.current[cls] = el;
                              }}
                              type="file"
                              multiple
                              accept=".jpg,.jpeg,.png,.bmp,.webp,image/*"
                              className="hidden"
                              onChange={(e) => {
                                handleBulkUploadForClass(cls, e.target.files);
                                e.target.value = '';
                              }}
                            />
                            <button
                              type="button"
                              onClick={() => captureEmbeddingSample(cls)}
                              className="rounded-md border border-slate-200 bg-white px-2.5 py-1 text-[12px] font-medium text-slate-800 hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200 dark:hover:bg-slate-700 whitespace-nowrap"
                            >
                              Ambil frame
                            </button>
                            {customClasses.length > 2 && (
                              <button
                                type="button"
                                aria-label={`Hapus kelas ${cls}`}
                                onClick={() => {
                                  setCustomClasses((prev) => prev.filter((c) => c !== cls));
                                  setSamples((prev) => prev.filter((s) => s.className !== cls));
                                }}
                                className="rounded-md p-1 text-slate-400 hover:bg-slate-100 hover:text-rose-600 dark:hover:bg-slate-800"
                              >
                                <Trash2 className="h-3.5 w-3.5" />
                              </button>
                            )}
                          </div>
                        </div>
                        {clsSamples.length > 0 && (
                          <div className="flex flex-wrap gap-1.5">
                            {clsSamples.slice(0, 12).map((s) => (
                              <img
                                key={s.id}
                                src={s.thumbDataUrl}
                                alt={cls}
                                className="h-9 w-9 rounded object-cover border border-slate-200 dark:border-slate-700"
                              />
                            ))}
                            {clsSamples.length > 12 && (
                              <span className="flex h-9 items-center px-2 font-mono text-[11px] text-slate-500 dark:text-slate-400">
                                +{clsSamples.length - 12}
                              </span>
                            )}
                          </div>
                        )}
                      </div>
                    );
                  })}
                </div>

                <div className="flex flex-wrap gap-2">
                  <button
                    type="button"
                    onClick={trainCustomHead}
                    disabled={trainingHead || Boolean(importProgress)}
                    className="inline-flex flex-1 items-center justify-center gap-2 rounded-lg bg-blue-600 px-4 py-2.5 text-[13px] font-semibold text-white shadow-sm hover:bg-blue-700 disabled:opacity-60 dark:bg-blue-500 dark:hover:bg-blue-400"
                  >
                    {trainingHead ? 'Melatih (20 epoch)…' : 'Latih Model Batu-Gunting-Kertas'}
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      setSamples([]);
                      setHeadHistory([]);
                      setHeadPreds([]);
                      setHeadEval(null);
                      setCustomClasses(DEFAULT_RPS_CLASSES);
                    }}
                    className="rounded-lg border border-slate-200 px-3 py-2.5 text-[12.5px] font-medium text-slate-700 hover:bg-slate-50 dark:border-slate-700 dark:text-slate-200 dark:hover:bg-slate-800"
                  >
                    Reset
                  </button>
                </div>

                <TrainingCurves history={headHistory} height={180} />

                {headEval && (
                  <div className="pt-4 border-t border-slate-100 dark:border-slate-800 space-y-3">
                    <div className="flex items-baseline justify-between">
                      <h3 className="text-[13.5px] font-semibold text-slate-900 dark:text-white">
                        Evaluasi Confusion Matrix
                      </h3>
                      <span className="font-mono text-[12px] font-semibold tabular-nums text-teal-700 dark:text-teal-300">
                        Acc {formatPct(headEval.accuracy, 1)} ({headEval.correctSamples}/{headEval.totalSamples})
                      </span>
                    </div>
                    <ConfusionMatrixGrid evaluation={headEval} />
                  </div>
                )}

                {headPreds.length > 0 && (
                  <div className="pt-3 border-t border-slate-100 dark:border-slate-800 space-y-1.5">
                    <h3 className="text-[13px] font-semibold text-slate-900 dark:text-white">
                      Prediksi input aktif
                    </h3>
                    {headPreds.map((p, idx) => (
                      <div key={p.className} className="flex justify-between text-[13px]">
                        <span
                          className={
                            idx === 0
                              ? 'font-semibold text-blue-700 dark:text-blue-300'
                              : 'text-slate-700 dark:text-slate-300'
                          }
                        >
                          {p.className}
                        </span>
                        <span className="font-mono tabular-nums font-medium text-slate-900 dark:text-white">
                          {formatNum(p.probability * 100, 1)}%
                        </span>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            )}
          </div>
        </div>
      )}

      {activeSubTab === 'notebook' && (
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
