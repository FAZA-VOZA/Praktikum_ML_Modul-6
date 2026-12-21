import {
  ArrowRight,
  FlaskConical,
  Image as ImageIcon,
  MessageSquareText,
  TableProperties,
} from 'lucide-react';
import type { NavTab } from '../types/ml';

interface OverviewViewProps {
  onNavigate: (tab: NavTab) => void;
}

const MODELS: Array<{
  tab: NavTab;
  kicker: string;
  title: string;
  summary: string;
  backbone: string;
  icon: typeof ImageIcon;
  cardClass: string;
  iconBoxClass: string;
  kickerClass: string;
  actionClass: string;
  dividerClass: string;
}> = [
  {
    tab: 'image',
    kicker: 'Task 1 · Citra',
    title: 'Image Classification',
    summary: 'Upload dataset Batu-Gunting-Kertas, prediksi foto/kamera, dan latih Transfer Learning.',
    backbone: 'MobileNetV2',
    icon: ImageIcon,
    cardClass:
      'border-blue-200/80 bg-gradient-to-br from-white via-white to-blue-50/80 hover:border-blue-400 dark:border-blue-500/30 dark:from-[#131C32] dark:via-[#131C32] dark:to-blue-950/60 dark:hover:border-blue-400/70',
    iconBoxClass:
      'bg-blue-100 text-blue-700 dark:bg-blue-500/20 dark:text-blue-300',
    kickerClass: 'text-blue-700 dark:text-blue-300',
    actionClass: 'text-blue-700 dark:text-blue-300',
    dividerClass: 'border-blue-100 dark:border-blue-500/20',
  },
  {
    tab: 'text',
    kicker: 'Task 2 · Teks',
    title: 'Text Classification',
    summary: 'Analisis sentiment ulasan (negative, neutral, positive) beserta upload teks.csv.',
    backbone: 'BERT Workflow · TF.js Dense',
    icon: MessageSquareText,
    cardClass:
      'border-teal-200/80 bg-gradient-to-br from-white via-white to-teal-50/80 hover:border-teal-400 dark:border-teal-500/30 dark:from-[#131C32] dark:via-[#131C32] dark:to-teal-950/60 dark:hover:border-teal-400/70',
    iconBoxClass:
      'bg-teal-100 text-teal-700 dark:bg-teal-500/20 dark:text-teal-300',
    kickerClass: 'text-teal-700 dark:text-teal-300',
    actionClass: 'text-teal-700 dark:text-teal-300',
    dividerClass: 'border-teal-100 dark:border-teal-500/20',
  },
  {
    tab: 'tabular',
    kicker: 'Task 3 · Tabular',
    title: 'Tabular Classification',
    summary: 'Prediksi income_>50K dari tabular.csv asli (43.957 baris) beserta simulasi profil.',
    backbone: 'TabNet / Residual MLP',
    icon: TableProperties,
    cardClass:
      'border-amber-200/80 bg-gradient-to-br from-white via-white to-amber-50/80 hover:border-amber-400 dark:border-amber-500/30 dark:from-[#131C32] dark:via-[#131C32] dark:to-amber-950/50 dark:hover:border-amber-400/70',
    iconBoxClass:
      'bg-amber-100 text-amber-800 dark:bg-amber-500/20 dark:text-amber-300',
    kickerClass: 'text-amber-800 dark:text-amber-300',
    actionClass: 'text-amber-800 dark:text-amber-300',
    dividerClass: 'border-amber-100 dark:border-amber-500/20',
  },
  {
    tab: 'bonus',
    kicker: 'Bonus · Eksperimen',
    title: 'Benchmark Multi-Model',
    summary: 'Bandingkan 3 model sekaligus di dataset Iris, Wine, atau CSV dengan batas 2D live.',
    backbone: 'Linear · MLP · Residual',
    icon: FlaskConical,
    cardClass:
      'border-rose-200/80 bg-gradient-to-br from-white via-white to-rose-50/80 hover:border-rose-400 dark:border-rose-500/30 dark:from-[#131C32] dark:via-[#131C32] dark:to-rose-950/55 dark:hover:border-rose-400/70',
    iconBoxClass:
      'bg-rose-100 text-rose-700 dark:bg-rose-500/20 dark:text-rose-300',
    kickerClass: 'text-rose-700 dark:text-rose-300',
    actionClass: 'text-rose-700 dark:text-rose-300',
    dividerClass: 'border-rose-100 dark:border-rose-500/20',
  },
];

const FLOW_STEPS = [
  {
    num: '01',
    title: 'Pilih atau unggah data',
    desc: 'Gunakan sampel bawaan atau upload gambar dan file CSV Anda.',
    numClass: 'text-blue-700 bg-blue-100/80 dark:text-blue-300 dark:bg-blue-500/20',
  },
  {
    num: '02',
    title: 'Latih di browser',
    desc: 'Split 70/15/15 dan training berjalan langsung dengan TensorFlow.js.',
    numClass: 'text-teal-700 bg-teal-100/80 dark:text-teal-300 dark:bg-teal-500/20',
  },
  {
    num: '03',
    title: 'Uji dan evaluasi',
    desc: 'Lihat prediksi live, kurva Accuracy/Loss, dan Confusion Matrix.',
    numClass: 'text-amber-800 bg-amber-100/80 dark:text-amber-300 dark:bg-amber-500/20',
  },
];

export function OverviewView({ onNavigate }: OverviewViewProps) {
  return (
    <div className="space-y-9">
      <section className="relative overflow-hidden rounded-xl border border-indigo-200/80 bg-gradient-to-br from-indigo-50 via-white to-teal-50/90 p-7 sm:p-9 dark:border-indigo-500/30 dark:from-[#161F3E] dark:via-[#121A30] dark:to-[#0E242B]">
        <div className="relative max-w-2xl">
          <p className="text-[12.5px] font-semibold text-indigo-700 dark:text-indigo-300">
            Modul 5 · TensorFlow.js Dashboard
          </p>
          <h1 className="mt-2 text-[28px] font-bold tracking-tight text-slate-900 sm:text-[34px] leading-[1.16] dark:text-white">
            Eksperimen semua model klasifikasi dalam satu tempat.
          </h1>
          <p className="mt-3 text-[15px] leading-relaxed text-slate-700 dark:text-slate-300">
            Pilih lab di bawah untuk langsung mencoba Image, Text, Tabular, atau Benchmark Bonus.
            Seluruh proses berjalan langsung di browser tanpa angka akurasi buatan.
          </p>
          <div className="mt-6 flex flex-wrap items-center gap-3">
            <button
              type="button"
              onClick={() => onNavigate('image')}
              className="inline-flex items-center gap-2 rounded-lg bg-indigo-600 px-4 py-2.5 text-[13.5px] font-semibold text-white shadow-sm transition-colors hover:bg-indigo-700 dark:bg-indigo-500 dark:hover:bg-indigo-400 whitespace-nowrap shrink-0"
            >
              Mulai dari Image Lab
              <ArrowRight className="h-4 w-4" />
            </button>
            <button
              type="button"
              onClick={() => onNavigate('bonus')}
              className="inline-flex items-center gap-2 rounded-lg border border-rose-200 bg-white/80 px-4 py-2.5 text-[13.5px] font-semibold text-rose-700 transition-colors hover:bg-rose-50 hover:border-rose-300 dark:border-rose-500/40 dark:bg-rose-950/40 dark:text-rose-200 dark:hover:bg-rose-900/50 whitespace-nowrap shrink-0"
            >
              Buka Benchmark Bonus
            </button>
          </div>
        </div>
      </section>

      <section className="space-y-4">
        <h2 className="text-[18px] font-semibold tracking-tight text-slate-900 dark:text-white">
          Pilih lab model
        </h2>
        <div className="grid grid-cols-1 gap-5 md:grid-cols-2">
          {MODELS.map((m) => {
            const Icon = m.icon;
            return (
              <button
                key={m.tab}
                type="button"
                onClick={() => onNavigate(m.tab)}
                className={`group flex flex-col justify-between rounded-xl border p-6 text-left transition-all duration-150 ${m.cardClass}`}
              >
                <div>
                  <div className="flex items-start justify-between gap-4">
                    <div>
                      <p className={`text-[12px] font-semibold ${m.kickerClass}`}>
                        {m.kicker}
                      </p>
                      <h3 className="mt-1 text-[18px] font-semibold text-slate-900 dark:text-white">
                        {m.title}
                      </h3>
                    </div>
                    <span className={`flex h-10 w-10 shrink-0 items-center justify-center rounded-lg ${m.iconBoxClass}`}>
                      <Icon className="h-5 w-5" />
                    </span>
                  </div>
                  <p className="mt-3 text-[13.5px] leading-relaxed text-slate-600 dark:text-slate-300">
                    {m.summary}
                  </p>
                </div>

                <div className={`mt-5 flex items-center justify-between pt-4 border-t text-[12.5px] ${m.dividerClass}`}>
                  <span className="font-mono text-slate-600 dark:text-slate-400">{m.backbone}</span>
                  <span className={`inline-flex items-center gap-1 font-semibold whitespace-nowrap shrink-0 ${m.actionClass}`}>
                    Buka
                    <ArrowRight className="h-3.5 w-3.5 transition-transform group-hover:translate-x-0.5" />
                  </span>
                </div>
              </button>
            );
          })}
        </div>
      </section>

      <section className="space-y-4">
        <h2 className="text-[18px] font-semibold tracking-tight text-slate-900 dark:text-white">
          Cara kerja singkat
        </h2>
        <div className="grid grid-cols-1 divide-y divide-slate-200/80 rounded-xl border border-slate-200/80 bg-white md:grid-cols-3 md:divide-y-0 md:divide-x dark:border-slate-700/60 dark:bg-[#131C32] dark:divide-slate-700/60">
          {FLOW_STEPS.map((step) => (
            <div key={step.num} className="p-6">
              <span className={`inline-flex h-7 w-8 items-center justify-center rounded-md font-mono text-[12px] font-bold ${step.numClass}`}>
                {step.num}
              </span>
              <h3 className="mt-3 text-[15px] font-semibold text-slate-900 dark:text-white">
                {step.title}
              </h3>
              <p className="mt-1.5 text-[13px] leading-relaxed text-slate-600 dark:text-slate-400">
                {step.desc}
              </p>
            </div>
          ))}
        </div>
      </section>
    </div>
  );
}
