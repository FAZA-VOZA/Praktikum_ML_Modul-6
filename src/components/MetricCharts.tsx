import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { useTheme } from '../context/ThemeContext';
import type { EpochMetric, EvaluationSummary } from '../types/ml';
import { formatNum, formatPct } from '../utils/metrics';

interface TrainingCurvesProps {
  history: EpochMetric[];
  height?: number;
}

export function TrainingCurves({ history, height = 220 }: TrainingCurvesProps) {
  const { isDark } = useTheme();
  const gridColor = isDark ? '#24324E' : '#E2E8F0';
  const tickColor = isDark ? '#A5B4CF' : '#475569';
  const axisColor = isDark ? '#33466A' : '#CBD5E1';
  const tooltipStyle = {
    fontSize: 12,
    borderRadius: 8,
    backgroundColor: isDark ? '#131C32' : '#FFFFFF',
    border: `1px solid ${isDark ? '#33466A' : '#CBD5E1'}`,
    color: isDark ? '#F1F5F9' : '#0F172A',
  };

  if (history.length === 0) {
    return (
      <div
        className="flex items-center justify-center border border-dashed border-slate-200 dark:border-slate-700 rounded-lg bg-slate-50/70 dark:bg-slate-800/40 text-sm text-slate-500 dark:text-slate-400 px-4 text-center"
        style={{ height }}
      >
        Latih model terlebih dahulu untuk melihat kurva Accuracy dan Loss.
      </div>
    );
  }

  return (
    <div className="grid grid-cols-1 gap-6 xl:grid-cols-2">
      <div>
        <div className="mb-2 flex items-baseline justify-between">
          <h4 className="text-[13px] font-semibold text-slate-800 dark:text-slate-200">
            Accuracy per epoch
          </h4>
          <span className="font-mono text-[11.5px] tabular-nums text-slate-500 dark:text-slate-400">
            Val {formatPct(history[history.length - 1].valAcc)}
          </span>
        </div>
        <div style={{ height }} className="w-full">
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={history} margin={{ top: 8, right: 12, left: -12, bottom: 0 }}>
              <CartesianGrid strokeDasharray="3 3" stroke={gridColor} />
              <XAxis dataKey="epoch" tick={{ fontSize: 11, fill: tickColor }} stroke={axisColor} />
              <YAxis
                domain={[0, 1]}
                tickFormatter={(v) => `${Math.round(v * 100)}%`}
                tick={{ fontSize: 11, fill: tickColor }}
                stroke={axisColor}
              />
              <Tooltip
                formatter={(value) => {
                  const num = typeof value === 'number' ? value : Number(value ?? 0);
                  return formatPct(num, 2);
                }}
                contentStyle={tooltipStyle}
              />
              <Legend wrapperStyle={{ fontSize: 12, color: tickColor }} />
              <Line
                type="monotone"
                dataKey="acc"
                name="Train Acc"
                stroke={isDark ? '#60A5FA' : '#2563EB'}
                strokeWidth={2.25}
                dot={{ r: 2.5 }}
                isAnimationActive={false}
              />
              <Line
                type="monotone"
                dataKey="valAcc"
                name="Val Acc"
                stroke={isDark ? '#2DD4BF' : '#0D9488'}
                strokeWidth={2.25}
                strokeDasharray="4 3"
                dot={{ r: 2.5 }}
                isAnimationActive={false}
              />
            </LineChart>
          </ResponsiveContainer>
        </div>
      </div>

      <div>
        <div className="mb-2 flex items-baseline justify-between">
          <h4 className="text-[13px] font-semibold text-slate-800 dark:text-slate-200">
            Loss per epoch
          </h4>
          <span className="font-mono text-[11.5px] tabular-nums text-slate-500 dark:text-slate-400">
            Val {formatNum(history[history.length - 1].valLoss, 3)}
          </span>
        </div>
        <div style={{ height }} className="w-full">
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={history} margin={{ top: 8, right: 12, left: -12, bottom: 0 }}>
              <CartesianGrid strokeDasharray="3 3" stroke={gridColor} />
              <XAxis dataKey="epoch" tick={{ fontSize: 11, fill: tickColor }} stroke={axisColor} />
              <YAxis tick={{ fontSize: 11, fill: tickColor }} stroke={axisColor} />
              <Tooltip
                formatter={(value) => {
                  const num = typeof value === 'number' ? value : Number(value ?? 0);
                  return formatNum(num, 4);
                }}
                contentStyle={tooltipStyle}
              />
              <Legend wrapperStyle={{ fontSize: 12, color: tickColor }} />
              <Line
                type="monotone"
                dataKey="loss"
                name="Train Loss"
                stroke={isDark ? '#A78BFA' : '#7C3AED'}
                strokeWidth={2.25}
                dot={{ r: 2.5 }}
                isAnimationActive={false}
              />
              <Line
                type="monotone"
                dataKey="valLoss"
                name="Val Loss"
                stroke={isDark ? '#FB923C' : '#EA580C'}
                strokeWidth={2.25}
                strokeDasharray="4 3"
                dot={{ r: 2.5 }}
                isAnimationActive={false}
              />
            </LineChart>
          </ResponsiveContainer>
        </div>
      </div>
    </div>
  );
}

interface ConfusionMatrixGridProps {
  evaluation: EvaluationSummary;
}

export function ConfusionMatrixGrid({ evaluation }: ConfusionMatrixGridProps) {
  const { labels, confusionMatrix } = evaluation;
  const maxVal = Math.max(1, ...confusionMatrix.flat());

  return (
    <div className="overflow-x-auto">
      <div className="inline-block min-w-full">
        <div
          className="grid gap-1.5"
          style={{
            gridTemplateColumns: `minmax(88px, auto) repeat(${labels.length}, minmax(64px, 1fr))`,
          }}
        >
          <div className="flex items-end justify-end pr-2 pb-1 text-[11px] font-medium text-slate-500 dark:text-slate-400">
            True \ Pred
          </div>
          {labels.map((lbl) => (
            <div
              key={`col-${lbl}`}
              className="truncate px-1 pb-1 text-center text-[11.5px] font-semibold text-slate-700 dark:text-slate-300"
              title={lbl}
            >
              {lbl}
            </div>
          ))}

          {confusionMatrix.map((row, rIdx) => (
            <div key={`row-${labels[rIdx]}`} className="contents">
              <div
                className="flex items-center justify-end pr-2 text-[11.5px] font-semibold text-slate-700 dark:text-slate-300 truncate"
                title={labels[rIdx]}
              >
                {labels[rIdx]}
              </div>
              {row.map((val, cIdx) => {
                const intensity = val / maxVal;
                const isDiag = rIdx === cIdx;
                const bg =
                  val === 0
                    ? 'bg-slate-100/70 text-slate-400 dark:bg-slate-800/50 dark:text-slate-500'
                    : isDiag
                    ? intensity > 0.6
                      ? 'bg-teal-700 text-white dark:bg-teal-500 dark:text-slate-950'
                      : 'bg-teal-100 text-teal-950 dark:bg-teal-900/70 dark:text-teal-100'
                    : intensity > 0.4
                    ? 'bg-rose-600 text-white dark:bg-rose-500 dark:text-white'
                    : 'bg-rose-100 text-rose-900 dark:bg-rose-900/60 dark:text-rose-100';

                return (
                  <div
                    key={`cell-${rIdx}-${cIdx}`}
                    title={`Label asli: ${labels[rIdx]} · Prediksi: ${labels[cIdx]} · Jumlah: ${val}`}
                    className={`flex h-14 flex-col items-center justify-center rounded-md font-mono tabular-nums transition-transform hover:scale-[1.02] ${bg}`}
                  >
                    <span className="text-[15px] font-semibold leading-none">{val}</span>
                    <span className="mt-1 text-[10px] opacity-80">
                      {isDiag ? 'hit' : val > 0 ? 'err' : '—'}
                    </span>
                  </div>
                );
              })}
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}

interface ReportTableProps {
  evaluation: EvaluationSummary;
}

export function ClassificationReportTable({ evaluation }: ReportTableProps) {
  return (
    <div className="overflow-x-auto">
      <table className="w-full text-left border-collapse">
        <thead>
          <tr className="border-b border-slate-200 dark:border-slate-700 text-[11.5px] font-semibold text-slate-500 dark:text-slate-400">
            <th className="py-2.5 pr-4">Class</th>
            <th className="py-2.5 px-3 text-right">Precision</th>
            <th className="py-2.5 px-3 text-right">Recall</th>
            <th className="py-2.5 px-3 text-right">F1-Score</th>
            <th className="py-2.5 pl-3 text-right">Support</th>
          </tr>
        </thead>
        <tbody className="divide-y divide-slate-100 dark:divide-slate-800 text-[13px] font-mono tabular-nums">
          {evaluation.rows.map((row) => (
            <tr key={row.label} className="hover:bg-slate-50/70 dark:hover:bg-slate-800/50">
              <td className="py-2.5 pr-4 font-sans font-medium text-slate-900 dark:text-slate-100">
                {row.label}
              </td>
              <td className="py-2.5 px-3 text-right text-slate-700 dark:text-slate-300">
                {formatNum(row.precision, 4)}
              </td>
              <td className="py-2.5 px-3 text-right text-slate-700 dark:text-slate-300">
                {formatNum(row.recall, 4)}
              </td>
              <td className="py-2.5 px-3 text-right text-slate-900 dark:text-white font-semibold">
                {formatNum(row.f1, 4)}
              </td>
              <td className="py-2.5 pl-3 text-right text-slate-600 dark:text-slate-400">
                {row.support}
              </td>
            </tr>
          ))}
        </tbody>
        <tfoot className="border-t border-slate-200 dark:border-slate-700 bg-slate-50/60 dark:bg-slate-800/50 text-[12.5px] font-mono tabular-nums">
          <tr>
            <td className="py-2.5 pr-4 font-sans font-semibold text-slate-800 dark:text-slate-200">
              Accuracy
            </td>
            <td className="py-2.5 px-3 text-right text-slate-400">—</td>
            <td className="py-2.5 px-3 text-right text-slate-400">—</td>
            <td className="py-2.5 px-3 text-right font-semibold text-teal-700 dark:text-teal-300">
              {formatNum(evaluation.accuracy, 4)}
            </td>
            <td className="py-2.5 pl-3 text-right text-slate-700 dark:text-slate-300">
              {evaluation.totalSamples}
            </td>
          </tr>
          <tr className="border-t border-slate-100 dark:border-slate-800">
            <td className="py-2.5 pr-4 font-sans font-medium text-slate-700 dark:text-slate-300">
              Macro avg
            </td>
            <td className="py-2.5 px-3 text-right text-slate-700 dark:text-slate-300">
              {formatNum(evaluation.macroPrecision, 4)}
            </td>
            <td className="py-2.5 px-3 text-right text-slate-700 dark:text-slate-300">
              {formatNum(evaluation.macroRecall, 4)}
            </td>
            <td className="py-2.5 px-3 text-right font-medium text-slate-900 dark:text-white">
              {formatNum(evaluation.macroF1, 4)}
            </td>
            <td className="py-2.5 pl-3 text-right text-slate-700 dark:text-slate-300">
              {evaluation.totalSamples}
            </td>
          </tr>
        </tfoot>
      </table>
    </div>
  );
}

interface DistributionBarChartProps {
  data: Array<{ label: string; count: number; color?: string }>;
  height?: number;
}

export function DistributionBarChart({ data, height = 190 }: DistributionBarChartProps) {
  const { isDark } = useTheme();
  const palette = isDark
    ? ['#60A5FA', '#2DD4BF', '#FBBF24', '#FB7185', '#A78BFA']
    : ['#2563EB', '#0D9488', '#D97706', '#E11D48', '#7C3AED'];
  return (
    <div style={{ height }} className="w-full">
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={data} margin={{ top: 8, right: 8, left: -16, bottom: 0 }}>
          <CartesianGrid
            strokeDasharray="3 3"
            stroke={isDark ? '#24324E' : '#E2E8F0'}
            vertical={false}
          />
          <XAxis
            dataKey="label"
            tick={{ fontSize: 11.5, fill: isDark ? '#CBD5E1' : '#334155' }}
            stroke={isDark ? '#33466A' : '#CBD5E1'}
          />
          <YAxis
            tick={{ fontSize: 11, fill: isDark ? '#A5B4CF' : '#475569' }}
            stroke={isDark ? '#33466A' : '#CBD5E1'}
            allowDecimals={false}
          />
          <Tooltip
            contentStyle={{
              fontSize: 12,
              borderRadius: 8,
              backgroundColor: isDark ? '#131C32' : '#FFFFFF',
              border: `1px solid ${isDark ? '#33466A' : '#CBD5E1'}`,
              color: isDark ? '#F1F5F9' : '#0F172A',
            }}
          />
          <Bar dataKey="count" radius={[4, 4, 0, 0]} isAnimationActive={false}>
            {data.map((entry, idx) => (
              <Cell key={entry.label} fill={entry.color ?? palette[idx % palette.length]} />
            ))}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}
