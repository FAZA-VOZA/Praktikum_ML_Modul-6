import {
  FlaskConical,
  Image as ImageIcon,
  LayoutGrid,
  MessageSquareText,
  TableProperties,
  X,
} from 'lucide-react';
import type { NavTab } from '../types/ml';

interface SidebarProps {
  activeTab: NavTab;
  onSelect: (tab: NavTab) => void;
  mobileOpen: boolean;
  onCloseMobile: () => void;
}

interface NavItem {
  id: NavTab;
  label: string;
  icon: typeof LayoutGrid;
  activeClass: string;
  idleIconClass: string;
  idleHoverClass: string;
}

const PRIMARY_ITEMS: NavItem[] = [
  {
    id: 'overview',
    label: 'Ringkasan',
    icon: LayoutGrid,
    activeClass:
      'bg-indigo-600 text-white shadow-sm dark:bg-indigo-500 dark:text-white',
    idleIconClass: 'text-indigo-500 dark:text-indigo-400',
    idleHoverClass: 'hover:bg-indigo-50 hover:text-indigo-900 dark:hover:bg-indigo-950/60 dark:hover:text-indigo-200',
  },
  {
    id: 'image',
    label: 'Image Lab',
    icon: ImageIcon,
    activeClass:
      'bg-blue-600 text-white shadow-sm dark:bg-blue-500 dark:text-white',
    idleIconClass: 'text-blue-500 dark:text-blue-400',
    idleHoverClass: 'hover:bg-blue-50 hover:text-blue-900 dark:hover:bg-blue-950/60 dark:hover:text-blue-200',
  },
  {
    id: 'text',
    label: 'Text Lab',
    icon: MessageSquareText,
    activeClass:
      'bg-teal-700 text-white shadow-sm dark:bg-teal-500 dark:text-slate-950',
    idleIconClass: 'text-teal-600 dark:text-teal-400',
    idleHoverClass: 'hover:bg-teal-50 hover:text-teal-900 dark:hover:bg-teal-950/60 dark:hover:text-teal-200',
  },
  {
    id: 'tabular',
    label: 'Tabular Lab',
    icon: TableProperties,
    activeClass:
      'bg-amber-600 text-white shadow-sm dark:bg-amber-400 dark:text-slate-950',
    idleIconClass: 'text-amber-600 dark:text-amber-400',
    idleHoverClass: 'hover:bg-amber-50 hover:text-amber-900 dark:hover:bg-amber-950/60 dark:hover:text-amber-200',
  },
];

const EXTRA_ITEMS: NavItem[] = [
  {
    id: 'bonus',
    label: 'Bonus Benchmark',
    icon: FlaskConical,
    activeClass:
      'bg-rose-600 text-white shadow-sm dark:bg-rose-500 dark:text-white',
    idleIconClass: 'text-rose-500 dark:text-rose-400',
    idleHoverClass: 'hover:bg-rose-50 hover:text-rose-900 dark:hover:bg-rose-950/60 dark:hover:text-rose-200',
  },
];

export function Sidebar({ activeTab, onSelect, mobileOpen, onCloseMobile }: SidebarProps) {
  const handlePick = (tab: NavTab) => {
    onSelect(tab);
    onCloseMobile();
  };

  const renderGroup = (title: string, items: NavItem[]) => (
    <div className="space-y-1">
      <p className="px-3 pb-1.5 text-[11px] font-semibold tracking-wide text-slate-500 dark:text-slate-400">
        {title}
      </p>
      {items.map((item) => {
        const Icon = item.icon;
        const active = activeTab === item.id;
        return (
          <button
            key={item.id}
            type="button"
            onClick={() => handlePick(item.id)}
            className={`group flex w-full items-center gap-3 rounded-lg px-3 py-2.5 text-left text-[13.5px] font-medium transition-colors whitespace-nowrap ${
              active
                ? item.activeClass
                : `text-slate-700 dark:text-slate-300 ${item.idleHoverClass}`
            }`}
          >
            <Icon
              className={`h-4 w-4 shrink-0 ${
                active ? 'text-current' : item.idleIconClass
              }`}
            />
            <span className="truncate">{item.label}</span>
          </button>
        );
      })}
    </div>
  );

  const navContent = (
    <div className="flex h-full flex-col bg-white/95 border-r border-slate-200/80 dark:bg-[#0F1629]/95 dark:border-slate-700/60 transition-colors">
      <div className="flex h-16 items-center justify-between px-5 border-b border-slate-200/80 dark:border-slate-700/60">
        <button
          type="button"
          onClick={() => handlePick('overview')}
          className="flex items-center gap-2.5 text-left whitespace-nowrap shrink-0 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500 rounded"
        >
          <span
            aria-hidden="true"
            className="grid h-6 w-6 grid-cols-2 grid-rows-2 gap-0.5 shrink-0"
          >
            <span className="rounded-[2px] bg-blue-500" />
            <span className="rounded-[2px] bg-teal-500" />
            <span className="rounded-[2px] bg-amber-500" />
            <span className="rounded-[2px] bg-rose-500" />
          </span>
          <span className="font-display text-[16px] font-bold tracking-tight text-slate-900 dark:text-white">
            Module 5 Studio
          </span>
        </button>
        <button
          type="button"
          onClick={onCloseMobile}
          className="rounded-md p-1.5 text-slate-500 hover:bg-slate-100 hover:text-slate-800 dark:text-slate-400 dark:hover:bg-slate-800 dark:hover:text-white lg:hidden"
          aria-label="Tutup menu navigasi"
        >
          <X className="h-4 w-4" />
        </button>
      </div>

      <nav className="flex-1 overflow-y-auto px-3 py-5 space-y-6" aria-label="Utama">
        {renderGroup('Model', PRIMARY_ITEMS)}
        <div className="h-px bg-slate-200/70 dark:bg-slate-800 mx-2" />
        {renderGroup('Eksperimen', EXTRA_ITEMS)}
      </nav>

      <div className="border-t border-slate-200/80 dark:border-slate-700/60 px-5 py-4">
        <p className="text-[12px] text-slate-500 dark:text-slate-400">
          TensorFlow.js · Seed 42
        </p>
      </div>
    </div>
  );

  return (
    <>
      <aside className="hidden lg:fixed lg:inset-y-0 lg:left-0 lg:z-30 lg:block lg:w-[240px]">
        {navContent}
      </aside>

      {mobileOpen && (
        <div className="fixed inset-0 z-50 flex lg:hidden">
          <button
            type="button"
            className="fixed inset-0 bg-slate-900/50"
            aria-label="Tutup navigasi"
            onClick={onCloseMobile}
          />
          <aside className="relative z-10 h-full w-[252px] max-w-[82vw]">
            {navContent}
          </aside>
        </div>
      )}
    </>
  );
}
