/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import { useState } from 'react';
import { Menu, Moon, Sun } from 'lucide-react';
import { BonusLabView } from './components/BonusLabView';
import { ImageLabView } from './components/ImageLabView';
import { OverviewView } from './components/OverviewView';
import { Sidebar } from './components/Sidebar';
import { TabularLabView } from './components/TabularLabView';
import { TextLabView } from './components/TextLabView';
import { useTheme } from './context/ThemeContext';
import type { NavTab } from './types/ml';

const BREADCRUMB_MAP: Record<NavTab, { label: string; dot: string; text: string }> = {
  overview: {
    label: 'Ringkasan',
    dot: 'bg-indigo-500',
    text: 'text-indigo-700 dark:text-indigo-300',
  },
  image: {
    label: 'Image Classification',
    dot: 'bg-blue-500',
    text: 'text-blue-700 dark:text-blue-300',
  },
  text: {
    label: 'Text Classification',
    dot: 'bg-teal-500',
    text: 'text-teal-700 dark:text-teal-300',
  },
  tabular: {
    label: 'Tabular Classification',
    dot: 'bg-amber-500',
    text: 'text-amber-700 dark:text-amber-300',
  },
  bonus: {
    label: 'Bonus Benchmark',
    dot: 'bg-rose-500',
    text: 'text-rose-700 dark:text-rose-300',
  },
};

export default function App() {
  const [activeTab, setActiveTab] = useState<NavTab>('overview');
  const [mobileOpen, setMobileOpen] = useState(false);
  const { isDark, toggleTheme } = useTheme();
  const crumb = BREADCRUMB_MAP[activeTab];

  return (
    <div className="min-h-screen studio-canvas text-slate-900 dark:text-slate-100 transition-colors">
      <Sidebar
        activeTab={activeTab}
        onSelect={setActiveTab}
        mobileOpen={mobileOpen}
        onCloseMobile={() => setMobileOpen(false)}
      />

      <div className="lg:pl-[240px] flex min-h-screen flex-col">
        <header className="sticky top-0 z-20 border-b border-slate-200/80 bg-white/85 backdrop-blur-md dark:border-slate-700/60 dark:bg-[#0F1629]/85">
          <div
            aria-hidden="true"
            className="h-[3px] w-full bg-gradient-to-r from-indigo-500 via-teal-500 to-rose-500"
          />
          <div className="flex h-[61px] items-center justify-between gap-4 px-4 sm:px-6 lg:px-8">
            <div className="flex min-w-0 items-center gap-3">
              <button
                type="button"
                onClick={() => setMobileOpen(true)}
                className="rounded-lg p-2 text-slate-600 hover:bg-indigo-50 hover:text-indigo-700 dark:text-slate-300 dark:hover:bg-slate-800 dark:hover:text-white lg:hidden shrink-0"
                aria-label="Buka menu navigasi"
              >
                <Menu className="h-5 w-5" />
              </button>
              <div className="flex min-w-0 items-center gap-2 text-[13.5px]">
                <span className="hidden sm:inline text-slate-500 dark:text-slate-400 whitespace-nowrap shrink-0">
                  Modul 5
                </span>
                <span className="hidden sm:inline text-slate-300 dark:text-slate-600" aria-hidden="true">
                  /
                </span>
                <span className={`truncate font-semibold ${crumb.text}`}>
                  {crumb.label}
                </span>
              </div>
            </div>

            <div className="flex items-center gap-2.5 shrink-0">
              <button
                type="button"
                onClick={toggleTheme}
                aria-label={isDark ? 'Ganti ke tema terang' : 'Ganti ke tema gelap'}
                title={isDark ? 'Tema terang' : 'Tema gelap'}
                className="inline-flex h-9 items-center gap-1.5 rounded-lg border border-slate-200/90 bg-white px-3 text-[12.5px] font-medium text-slate-700 transition-colors hover:border-indigo-300 hover:bg-indigo-50/70 hover:text-indigo-800 dark:border-slate-700 dark:bg-[#172036] dark:text-slate-200 dark:hover:border-amber-400/50 dark:hover:bg-[#1E2A45] whitespace-nowrap shrink-0"
              >
                {isDark ? (
                  <Sun className="h-4 w-4 text-amber-300" />
                ) : (
                  <Moon className="h-4 w-4 text-indigo-600" />
                )}
                <span className="hidden sm:inline">{isDark ? 'Terang' : 'Gelap'}</span>
              </button>

              {activeTab !== 'bonus' && (
                <button
                  type="button"
                  onClick={() => setActiveTab('bonus')}
                  className="h-9 rounded-lg bg-rose-600 px-3.5 text-[12.5px] font-semibold text-white shadow-sm transition-colors hover:bg-rose-700 dark:bg-rose-500 dark:hover:bg-rose-400 whitespace-nowrap shrink-0"
                >
                  Bonus Lab
                </button>
              )}
            </div>
          </div>
        </header>

        <main className="mx-auto w-full max-w-[1160px] flex-1 px-4 py-6 sm:px-6 lg:px-8 lg:py-8">
          {activeTab === 'overview' && <OverviewView onNavigate={setActiveTab} />}
          {activeTab === 'image' && <ImageLabView />}
          {activeTab === 'text' && <TextLabView />}
          {activeTab === 'tabular' && <TabularLabView />}
          {activeTab === 'bonus' && <BonusLabView />}
        </main>
      </div>
    </div>
  );
}
