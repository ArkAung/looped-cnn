import React, { createContext, useContext, useEffect, useState } from 'react';
import type { Lang } from '../i18n/helpers';

export interface MathDrawerContent {
  title: string;
  body: React.ReactNode;
}

interface ExplainerContextValue {
  lang: Lang;
  setLang: (lang: Lang) => void;
  isMy: boolean;
  selectedSampleIdx: number;
  setSelectedSampleIdx: (idx: number) => void;
  glossaryOpen: boolean;
  glossaryQuery: string;
  openGlossary: (termOrQuery?: string) => void;
  closeGlossary: () => void;
  setGlossaryQuery: (q: string) => void;
  mathDrawer: MathDrawerContent | null;
  openMathDrawer: (content: MathDrawerContent) => void;
  closeMathDrawer: () => void;
  activeSection: string;
  setActiveSection: (id: string) => void;
  exploredSections: string[];
  markExplored: (sectionId: string) => void;
}

const LANG_STORAGE_KEY = 'looped-vision-lang';
const EN_TITLE = 'Depth Through Time: Inside Looped Vision Models';
const MY_TITLE = 'Looped Vision Architectures: လက်တွေ့စမ်းသပ် ရှင်းလင်းချက်';

function getInitialLang(): Lang {
  if (typeof window === 'undefined') {
    return 'en';
  }
  try {
    const param = new URLSearchParams(window.location.search).get('lang');
    if (param === 'my' || param === 'en') {
      return param;
    }
  } catch {
    // Ignore URL parsing errors.
  }
  try {
    const stored = window.localStorage.getItem(LANG_STORAGE_KEY);
    if (stored === 'my' || stored === 'en') {
      return stored;
    }
  } catch {
    // Ignore storage access errors.
  }
  return 'en';
}

const ExplainerContext = createContext<ExplainerContextValue | null>(null);

export const ExplainerProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const [lang, setLang] = useState<Lang>(getInitialLang);
  // Sample 1 (English springer) flips wrong -> right on both Looped CNN and Looped ViT.
  const [selectedSampleIdx, setSelectedSampleIdx] = useState(1);
  const [glossaryOpen, setGlossaryOpen] = useState(false);
  const [glossaryQuery, setGlossaryQuery] = useState('');
  const [mathDrawer, setMathDrawer] = useState<MathDrawerContent | null>(null);
  const [activeSection, setActiveSection] = useState('sec-fold');
  const [exploredSections, setExploredSections] = useState<string[]>([]);

  useEffect(() => {
    if (typeof document !== 'undefined') {
      document.documentElement.lang = lang;
      document.title = lang === 'my' ? MY_TITLE : EN_TITLE;
    }
    if (typeof window === 'undefined') {
      return;
    }
    try {
      window.localStorage.setItem(LANG_STORAGE_KEY, lang);
    } catch {
      // Ignore storage access errors.
    }
    try {
      const url = new URL(window.location.href);
      if (lang === 'my') {
        url.searchParams.set('lang', 'my');
      } else {
        url.searchParams.delete('lang');
      }
      const next = `${url.pathname}${url.search}${url.hash}`;
      const current = `${window.location.pathname}${window.location.search}${window.location.hash}`;
      if (next !== current) {
        window.history.replaceState(window.history.state, '', next);
      }
    } catch {
      // Ignore history API restrictions.
    }
  }, [lang]);

  const openGlossary = (termOrQuery?: string) => {
    setMathDrawer(null);
    setGlossaryQuery(termOrQuery ?? '');
    setGlossaryOpen(true);
  };

  const closeGlossary = () => setGlossaryOpen(false);

  const openMathDrawer = (content: MathDrawerContent) => {
    setGlossaryOpen(false);
    setMathDrawer(content);
  };

  const closeMathDrawer = () => setMathDrawer(null);

  const markExplored = (sectionId: string) => {
    setExploredSections((prev) => (prev.includes(sectionId) ? prev : [...prev, sectionId]));
  };

  return (
    <ExplainerContext.Provider
      value={{
        lang,
        setLang,
        isMy: lang === 'my',
        selectedSampleIdx,
        setSelectedSampleIdx,
        glossaryOpen,
        glossaryQuery,
        openGlossary,
        closeGlossary,
        setGlossaryQuery,
        mathDrawer,
        openMathDrawer,
        closeMathDrawer,
        activeSection,
        setActiveSection,
        exploredSections,
        markExplored,
      }}
    >
      {children}
    </ExplainerContext.Provider>
  );
};

export function useExplainer(): ExplainerContextValue {
  const ctx = useContext(ExplainerContext);
  if (!ctx) {
    throw new Error('useExplainer must be used inside ExplainerProvider');
  }
  return ctx;
}
