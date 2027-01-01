import React, { createContext, useContext, useState } from 'react';

export interface MathDrawerContent {
  title: string;
  body: React.ReactNode;
}

interface ExplainerContextValue {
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

const ExplainerContext = createContext<ExplainerContextValue | null>(null);

export const ExplainerProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  // Sample 1 (English springer) flips wrong -> right on both Looped CNN and Looped ViT.
  const [selectedSampleIdx, setSelectedSampleIdx] = useState(1);
  const [glossaryOpen, setGlossaryOpen] = useState(false);
  const [glossaryQuery, setGlossaryQuery] = useState('');
  const [mathDrawer, setMathDrawer] = useState<MathDrawerContent | null>(null);
  const [activeSection, setActiveSection] = useState('sec-fold');
  const [exploredSections, setExploredSections] = useState<string[]>([]);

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
