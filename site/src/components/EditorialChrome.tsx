import React, { useEffect, useMemo, useState } from 'react';
import { BookOpen, ChevronDown, List, Search, X } from 'lucide-react';
import { useExplainer } from '../context/ExplainerContext';
import { GLOSSARY, findGlossaryEntry } from '../data/glossary';
import { Tex } from './Math';

export interface NavItem {
  id: string;
  short: string;
  label: string;
}

export const TopNavBar: React.FC<{ items: NavItem[] }> = ({ items }) => {
  const { activeSection, openGlossary } = useExplainer();
  const [menuOpen, setMenuOpen] = useState(false);
  const [progress, setProgress] = useState(0);

  useEffect(() => {
    const onScroll = () => {
      const h = document.documentElement.scrollHeight - window.innerHeight;
      setProgress(h > 0 ? Math.min(1, Math.max(0, window.scrollY / h)) : 0);
    };
    window.addEventListener('scroll', onScroll, { passive: true });
    onScroll();
    return () => window.removeEventListener('scroll', onScroll);
  }, []);

  const current = items.find((i) => i.id === activeSection) ?? items[0];

  return (
    <header className="top-nav">
      <div className="top-nav-inner">
        <div style={{ display: 'flex', alignItems: 'center', gap: 14, minWidth: 0 }}>
          <a href="#top" className="top-nav-brand">
            Looped Vision
          </a>
          <div style={{ position: 'relative' }}>
            <button
              type="button"
              className="top-nav-btn"
              onClick={() => setMenuOpen((o) => !o)}
              aria-expanded={menuOpen}
            >
              <List size={13} />
              <span className="top-nav-crumb">{current?.label ?? 'Contents'}</span>
              <ChevronDown size={12} />
            </button>
            {menuOpen && (
              <div className="top-nav-menu" role="menu">
                {items.map((it) => (
                  <a
                    key={it.id}
                    href={`#${it.id}`}
                    className={it.id === activeSection ? 'active' : undefined}
                    onClick={() => setMenuOpen(false)}
                  >
                    <span className="top-nav-short">{it.short}</span>
                    <span>{it.label}</span>
                  </a>
                ))}
              </div>
            )}
          </div>
        </div>
        <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
          <button type="button" className="top-nav-btn" onClick={() => openGlossary('')}>
            <BookOpen size={13} />
            <span>Glossary</span>
          </button>
        </div>
      </div>
      <div className="top-nav-progress" style={{ width: `${(progress * 100).toFixed(1)}%` }} />
    </header>
  );
};

export const Term: React.FC<{ id: string; children: React.ReactNode }> = ({ id, children }) => {
  const { openGlossary } = useExplainer();
  const entry = findGlossaryEntry(id);
  return (
    <button
      type="button"
      className="glossary-term"
      onClick={() => openGlossary(entry?.term ?? id)}
      title={entry ? `${entry.term}: click to open glossary` : 'Open glossary'}
    >
      {children}
    </button>
  );
};

export const GlossaryDrawer: React.FC = () => {
  const { glossaryOpen, closeGlossary, glossaryQuery, setGlossaryQuery } = useExplainer();

  useEffect(() => {
    if (!glossaryOpen) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') closeGlossary();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [glossaryOpen, closeGlossary]);

  const filtered = useMemo(() => {
    const q = glossaryQuery.trim().toLowerCase();
    if (!q) return GLOSSARY;
    return GLOSSARY.filter(
      (g) =>
        g.term.toLowerCase().includes(q) ||
        g.definition.toLowerCase().includes(q) ||
        (g.aliases ?? []).some((a) => a.toLowerCase().includes(q))
    );
  }, [glossaryQuery]);

  if (!glossaryOpen) return null;

  return (
    <div className="drawer-backdrop" onClick={closeGlossary} role="presentation">
      <aside
        className="drawer-panel"
        onClick={(e) => e.stopPropagation()}
        role="dialog"
        aria-label="Glossary"
      >
        <div className="drawer-head">
          <div>
            <div className="drawer-kicker">Reference Glossary</div>
            <div className="drawer-title">{GLOSSARY.length} core concepts</div>
          </div>
          <button type="button" className="icon-btn" onClick={closeGlossary} aria-label="Close glossary">
            <X size={16} />
          </button>
        </div>

        <div className="drawer-search-wrap">
          <Search size={14} color="#6d6e76" />
          <input
            type="text"
            value={glossaryQuery}
            onChange={(e) => setGlossaryQuery(e.target.value)}
            placeholder="Find a term or symbol..."
            aria-label="Search glossary"
            autoFocus
          />
          {glossaryQuery && (
            <button type="button" className="icon-btn" onClick={() => setGlossaryQuery('')} aria-label="Clear search">
              <X size={13} />
            </button>
          )}
        </div>

        <div className="drawer-body">
          {filtered.length === 0 ? (
            <div style={{ color: 'var(--ink-muted)', fontSize: 13 }}>No matching terms found.</div>
          ) : (
            filtered.map((entry) => (
              <div key={entry.id} className="glossary-item">
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'baseline', gap: 10 }}>
                  <strong>{entry.term}</strong>
                  {entry.symbol && (
                    <span style={{ fontSize: 12.5, color: 'var(--c-looped)' }}>
                      <Tex tex={entry.symbol} />
                    </span>
                  )}
                </div>
                <p>{entry.definition}</p>
                <a
                  href={`#${entry.sectionId}`}
                  onClick={closeGlossary}
                  className="glossary-jump"
                >
                  See in {entry.sectionLabel} →
                </a>
              </div>
            ))
          )}
        </div>
      </aside>
    </div>
  );
};

export const MathDrawerPanel: React.FC = () => {
  const { mathDrawer, closeMathDrawer } = useExplainer();

  useEffect(() => {
    if (!mathDrawer) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') closeMathDrawer();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [mathDrawer, closeMathDrawer]);

  if (!mathDrawer) return null;

  return (
    <div className="drawer-backdrop" onClick={closeMathDrawer} role="presentation">
      <aside
        className="drawer-panel"
        onClick={(e) => e.stopPropagation()}
        role="dialog"
        aria-label={mathDrawer.title}
      >
        <div className="drawer-head">
          <div>
            <div className="drawer-kicker">Equations &amp; Details</div>
            <div className="drawer-title">{mathDrawer.title}</div>
          </div>
          <button type="button" className="icon-btn" onClick={closeMathDrawer} aria-label="Close equations drawer">
            <X size={16} />
          </button>
        </div>
        <div className="drawer-body math-drawer-body">{mathDrawer.body}</div>
      </aside>
    </div>
  );
};

export const MathDrawerTrigger: React.FC<{
  label: string;
  title: string;
  children: React.ReactNode;
}> = ({ label, title, children }) => {
  const { openMathDrawer } = useExplainer();
  return (
    <button
      type="button"
      className="math-drawer-btn"
      onClick={() => openMathDrawer({ title, body: children })}
    >
      + {label}
    </button>
  );
};

export interface PredictOption {
  id: string;
  label: string;
  feedback: string;
  isRight?: boolean;
}

export const PredictGate: React.FC<{
  prompt: string;
  options: PredictOption[];
  onReveal?: (optionId: string) => void;
}> = ({ prompt, options, onReveal }) => {
  const [picked, setPicked] = useState<string | null>(null);
  const chosen = options.find((o) => o.id === picked);

  return (
    <div className="predict-gate">
      <div className="predict-kicker">Predict before testing</div>
      <div className="predict-prompt">{prompt}</div>
      <div className="predict-options">
        {options.map((opt) => (
          <button
            key={opt.id}
            type="button"
            className={`predict-opt ${picked === opt.id ? (opt.isRight ? 'right' : 'picked') : ''}`}
            onClick={() => {
              setPicked(opt.id);
              onReveal?.(opt.id);
            }}
          >
            {opt.label}
          </button>
        ))}
      </div>
      {chosen && (
        <div className="predict-feedback">
          <strong>{chosen.isRight ? 'Right intuition: ' : 'Interesting guess: '}</strong>
          {chosen.feedback}
        </div>
      )}
    </div>
  );
};

export const EditorialStage: React.FC<{
  id?: string;
  label: string;
  title: string;
  controls?: React.ReactNode;
  caption?: React.ReactNode;
  children: React.ReactNode;
}> = ({ id, label, title, controls, caption, children }) => (
  <figure className="editorial-stage" id={id}>
    <div className="editorial-stage-head">
      <div className="editorial-stage-heading">
        <span className="editorial-stage-label">{label}</span>
        <span className="editorial-stage-title">{title}</span>
      </div>
      {controls && <div className="ctrl-row">{controls}</div>}
    </div>
    <div className="editorial-stage-body">{children}</div>
    {caption && <figcaption className="editorial-stage-caption">{caption}</figcaption>}
  </figure>
);
