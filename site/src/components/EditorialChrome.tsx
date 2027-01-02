import React, { useEffect, useId, useMemo, useRef, useState } from 'react';
import { BookOpen, Check, ChevronDown, ExternalLink, Github, Lightbulb, Menu, Search, X } from 'lucide-react';
import { useExplainer } from '../context/ExplainerContext';
import { pick } from '../i18n/helpers';
import { GLOSSARY, findGlossaryEntry } from '../data/glossary';
import { REFERENCES, findReference } from '../data/references';
import { Tex } from './Math';

export interface NavItem {
  id: string;
  short: string;
  label: string;
}

const REPO_URL = 'https://github.com/ArkAung/looped-cnn';
const COLAB_BASE = 'https://colab.research.google.com/github/ArkAung/looped-cnn/blob/main/notebooks';

export const BrandMark: React.FC = () => (
  <svg width="26" height="26" viewBox="0 0 28 28" aria-hidden="true" style={{ flexShrink: 0 }}>
    <rect x="2" y="2" width="24" height="24" rx="7" fill="#eff4ff" stroke="#1d4ed8" strokeWidth="1.6" />
    <path
      d="M19 14a5 5 0 1 1-1.46-3.54"
      fill="none"
      stroke="#1d4ed8"
      strokeWidth="2.1"
      strokeLinecap="round"
    />
    <path d="M18.6 7.5l.6 3.5-3.4-.5" fill="none" stroke="#1d4ed8" strokeWidth="1.9" strokeLinecap="round" strokeLinejoin="round" />
    <circle cx="14" cy="14" r="1.8" fill="#15803d" />
  </svg>
);

export const LangToggle: React.FC = () => {
  const { lang, setLang } = useExplainer();
  return (
    <div className="lang-toggle" role="group" aria-label={pick(lang, 'Language', 'ဘာသာစကား')}>
      <button
        type="button"
        className={`lang-toggle-btn ${lang === 'en' ? 'active' : ''}`}
        aria-pressed={lang === 'en'}
        onClick={() => setLang('en')}
      >
        EN
      </button>
      <button
        type="button"
        className={`lang-toggle-btn ${lang === 'my' ? 'active' : ''}`}
        aria-pressed={lang === 'my'}
        onClick={() => setLang('my')}
      >
        မြန်မာ
      </button>
    </div>
  );
};

export const SidebarNav: React.FC<{
  items: NavItem[];
  mobileOpen: boolean;
  onCloseMobile: () => void;
}> = ({ items, mobileOpen, onCloseMobile }) => {
  const { lang, activeSection, exploredSections, openGlossary } = useExplainer();

  useEffect(() => {
    if (!mobileOpen) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onCloseMobile();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [mobileOpen, onCloseMobile]);

  const content = (
    <div className="sidebar-inner">
      <div className="sidebar-brand-row">
        <a href="#top" className="sidebar-brand" onClick={onCloseMobile}>
          <BrandMark />
          <span>Looped Vision</span>
        </a>
        {mobileOpen && (
          <button
            type="button"
            className="icon-btn"
            onClick={onCloseMobile}
            aria-label={pick(lang, 'Close navigation', 'မာတိကာ ပိတ်ရန်')}
          >
            <X size={16} />
          </button>
        )}
      </div>

      <div className="sidebar-kicker">
        <span>{pick(lang, 'Contents', 'အခန်းများ')}</span>
        <span className="tabular">
          {pick(
            lang,
            `${exploredSections.length}/${items.length} explored`,
            `${exploredSections.length}/${items.length} ဖတ်ပြီး`
          )}
        </span>
      </div>

      <nav aria-label={pick(lang, 'Section contents', 'အခန်း မာတိကာ')} className="sidebar-nav-list">
        {items.map((it) => {
          const isActive = it.id === activeSection;
          const isDone = exploredSections.includes(it.id);
          return (
            <a
              key={it.id}
              href={`#${it.id}`}
              className={`sidebar-link ${isActive ? 'active' : ''}`}
              onClick={onCloseMobile}
            >
              <span className="sidebar-num">{it.short}</span>
              <span className="sidebar-label">{it.label}</span>
              {isDone && (
                <span
                  className="sidebar-done"
                  title={pick(lang, 'Explored', 'ဖတ်ပြီး')}
                  aria-label={pick(lang, 'Explored', 'ဖတ်ပြီး')}
                >
                  <Check size={11} strokeWidth={2.5} />
                </span>
              )}
            </a>
          );
        })}
      </nav>

      <div className="sidebar-foot">
        <LangToggle />
        <button
          type="button"
          className="sidebar-foot-btn"
          onClick={() => {
            onCloseMobile();
            openGlossary('');
          }}
        >
          <BookOpen size={13} />
          <span>
            {pick(
              lang,
              `Glossary (${GLOSSARY.length} terms)`,
              `ဝေါဟာရအဘိဓာန် (${GLOSSARY.length} ခု)`
            )}
          </span>
        </button>
        <a href={REPO_URL} target="_blank" rel="noreferrer" className="sidebar-foot-link">
          <Github size={13} />
          <span>{pick(lang, 'Source code', 'Source code')}</span>
          <ExternalLink size={10} />
        </a>
        <a
          href={`${COLAB_BASE}/01_act1_imagenette.ipynb`}
          target="_blank"
          rel="noreferrer"
          className="sidebar-foot-link"
        >
          <span>{pick(lang, 'Colab notebooks', 'Colab notebook များ')}</span>
          <ExternalLink size={10} />
        </a>
      </div>
    </div>
  );

  return (
    <>
      <aside className="sidebar-desktop" aria-label={pick(lang, 'Section navigation', 'အခန်း လမ်းညွှန်')}>
        {content}
      </aside>
      {mobileOpen && (
        <div className="sidebar-backdrop" onClick={onCloseMobile} role="presentation">
          <aside
            className="sidebar-drawer"
            onClick={(e) => e.stopPropagation()}
            role="dialog"
            aria-label={pick(lang, 'Sections', 'အခန်းများ')}
          >
            {content}
          </aside>
        </div>
      )}
    </>
  );
};

export const TopNavBar: React.FC<{
  items: NavItem[];
  onOpenMobileSidebar: () => void;
}> = ({ items, onOpenMobileSidebar }) => {
  const { lang, activeSection, openGlossary } = useExplainer();
  const [menuOpen, setMenuOpen] = useState(false);
  const [progress, setProgress] = useState(0);
  const menuWrapRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    const onScroll = () => {
      const h = document.documentElement.scrollHeight - window.innerHeight;
      setProgress(h > 0 ? Math.min(1, Math.max(0, window.scrollY / h)) : 0);
    };
    window.addEventListener('scroll', onScroll, { passive: true });
    onScroll();
    return () => window.removeEventListener('scroll', onScroll);
  }, []);

  useEffect(() => {
    if (!menuOpen) return;
    const onClickOut = (e: MouseEvent) => {
      if (menuWrapRef.current && !menuWrapRef.current.contains(e.target as Node)) {
        setMenuOpen(false);
      }
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setMenuOpen(false);
    };
    window.addEventListener('mousedown', onClickOut);
    window.addEventListener('keydown', onKey);
    return () => {
      window.removeEventListener('mousedown', onClickOut);
      window.removeEventListener('keydown', onKey);
    };
  }, [menuOpen]);

  const currentIdx = Math.max(0, items.findIndex((i) => i.id === activeSection));
  const current = items[currentIdx] ?? items[0];

  return (
    <header className="top-nav">
      <div className="top-nav-inner">
        <div style={{ display: 'flex', alignItems: 'center', gap: 10, minWidth: 0 }}>
          <button
            type="button"
            className="top-nav-mobile-btn"
            onClick={onOpenMobileSidebar}
            aria-label={pick(lang, 'Open navigation', 'မာတိကာ ဖွင့်ရန်')}
          >
            <Menu size={16} />
          </button>
          <div ref={menuWrapRef} style={{ position: 'relative', minWidth: 0 }}>
            <button
              type="button"
              className="top-nav-btn"
              onClick={() => setMenuOpen((o) => !o)}
              aria-expanded={menuOpen}
              aria-haspopup="menu"
              style={{ minWidth: 0 }}
            >
              <span className="top-nav-short" style={{ color: 'var(--c-looped)', fontWeight: 600 }}>
                {current?.short}
              </span>
              <span style={{ color: 'var(--border-strong)' }}>/</span>
              <span className="top-nav-crumb">{current?.label ?? pick(lang, 'Contents', 'အခန်းများ')}</span>
              <ChevronDown size={12} style={{ flexShrink: 0 }} />
            </button>
            {menuOpen && (
              <div className="top-nav-menu" role="menu">
                {items.map((it) => (
                  <a
                    key={it.id}
                    href={`#${it.id}`}
                    role="menuitem"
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
        <div style={{ display: 'flex', alignItems: 'center', gap: 10, flexShrink: 0 }}>
          <LangToggle />
          <button type="button" className="top-nav-btn" onClick={() => openGlossary('')}>
            <BookOpen size={13} />
            <span>{pick(lang, 'Glossary', 'ဝေါဟာရ')}</span>
          </button>
          <span className="top-nav-step tabular">
            {currentIdx + 1} / {items.length}
          </span>
        </div>
      </div>
      <div className="top-nav-progress" style={{ width: `${(progress * 100).toFixed(1)}%` }} />
    </header>
  );
};

function computePopoverAlign(el: HTMLElement | null, popoverWidth = 320): 'left' | 'center' | 'right' {
  if (!el || typeof window === 'undefined') return 'center';
  const rect = el.getBoundingClientRect();
  const half = popoverWidth / 2;
  const center = rect.left + rect.width / 2;
  if (center - half < 16) return 'left';
  if (center + half > window.innerWidth - 16) return 'right';
  return 'center';
}

export const Term: React.FC<{ id: string; children: React.ReactNode }> = ({ id, children }) => {
  const { isMy, openGlossary } = useExplainer();
  const entry = findGlossaryEntry(id);
  const ref = entry?.refId ? findReference(entry.refId) : undefined;
  const [previewOpen, setPreviewOpen] = useState(false);
  const [align, setAlign] = useState<'left' | 'center' | 'right'>('center');
  const wrapRef = useRef<HTMLSpanElement | null>(null);
  const tooltipId = useId();

  useEffect(() => {
    if (!previewOpen) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setPreviewOpen(false);
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [previewOpen]);

  const showPreview = () => {
    if (!entry) return;
    setAlign(computePopoverAlign(wrapRef.current, 300));
    setPreviewOpen(true);
  };

  return (
    <span
      ref={wrapRef}
      className="term-wrap"
      onMouseEnter={showPreview}
      onMouseLeave={() => setPreviewOpen(false)}
    >
      <button
        type="button"
        className="glossary-term"
        aria-describedby={previewOpen && entry ? tooltipId : undefined}
        onFocus={showPreview}
        onBlur={() => setPreviewOpen(false)}
        onClick={() => {
          setPreviewOpen(false);
          openGlossary(entry?.term ?? id);
        }}
      >
        {children}
      </button>
      {previewOpen && entry && (
        <span id={tooltipId} role="tooltip" className={`term-tooltip align-${align}`}>
          <span className="term-tooltip-head">
            <strong>{entry.term}</strong>
            {entry.symbol && (
              <span className="term-tooltip-sym">
                <Tex tex={entry.symbol} />
              </span>
            )}
          </span>
          <span className="term-tooltip-def">{isMy ? entry.definitionMy : entry.definition}</span>
          <span className="term-tooltip-meta">
            <span>{isMy ? entry.sectionLabelMy : entry.sectionLabel}</span>
            {ref && <span>{ref.shortLabel}</span>}
          </span>
        </span>
      )}
    </span>
  );
};

export const Cite: React.FC<{ id: string; label?: string }> = ({ id, label }) => {
  const { lang, isMy } = useExplainer();
  const ref = findReference(id);
  const [open, setOpen] = useState(false);
  const [align, setAlign] = useState<'left' | 'center' | 'right'>('center');
  const wrapRef = useRef<HTMLSpanElement | null>(null);

  useEffect(() => {
    if (!open) return;
    const onClickOut = (e: MouseEvent) => {
      if (wrapRef.current && !wrapRef.current.contains(e.target as Node)) {
        setOpen(false);
      }
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setOpen(false);
    };
    window.addEventListener('mousedown', onClickOut);
    window.addEventListener('keydown', onKey);
    return () => {
      window.removeEventListener('mousedown', onClickOut);
      window.removeEventListener('keydown', onKey);
    };
  }, [open]);

  if (!ref) {
    return <span className="cite-chip">[{label ?? id}]</span>;
  }

  const toggle = () => {
    if (!open) {
      setAlign(computePopoverAlign(wrapRef.current, 330));
    }
    setOpen((o) => !o);
  };

  return (
    <span ref={wrapRef} className="cite-wrap">
      <button
        type="button"
        className={`cite-chip ${open ? 'open' : ''}`}
        onClick={toggle}
        aria-expanded={open}
        aria-haspopup="dialog"
        aria-label={pick(lang, `Citation: ${ref.shortLabel}`, `ကိုးကားချက်: ${ref.shortLabel}`)}
      >
        [{label ?? ref.shortLabel}]
      </button>
      {open && (
        <span className={`cite-popover align-${align}`} role="dialog" aria-label={ref.title}>
          <span className="cite-popover-head">
            <span className="cite-popover-venue">
              {ref.venue} · {ref.year}
            </span>
            <button
              type="button"
              className="icon-btn"
              onClick={() => setOpen(false)}
              aria-label={pick(lang, 'Close citation', 'ကိုးကားချက် ပိတ်ရန်')}
            >
              <X size={13} />
            </button>
          </span>
          <span className="cite-popover-title">{ref.title}</span>
          <span className="cite-popover-authors">{ref.authors}</span>
          <span className="cite-popover-note">{isMy ? ref.noteMy : ref.note}</span>
          <span className="cite-popover-foot">
            <a
              href={ref.url}
              target="_blank"
              rel="noreferrer"
              className="cite-popover-link"
            >
              <span>{pick(lang, 'Open source', 'မူရင်းဖွင့်ရန်')}</span>
              <ExternalLink size={11} />
            </a>
          </span>
        </span>
      )}
    </span>
  );
};

export const ReferencesList: React.FC<{ compact?: boolean }> = ({ compact = false }) => {
  const { isMy } = useExplainer();
  return (
    <ol className={`ref-list ${compact ? 'compact' : ''}`}>
      {REFERENCES.map((ref, idx) => (
        <li key={ref.id} id={`ref-${ref.id}`} className="ref-item">
          <span className="ref-num tabular">{String(idx + 1).padStart(2, '0')}</span>
          <div className="ref-body">
            <a href={ref.url} target="_blank" rel="noreferrer" className="ref-title-link">
              <span>{ref.title}</span>
              <ExternalLink size={11} style={{ flexShrink: 0 }} />
            </a>
            <div className="ref-meta">
              {ref.authors} ({ref.year}). {ref.venue}.
            </div>
            {!compact && <div className="ref-note">{isMy ? ref.noteMy : ref.note}</div>}
          </div>
        </li>
      ))}
    </ol>
  );
};

export const GlossaryDrawer: React.FC = () => {
  const { lang, isMy, glossaryOpen, closeGlossary, glossaryQuery, setGlossaryQuery } = useExplainer();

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
        g.id.toLowerCase().includes(q) ||
        g.term.toLowerCase().includes(q) ||
        g.definition.toLowerCase().includes(q) ||
        g.definitionMy.toLowerCase().includes(q) ||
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
        aria-label={pick(lang, 'Glossary', 'ဝေါဟာရအဘိဓာန်')}
      >
        <div className="drawer-head">
          <div>
            <div className="drawer-kicker">{pick(lang, 'Glossary', 'ဝေါဟာရအဘိဓာန်')}</div>
            <div className="drawer-title">
              {filtered.length === GLOSSARY.length
                ? pick(lang, `${GLOSSARY.length} terms`, `ဝေါဟာရ ${GLOSSARY.length} ခု`)
                : pick(
                    lang,
                    `Showing ${filtered.length} of ${GLOSSARY.length} terms`,
                    `စုစုပေါင်း ${GLOSSARY.length} ခုထဲက ${filtered.length} ခု ပြနေပါတယ်`
                  )}
            </div>
          </div>
          <button
            type="button"
            className="icon-btn"
            onClick={closeGlossary}
            aria-label={pick(lang, 'Close glossary', 'ဝေါဟာရအဘိဓာန် ပိတ်ရန်')}
          >
            <X size={16} />
          </button>
        </div>

        <div className="drawer-search-wrap">
          <Search size={14} color="#6b7280" />
          <input
            type="text"
            value={glossaryQuery}
            onChange={(e) => setGlossaryQuery(e.target.value)}
            placeholder={pick(lang, 'Filter terms or symbols', 'ဝေါဟာရ သို့မဟုတ် သင်္ကေတ ရှာရန်')}
            aria-label={pick(lang, 'Search glossary', 'ဝေါဟာရ ရှာဖွေရန်')}
            autoFocus
          />
          {glossaryQuery && (
            <button
              type="button"
              className="icon-btn"
              onClick={() => setGlossaryQuery('')}
              aria-label={pick(lang, 'Clear search', 'ရှာဖွေမှု ရှင်းရန်')}
            >
              <X size={13} />
            </button>
          )}
        </div>

        <div className="drawer-body">
          {filtered.length === 0 ? (
            <div style={{ color: 'var(--ink-muted)', fontSize: 13 }}>
              {pick(lang, 'No matching terms found.', 'ကိုက်ညီတဲ့ ဝေါဟာရ မတွေ့ပါ။')}
            </div>
          ) : (
            filtered.map((entry) => {
              const ref = entry.refId ? findReference(entry.refId) : undefined;
              return (
                <div key={entry.id} className="glossary-item">
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'baseline', gap: 10 }}>
                    <strong>{entry.term}</strong>
                    {entry.symbol && (
                      <span style={{ fontSize: 12.5, color: 'var(--c-looped)' }}>
                        <Tex tex={entry.symbol} />
                      </span>
                    )}
                  </div>
                  <p>{isMy ? entry.definitionMy : entry.definition}</p>
                  <div className="glossary-links">
                    <a href={`#${entry.sectionId}`} onClick={closeGlossary} className="glossary-jump">
                      {pick(lang, `See in ${entry.sectionLabel} →`, `${entry.sectionLabelMy} မှာ ကြည့်ရန် →`)}
                    </a>
                    {ref && (
                      <a
                        href={ref.url}
                        target="_blank"
                        rel="noreferrer"
                        className="glossary-ref-link"
                        title={ref.title}
                      >
                        <span>{ref.shortLabel}</span>
                        <ExternalLink size={10} />
                      </a>
                    )}
                  </div>
                </div>
              );
            })
          )}
        </div>
      </aside>
    </div>
  );
};

export const MathDrawerPanel: React.FC = () => {
  const { lang, mathDrawer, closeMathDrawer } = useExplainer();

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
            <div className="drawer-kicker">{pick(lang, 'Equations & Notation', 'ညီမျှခြင်းနဲ့ သင်္ကေတများ')}</div>
            <div className="drawer-title">{mathDrawer.title}</div>
          </div>
          <button
            type="button"
            className="icon-btn"
            onClick={closeMathDrawer}
            aria-label={pick(lang, 'Close equations drawer', 'ညီမျှခြင်း အကွက်ပိတ်ရန်')}
          >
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

export interface MissionItem {
  id: string;
  label: string;
  onClick: () => void;
}

export const GuidedMissions: React.FC<{
  missions: MissionItem[];
  activeId?: string;
  sectionId?: string;
}> = ({ missions, activeId, sectionId }) => {
  const { lang, markExplored } = useExplainer();
  return (
    <div className="mission-bar">
      <span className="mission-kicker">{pick(lang, 'Presets', 'အဆင်သင့် စမ်းသပ်ချက်')}</span>
      <div className="mission-chips">
        {missions.map((m, idx) => (
          <button
            key={m.id}
            type="button"
            className={`mission-chip ${activeId === m.id ? 'active' : ''}`}
            onClick={() => {
              if (sectionId) markExplored(sectionId);
              m.onClick();
            }}
          >
            <span className="mission-num">{idx + 1}</span>
            <span>{m.label}</span>
          </button>
        ))}
      </div>
    </div>
  );
};

export const LiveTakeaway: React.FC<{
  tone?: 'blue' | 'terracotta' | 'viridian' | 'ochre' | 'danger';
  children: React.ReactNode;
}> = ({ tone = 'blue', children }) => {
  const { lang } = useExplainer();
  return (
    <div className={`live-takeaway ${tone}`}>
      <span className="live-takeaway-label">{pick(lang, 'Observation', 'တွေ့ရှိချက်')}</span>
      <span className="live-takeaway-text">{children}</span>
    </div>
  );
};

export interface ProbEntry {
  label: string;
  prob: number;
  isTrue?: boolean;
  delta?: number;
}

export const ProbMeters: React.FC<{
  entries: ProbEntry[];
  accent?: string;
  compact?: boolean;
}> = ({ entries, accent = 'var(--c-looped)', compact = false }) => (
  <div className={`prob-meters ${compact ? 'compact' : ''}`}>
    {entries.map((e, i) => {
      const pct = Math.max(0, Math.min(100, e.prob * 100));
      const fill = e.isTrue ? 'var(--c-pyr-looped)' : i === 0 ? accent : '#94a3b8';
      return (
        <div key={`${e.label}-${i}`} className="prob-row">
          <div className="prob-head">
            <span className={`prob-label ${e.isTrue ? 'is-true' : ''}`}>
              {e.label} {e.isTrue ? '✓' : ''}
            </span>
            <span className="prob-val tabular">
              {pct.toFixed(0)}%
              {e.delta !== undefined && Math.abs(e.delta) >= 0.005 && (
                <span className={`prob-delta ${e.delta > 0 ? 'up' : 'down'}`}>
                  {e.delta > 0 ? '+' : ''}
                  {(e.delta * 100).toFixed(0)}
                </span>
              )}
            </span>
          </div>
          <div className="prob-track">
            <div className="prob-fill" style={{ width: `${pct.toFixed(1)}%`, background: fill }} />
          </div>
        </div>
      );
    })}
  </div>
);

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
  const { lang } = useExplainer();
  const [picked, setPicked] = useState<string | null>(null);
  const chosen = options.find((o) => o.id === picked);

  return (
    <div className="predict-gate">
      <div className="predict-kicker">{pick(lang, 'Prediction', 'ကြိုတင်ခန့်မှန်းချက်')}</div>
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
          <strong>
            {chosen.isRight
              ? pick(lang, 'Matches data: ', 'ဒေတာနဲ့ ကိုက်ပါတယ်: ')
              : pick(lang, 'Measured result: ', 'တိုင်းတာရလဒ်: ')}
          </strong>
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

export const LabPrompt: React.FC<{
  label?: string;
  children: React.ReactNode;
}> = ({ label, children }) => {
  const { lang } = useExplainer();
  return (
    <aside className="lab-prompt" aria-label={label ?? pick(lang, 'Interactive prompt', 'စမ်းသပ်ရန် လမ်းညွှန်')}>
      <div className="lab-prompt-icon" aria-hidden="true">
        <Lightbulb size={15} strokeWidth={2} />
      </div>
      <div className="lab-prompt-body">
        {label && <div className="lab-prompt-kicker">{label}</div>}
        <div className="lab-prompt-text">{children}</div>
      </div>
    </aside>
  );
};
