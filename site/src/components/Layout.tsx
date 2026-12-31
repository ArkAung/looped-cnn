import React, { useState } from 'react';
import { ChevronDown, ChevronRight } from 'lucide-react';

export const Sidenote: React.FC<{ title?: string; children: React.ReactNode }> = ({
  title,
  children,
}) => (
  <aside className="sidenote sidenote-float">
    {title && <strong>{title}. </strong>}
    {children}
  </aside>
);

export const FigurePlate: React.FC<{
  id?: string;
  label: string;
  title: string;
  controls?: React.ReactNode;
  caption: React.ReactNode;
  children: React.ReactNode;
}> = ({ id, label, title, controls, caption, children }) => (
  <figure id={id} className="figure-plate">
    <div className="figure-header">
      <div className="figure-title">
        <span className="figure-label">{label}</span>
        {title}
      </div>
      {controls && <div className="ctrl-row">{controls}</div>}
    </div>
    <div className="figure-body">{children}</div>
    <figcaption className="figure-caption">{caption}</figcaption>
  </figure>
);

export const DeepDive: React.FC<{
  title: string;
  defaultOpen?: boolean;
  children: React.ReactNode;
}> = ({ title, defaultOpen = false, children }) => {
  const [open, setOpen] = useState(defaultOpen);
  return (
    <div className="deep-dive">
      <button
        type="button"
        className="deep-dive-toggle"
        onClick={() => setOpen((o) => !o)}
        aria-expanded={open}
      >
        <span>
          <span className="deep-dive-tag">Researcher Deep Dive</span>
          {title}
        </span>
        {open ? <ChevronDown size={15} /> : <ChevronRight size={15} />}
      </button>
      {open && <div className="deep-dive-content">{children}</div>}
    </div>
  );
};

export const Callout: React.FC<{ title: string; children: React.ReactNode }> = ({
  title,
  children,
}) => (
  <div className="callout">
    <div className="callout-title">{title}</div>
    <div>{children}</div>
  </div>
);
