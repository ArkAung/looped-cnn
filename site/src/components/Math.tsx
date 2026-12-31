import React, { useMemo } from 'react';
import katex from 'katex';
import 'katex/dist/katex.min.css';

export const Tex: React.FC<{ tex: string; display?: boolean }> = ({ tex, display = false }) => {
  const html = useMemo(() => {
    try {
      return katex.renderToString(tex, {
        displayMode: display,
        throwOnError: false,
        strict: false,
      });
    } catch {
      return tex;
    }
  }, [tex, display]);

  if (display) {
    return (
      <div
        className="math-block"
        dangerouslySetInnerHTML={{ __html: html }}
        aria-label={tex}
      />
    );
  }
  return <span dangerouslySetInnerHTML={{ __html: html }} />;
};
