import React, { useEffect, useRef, useState } from 'react';
import { Act1InternalsData } from '../types/data';
import { Tex } from './Math';

interface Props {
  data: Act1InternalsData | null;
}

function divergingColor(v: number): [number, number, number] {
  // v in [-1, 1]: Prussian blue (negative) -> warm ivory (0) -> terracotta (positive)
  const x = Math.max(-1, Math.min(1, v));
  if (x >= 0) {
    return [
      Math.round(248 + (200 - 248) * x),
      Math.round(245 + (75 - 245) * x),
      Math.round(238 + (49 - 238) * x),
    ];
  }
  const u = -x;
  return [
    Math.round(248 + (29 - 248) * u),
    Math.round(245 + (78 - 245) * u),
    Math.round(238 + (137 - 238) * u),
  ];
}

const KernelCanvas: React.FC<{ kernel: number[][]; size?: number }> = ({ kernel, size = 44 }) => {
  const ref = useRef<HTMLCanvasElement | null>(null);
  useEffect(() => {
    const c = ref.current;
    if (!c) return;
    const ctx = c.getContext('2d');
    if (!ctx) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    c.width = size * dpr;
    c.height = size * dpr;
    c.style.width = `${size}px`;
    c.style.height = `${size}px`;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const n = kernel.length;
    const cell = size / n;
    for (let r = 0; r < n; r++) {
      for (let col = 0; col < n; col++) {
        const [rr, gg, bb] = divergingColor(kernel[r][col]);
        ctx.fillStyle = `rgb(${rr},${gg},${bb})`;
        ctx.fillRect(col * cell, r * cell, cell + 0.3, cell + 0.3);
      }
    }
  }, [kernel, size]);
  return <canvas ref={ref} style={{ display: 'block', margin: '0 auto' }} />;
};

const RgbFilterCanvas: React.FC<{ rgb: number[][][]; size?: number }> = ({ rgb, size = 42 }) => {
  const ref = useRef<HTMLCanvasElement | null>(null);
  useEffect(() => {
    const c = ref.current;
    if (!c) return;
    const ctx = c.getContext('2d');
    if (!ctx) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    c.width = size * dpr;
    c.height = size * dpr;
    c.style.width = `${size}px`;
    c.style.height = `${size}px`;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const h = rgb.length;
    const w = rgb[0].length;
    const cw = size / w;
    const ch = size / h;
    for (let r = 0; r < h; r++) {
      for (let col = 0; col < w; col++) {
        const [rr, gg, bb] = rgb[r][col];
        ctx.fillStyle = `rgb(${rr},${gg},${bb})`;
        ctx.fillRect(col * cw, r * ch, cw + 0.3, ch + 0.3);
      }
    }
  }, [rgb, size]);
  return <canvas ref={ref} style={{ display: 'block', margin: '0 auto' }} />;
};

export const LoopAnatomyAndFilters: React.FC<Props> = ({ data }) => {
  const [arch, setArch] = useState<'cnn' | 'vit'>('cnn');
  const [step, setStep] = useState(8);
  const [selectedKernel, setSelectedKernel] = useState(0);

  if (!data) {
    return (
      <figure className="figure-plate">
        <div className="figure-body" style={{ color: 'var(--ink-muted)', fontSize: 13 }}>
          Loading learned block internals and filter banks...
        </div>
      </figure>
    );
  }

  const isCnn = arch === 'cnn';
  const modelKey = isCnn ? 'iso_cnn_looped_1x8' : 'vit_looped';
  const modelRec = data.models[modelKey];
  const norms = modelRec?.substepNorms?.[Math.min(step - 1, (modelRec?.substepNorms?.length ?? 1) - 1)] ?? {};
  const bal = isCnn ? data.filters.cnnInjectionBalance : data.filters.vitInjectionBalance;
  const dwKernels = data.filters.cnnLoopDw5x5 ?? [];
  const stemRgb = data.filters.cnnStemRgb ?? [];
  const vitRgb = data.filters.vitPatchRgb ?? [];
  const activeKernel = dwKernels[selectedKernel] ?? dwKernels[0];

  const hPct = bal ? Math.round(bal.hShare * 100) : 50;
  const x0Pct = bal ? Math.round(bal.x0Share * 100) : 50;

  return (
    <figure className="figure-plate" id="fig-anatomy">
      <div className="figure-header">
        <div>
          <span className="figure-label">Figure 2</span>
          <span className="figure-title">
            Inside One Shared Block: Dataflow Norms and Learned Filters
          </span>
        </div>
        <div className="seg-group" role="tablist" aria-label="Architecture anatomy selector">
          <button
            type="button"
            className={`seg-btn ${isCnn ? 'active' : ''}`}
            onClick={() => setArch('cnn')}
          >
            Looped ConvNeXt CNN
          </button>
          <button
            type="button"
            className={`seg-btn ${!isCnn ? 'active' : ''}`}
            onClick={() => setArch('vit')}
          >
            Looped ViT
          </button>
        </div>
      </div>

      <div className="figure-body">
        {/* Step slider for live internal tensor norms */}
        <div className="ctrl-row" style={{ marginBottom: 16, justifyContent: 'space-between' }}>
          <div className="slider-wrap" style={{ minWidth: 260, flex: '1 1 280px' }}>
            <span style={{ fontFamily: 'var(--font-mono)', fontSize: 11.5 }}>
              Inspect step <strong>t = {step}</strong>
              {step > data.trainSteps ? ' (extrapolated)' : ''}
            </span>
            <input
              type="range"
              min={1}
              max={16}
              value={step}
              onChange={(e) => setStep(Number(e.target.value))}
              style={{ flex: 1, maxWidth: 260 }}
            />
          </div>
          {bal && (
            <div style={{ display: 'flex', alignItems: 'center', gap: 14, fontSize: 11.5, color: 'var(--ink-secondary)' }}>
              <span>
                Input recall balance: <strong style={{ color: 'var(--c-looped)' }}>hₜ₋₁ {hPct}%</strong> vs{' '}
                <strong style={{ color: 'var(--c-pyr-looped)' }}>x₀ {x0Pct}%</strong>
              </span>
              {isCnn && bal.gammaMean !== undefined && (
                <span>
                  LayerScale |γ| mean: <code style={{ fontSize: 11 }}>{bal.gammaMean.toFixed(3)}</code>
                </span>
              )}
              {!isCnn && bal.gammaAttnMean !== undefined && (
                <span>
                  |γ_attn|: <code style={{ fontSize: 11 }}>{bal.gammaAttnMean.toFixed(3)}</code> · |γ_mlp|:{' '}
                  <code style={{ fontSize: 11 }}>{bal.gammaMlpMean?.toFixed(3)}</code>
                </span>
              )}
            </div>
          )}
        </div>

        {/* Visual block anatomy with real RMS/L2 substep norms */}
        <div className="anatomy-flow" style={{ marginBottom: 14 }}>
          {isCnn ? (
            <>
              <div className="anatomy-node recall-accent">
                <span className="anatomy-node-k">Input Recall</span>
                <span className="anatomy-node-name">
                  Concat [hₜ₋₁, <Tex tex="x_0" />]
                </span>
                <span className="anatomy-node-val">
                  1×1 proj · norm {norms.injected?.toFixed(2) ?? 'N/A'}
                </span>
              </div>
              <div className="anatomy-node active-accent">
                <span className="anatomy-node-k">Spatial Mix</span>
                <span className="anatomy-node-name">5×5 Depthwise Conv</span>
                <span className="anatomy-node-val">
                  norm {norms.dwconv?.toFixed(2) ?? 'N/A'}
                </span>
              </div>
              <div className="anatomy-node">
                <span className="anatomy-node-k">Normalize</span>
                <span className="anatomy-node-name">LayerNorm2d</span>
                <span className="anatomy-node-val">per-pixel stats</span>
              </div>
              <div className="anatomy-node">
                <span className="anatomy-node-k">Channel MLP</span>
                <span className="anatomy-node-name">1×1 Expand → GELU → 1×1</span>
                <span className="anatomy-node-val">
                  norm {norms.mlp?.toFixed(2) ?? 'N/A'}
                </span>
              </div>
              <div className="anatomy-node active-accent">
                <span className="anatomy-node-k">Residual Gate</span>
                <span className="anatomy-node-name">hₜ = hₜ₋₁ + γ ⊙ Δ</span>
                <span className="anatomy-node-val">
                  out norm {norms.out?.toFixed(2) ?? 'N/A'}
                </span>
              </div>
            </>
          ) : (
            <>
              <div className="anatomy-node recall-accent">
                <span className="anatomy-node-k">Input Recall</span>
                <span className="anatomy-node-name">
                  Concat [hₜ₋₁, <Tex tex="x_0" />]
                </span>
                <span className="anatomy-node-val">
                  linear · norm {norms.injected?.toFixed(2) ?? 'N/A'}
                </span>
              </div>
              <div className="anatomy-node vit-accent">
                <span className="anatomy-node-k">Global Mix</span>
                <span className="anatomy-node-name">Multi-Head Self-Attn</span>
                <span className="anatomy-node-val">
                  norm {norms.attn?.toFixed(2) ?? 'N/A'}
                </span>
              </div>
              <div className="anatomy-node">
                <span className="anatomy-node-k">Residual 1</span>
                <span className="anatomy-node-name">h + γ₁ ⊙ Attn</span>
                <span className="anatomy-node-val">
                  norm {norms.mid?.toFixed(2) ?? 'N/A'}
                </span>
              </div>
              <div className="anatomy-node">
                <span className="anatomy-node-k">Token MLP</span>
                <span className="anatomy-node-name">Linear → GELU → Linear</span>
                <span className="anatomy-node-val">
                  norm {norms.mlp?.toFixed(2) ?? 'N/A'}
                </span>
              </div>
              <div className="anatomy-node vit-accent">
                <span className="anatomy-node-k">Residual 2</span>
                <span className="anatomy-node-name">hₜ = mid + γ₂ ⊙ MLP</span>
                <span className="anatomy-node-val">
                  out norm {norms.out?.toFixed(2) ?? 'N/A'}
                </span>
              </div>
            </>
          )}
        </div>

        {/* Trained recall balance bar */}
        {bal && (
          <div style={{ marginBottom: 22 }}>
            <div style={{ height: 7, display: 'flex', border: '1px solid var(--border-strong)', overflow: 'hidden' }}>
              <div
                style={{
                  width: `${bal.hShare * 100}%`,
                  background: isCnn ? 'var(--c-looped)' : 'var(--c-vit-looped)',
                }}
              />
              <div style={{ width: `${bal.x0Share * 100}%`, background: 'var(--c-pyr-looped)' }} />
            </div>
            <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 10.5, fontFamily: 'var(--font-mono)', color: 'var(--ink-muted)', marginTop: 4 }}>
              <span>Weight energy on previous state hₜ₋₁: {(bal.hShare * 100).toFixed(1)}%</span>
              <span>Weight energy on fresh image recall x₀: {(bal.x0Share * 100).toFixed(1)}%</span>
            </div>
          </div>
        )}

        {/* Real Learned Filter Banks */}
        <div style={{ borderTop: '1px solid var(--border)', paddingTop: 18 }}>
          {isCnn ? (
            <div className="grid-aside" style={{ alignItems: 'start' }}>
              <div>
                <div style={{ fontSize: 12, fontWeight: 600, marginBottom: 4 }}>
                  Learned 5×5 Depthwise Loop Kernels (Top 36 by L2 Energy)
                </div>
                <div style={{ fontSize: 11.2, color: 'var(--ink-muted)', marginBottom: 10 }}>
                  These exact filters run at every single loop step t = 1, 2, ... Click any tile to
                  inspect its weight matrix. Blue is negative, terracotta is positive.
                </div>
                <div className="filter-gallery">
                  {dwKernels.map((k, idx) => (
                    <button
                      key={idx}
                      type="button"
                      className={`filter-tile ${idx === selectedKernel ? 'selected' : ''}`}
                      onClick={() => setSelectedKernel(idx)}
                      title={`Inspect loop kernel #${idx + 1}`}
                    >
                      <KernelCanvas kernel={k} size={36} />
                    </button>
                  ))}
                </div>
              </div>

              <div style={{ background: 'var(--surface-subtle)', border: '1px solid var(--border)', padding: 12 }}>
                <div style={{ fontSize: 11.5, fontWeight: 600, marginBottom: 8 }}>
                  Kernel #{selectedKernel + 1} (5×5 normalized weights)
                </div>
                {activeKernel && (
                  <div style={{ display: 'grid', gridTemplateColumns: 'repeat(5, 1fr)', gap: 3, fontFamily: 'var(--font-mono)', fontSize: 9.8, marginBottom: 12 }}>
                    {activeKernel.flatMap((row, r) =>
                      row.map((val, c) => (
                        <div
                          key={`${r}-${c}`}
                          style={{
                            padding: '4px 2px',
                            textAlign: 'center',
                            background: `rgb(${divergingColor(val).join(',')})`,
                            color: Math.abs(val) > 0.55 ? '#fff' : '#18181b',
                            border: '1px solid rgba(24,24,27,0.08)',
                          }}
                        >
                          {val >= 0 ? `+${val.toFixed(1)}` : val.toFixed(1)}
                        </div>
                      ))
                    )}
                  </div>
                )}

                <div style={{ fontSize: 11.5, fontWeight: 600, marginBottom: 6 }}>
                  RGB Stem Filters (3×3, Top 24)
                </div>
                <div style={{ display: 'grid', gridTemplateColumns: 'repeat(8, 1fr)', gap: 4 }}>
                  {stemRgb.slice(0, 24).map((rgb, i) => (
                    <div key={i} style={{ border: '1px solid var(--border)', padding: 1, background: '#fff' }}>
                      <RgbFilterCanvas rgb={rgb} size={26} />
                    </div>
                  ))}
                </div>
              </div>
            </div>
          ) : (
            <div className="grid-aside" style={{ alignItems: 'start' }}>
              <div>
                <div style={{ fontSize: 12, fontWeight: 600, marginBottom: 4 }}>
                  Learned 8×8 RGB Patch Embedding Filters (Top 24 by L2 Energy)
                </div>
                <div style={{ fontSize: 11.2, color: 'var(--ink-muted)', marginBottom: 10 }}>
                  Before looping begins, the ViT projects every 8×8 image patch onto these color
                  and edge templates to build the initial grid <Tex tex="x_0" /> of 256 tokens.
                </div>
                <div style={{ display: 'grid', gridTemplateColumns: 'repeat(6, minmax(0, 1fr))', gap: 8 }}>
                  {vitRgb.map((rgb, i) => (
                    <div
                      key={i}
                      style={{
                        border: '1px solid var(--border)',
                        background: '#fff',
                        padding: 4,
                        textAlign: 'center',
                      }}
                    >
                      <RgbFilterCanvas rgb={rgb} size={56} />
                      <div style={{ fontFamily: 'var(--font-mono)', fontSize: 9.2, color: 'var(--ink-muted)', marginTop: 2 }}>
                        p{i + 1}
                      </div>
                    </div>
                  ))}
                </div>
              </div>

              <div style={{ background: 'var(--surface-subtle)', border: '1px solid var(--border)', padding: 14, fontSize: 12.2, lineHeight: 1.55, color: 'var(--ink-secondary)' }}>
                <div style={{ fontWeight: 650, color: 'var(--ink)', marginBottom: 6 }}>
                  How a Looped ViT Updates Tokens
                </div>
                <p style={{ margin: '0 0 8px' }}>
                  Unlike the ConvNeXt loop, which shifts information only across a 5×5 local
                  neighborhood on each pass, every ViT token compares itself to all 255 other tokens
                  on every single iteration via multi-head self-attention.
                </p>
                <p style={{ margin: 0 }}>
                  Because the weights are shared across steps, the query, key, and value projections
                  cannot specialize into fixed early-layer edge matchers or late-layer object
                  matchers. Instead, the same attention heads adapt dynamically to the evolving
                  hidden state <Tex tex="h_{t-1}" /> anchored by the fresh patch embeddings{' '}
                  <Tex tex="x_0" />.
                </p>
              </div>
            </div>
          )}
        </div>
      </div>

      <figcaption className="figure-caption">
        <strong>Reading the anatomy:</strong> Toggle between the looped ConvNeXt CNN and the looped
        Vision Transformer to inspect real mean tensor norms measured inside the single shared block
        at step <code>t</code>, alongside the learned balance between recycled state{' '}
        <code>hₜ₋₁</code> and fresh input recall <code>x₀</code>. The filter tiles come directly
        from the trained model weights ({data.hardware}, {data.epochs} epochs).
      </figcaption>
    </figure>
  );
};
