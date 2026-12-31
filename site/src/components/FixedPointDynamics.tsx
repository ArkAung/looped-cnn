import React, { useState } from 'react';
import { Act1BenchmarksData } from '../types/data';
import { FigurePlate } from './Layout';

function ckaColor(v: number): string {
  const c = Math.max(0, Math.min(1, v));
  const r = Math.round(244 - c * 215);
  const g = Math.round(243 - c * 148);
  const b = Math.round(239 - c * 72);
  return `rgb(${r}, ${g}, ${b})`;
}

export const FixedPointDynamics: React.FC<{ data: Act1BenchmarksData | null }> = ({ data }) => {
  const [selectedModelId, setSelectedModelId] = useState('iso_cnn_looped_1x8');
  const [hoverCell, setHoverCell] = useState<[number, number] | null>(null);

  if (!data) return null;
  const candidates = data.models.filter((m) => m.dynamics.ckaMatrix && m.dynamics.ckaMatrix.length > 2);
  if (!candidates.length) return null;

  const selected = candidates.find((m) => m.id === selectedModelId) ?? candidates[0];
  const mat = selected.dynamics.ckaMatrix;
  const n = mat.length;

  const cnnLoop = data.models.find((m) => m.id === 'iso_cnn_looped_1x8');
  const cnnDeep = data.models.find((m) => m.id === 'iso_cnn_deep');
  const vitLoop = data.models.find((m) => m.id === 'vit_looped');

  const plotCurve = (
    title: string,
    yLabel: string,
    getter: (m: typeof selected) => { xs: number[]; ys: number[] },
    yRange?: [number, number]
  ) => {
    const series = [
      cnnLoop && { label: 'Looped CNN', color: '#1d5fa7', ...getter(cnnLoop), dashed: false },
      cnnDeep && { label: 'Deep Normal CNN', color: '#525866', ...getter(cnnDeep), dashed: true },
      vitLoop && { label: 'Looped ViT', color: '#c24d2c', ...getter(vitLoop), dashed: false },
    ].filter((s): s is { label: string; color: string; xs: number[]; ys: number[]; dashed: boolean } =>
      Boolean(s && s.ys.length > 1)
    );
    const w = 400;
    const h = 200;
    const pad = { l: 58, r: 18, t: 26, b: 38 };
    const allX = series.flatMap((s) => s.xs);
    const allY = series.flatMap((s) => s.ys);
    const xMax = Math.max(8, ...allX);
    const yMin = yRange ? yRange[0] : Math.min(0, ...allY);
    const yMax = yRange ? yRange[1] : Math.max(0.2, ...allY) * 1.1;
    const sx = (x: number) => pad.l + ((x - 1) / Math.max(xMax - 1, 1)) * (w - pad.l - pad.r);
    const sy = (y: number) => pad.t + (h - pad.t - pad.b) * (1 - (y - yMin) / Math.max(yMax - yMin, 1e-6));
    const xTickList = [1, 4, 8, 12, 16].filter((t) => t <= xMax);

    return (
      <div style={{ background: '#fcfcfa', border: '1px solid var(--border)', borderRadius: 6, padding: 12 }}>
        <div style={{ fontSize: 12, fontWeight: 600, marginBottom: 4 }}>{title}</div>
        <svg viewBox={`0 0 ${w} ${h}`} style={{ width: '100%', height: 'auto' }}>
          {[0, 0.25, 0.5, 0.75, 1].map((f) => {
            const v = yMin + f * (yMax - yMin);
            return (
              <g key={f}>
                <line x1={pad.l} y1={sy(v)} x2={w - pad.r} y2={sy(v)} stroke="#ebe9e3" />
                <text x={pad.l - 8} y={sy(v) + 3.5} textAnchor="end" fontSize={9.5} fill="#74726b">
                  {v.toFixed(2)}
                </text>
              </g>
            );
          })}
          {xTickList.map((t) => (
            <g key={t}>
              <line x1={sx(t)} y1={pad.t} x2={sx(t)} y2={h - pad.b} stroke="#f0eee8" />
              <text x={sx(t)} y={h - pad.b + 14} textAnchor="middle" fontSize={9.5} fill="#74726b">
                {t}
              </text>
            </g>
          ))}
          {data.defaultSteps <= xMax && (
            <g>
              <line
                x1={sx(data.defaultSteps)}
                y1={pad.t}
                x2={sx(data.defaultSteps)}
                y2={h - pad.b}
                stroke="#989284"
                strokeDasharray="3 3"
              />
              <text
                x={sx(data.defaultSteps)}
                y={pad.t - 8}
                textAnchor="middle"
                fontSize={9}
                fontWeight={600}
                fill="#74726b"
              >
                t = {data.defaultSteps} (train)
              </text>
            </g>
          )}
          {series.map((s) => (
            <path
              key={s.label}
              d={s.xs.map((x, i) => `${i === 0 ? 'M' : 'L'} ${sx(x)} ${sy(s.ys[i])}`).join(' ')}
              fill="none"
              stroke={s.color}
              strokeWidth={2}
              strokeDasharray={s.dashed ? '4 3' : undefined}
            />
          ))}
          <text x={pad.l + (w - pad.l - pad.r) / 2} y={h - 5} textAnchor="middle" fontSize={10} fill="#4a4945">
            Step t
          </text>
          <text x={14} y={pad.t + (h - pad.t - pad.b) / 2} textAnchor="middle" fontSize={10} fill="#4a4945" transform={`rotate(-90 14 ${pad.t + (h - pad.t - pad.b) / 2})`}>
            {yLabel}
          </text>
        </svg>
        <div style={{ display: 'flex', gap: 12, flexWrap: 'wrap', fontSize: 10.5, color: 'var(--ink-secondary)', marginTop: 4 }}>
          {series.map((s) => (
            <span key={s.label}>
              <span className="legend-dot" style={{ background: s.color }} />
              {s.label}
            </span>
          ))}
        </div>
      </div>
    );
  };

  return (
    <FigurePlate
      id="fig-dynamics"
      label="Figure 5"
      title="Dynamical Systems View: Contraction, Drift & Representation Geometry"
      controls={
        <div className="seg-group">
          {candidates.map((m) => (
            <button
              key={m.id}
              type="button"
              className={`seg-btn ${selected.id === m.id ? 'active' : ''}`}
              onClick={() => setSelectedModelId(m.id)}
            >
              {m.id === 'iso_cnn_looped_1x8'
                ? 'Looped CNN'
                : m.id === 'iso_cnn_deep'
                  ? 'Deep CNN'
                  : m.id === 'vit_looped'
                    ? 'Looped ViT'
                    : m.id === 'vit_deep'
                      ? 'Deep ViT'
                      : m.label}
            </button>
          ))}
        </div>
      }
      caption={
        <>
          <strong>How states evolve across iterations.</strong> The top-left chart measures the
          relative step change <code>‖hₜ − hₜ₋₁‖₂ / ‖hₜ‖₂</code>; smaller values mean the hidden
          state is barely moving from one iteration to the next. The bottom-left chart measures
          cosine alignment with the final state. The right panel shows the pairwise{' '}
          <strong>Linear CKA</strong> matrix (a similarity score from 0 to 1 comparing how
          similarly two iterations organize a batch of images) for <strong>{selected.label}</strong>
          . Hover any square to read the score between two steps.
        </>
      }
    >
      <div className="grid-aside">
        <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
          {plotCurve('Relative State Delta (Lower = Closer to Fixed Point)', 'Δh / ‖h‖', (m) => ({
            xs: m.dynamics.steps,
            ys: m.dynamics.relResiduals,
          }))}
          {plotCurve(
            'Cosine Similarity to Final Representation',
            'cos(hₜ, h_T)',
            (m) => ({ xs: m.dynamics.steps, ys: m.dynamics.cosToFinal }),
            [0, 1.0]
          )}
        </div>

        <div style={{ background: '#fcfcfa', border: '1px solid var(--border)', borderRadius: 6, padding: 14 }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 8 }}>
            <strong style={{ fontSize: 12 }}>Linear CKA Matrix ({n}×{n})</strong>
            <span style={{ fontFamily: 'var(--font-mono)', fontSize: 11, color: 'var(--c-looped)' }}>
              {hoverCell
                ? `CKA(${hoverCell[0] + 1}, ${hoverCell[1] + 1}) = ${mat[hoverCell[0]][hoverCell[1]].toFixed(3)}`
                : 'Hover cell'}
            </span>
          </div>
          <div
            style={{
              display: 'grid',
              gridTemplateColumns: `repeat(${n}, 1fr)`,
              gap: 1.5,
              aspectRatio: '1 / 1',
              background: '#fff',
              padding: 2,
              border: '1px solid var(--border)',
              borderRadius: 4,
            }}
            onMouseLeave={() => setHoverCell(null)}
          >
            {mat.flatMap((row, i) =>
              row.map((val, j) => (
                <div
                  key={`${i}-${j}`}
                  onMouseEnter={() => setHoverCell([i, j])}
                  title={`Step ${i + 1} vs ${j + 1}: ${val.toFixed(3)}`}
                  style={{
                    background: ckaColor(val),
                    borderRadius: 1,
                    outline:
                      hoverCell && (hoverCell[0] === i || hoverCell[1] === j)
                        ? '1px solid rgba(26,26,24,0.22)'
                        : 'none',
                  }}
                />
              ))
            )}
          </div>
          <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 10, color: 'var(--ink-muted)', marginTop: 6 }}>
            <span>Step 1</span>
            <span>0.0 (distinct) → 1.0 (identical)</span>
            <span>Step {n}</span>
          </div>
        </div>
      </div>
    </FigurePlate>
  );
};
