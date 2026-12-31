import React, { useMemo, useState } from 'react';
import { Act1BenchmarksData, Act1ModelRecord } from '../types/data';
import { FigurePlate } from './Layout';

function colorForModel(m: Act1ModelRecord): string {
  if (m.family === 'Pyramidal ResNet') {
    return m.kind === 'looped' ? '#197a6e' : '#6ea8a0';
  }
  if (m.family === 'Isotropic ViT') {
    return m.kind === 'looped' ? '#c24d2c' : '#dd967f';
  }
  if (m.kind === 'shallow') return '#989284';
  if (m.kind === 'deep') return '#525866';
  return '#1d5fa7';
}

export const Act1ParetoExplorer: React.FC<{ data: Act1BenchmarksData | null }> = ({ data }) => {
  const [xAxis, setXAxis] = useState<'params' | 'flops'>('params');
  const [selectedId, setSelectedId] = useState<string>('iso_cnn_looped_1x8');

  const models = data?.models ?? [];
  const selected = useMemo(
    () => models.find((m) => m.id === selectedId) ?? models[0] ?? null,
    [models, selectedId]
  );

  if (!data || models.length === 0) {
    return null;
  }

  const w = 580;
  const h = 320;
  const pad = { l: 56, r: 24, t: 24, b: 46 };
  const iw = w - pad.l - pad.r;
  const ih = h - pad.t - pad.b;

  const xVals = models.map((m) => (xAxis === 'params' ? m.params / 1e6 : m.flops / 1e9));
  const yVals = models.map((m) => m.bestValAcc * 100);
  const xMin = Math.max(0, Math.min(...xVals) * 0.8);
  const xMax = Math.max(...xVals) * 1.12;
  const yMin = Math.max(0, Math.floor((Math.min(...yVals) - 4) / 5) * 5);
  const yMax = Math.min(100, Math.ceil((Math.max(...yVals) + 3) / 5) * 5);

  const sx = (v: number) => pad.l + ((v - xMin) / Math.max(xMax - xMin, 1e-6)) * iw;
  const sy = (v: number) => pad.t + ih - ((v - yMin) / Math.max(yMax - yMin, 1e-6)) * ih;

  // Mini training curve for selected model
  const hist = selected?.history ?? [];
  const cw = 320;
  const ch = 155;
  const cp = { l: 36, r: 12, t: 12, b: 28 };
  const maxEp = Math.max(1, ...hist.map((p) => p.epoch));
  const csx = (ep: number) => cp.l + ((ep - 1) / Math.max(maxEp - 1, 1)) * (cw - cp.l - cp.r);
  const csy = (acc: number) => cp.t + (ch - cp.t - cp.b) * (1 - acc);

  const valPath = hist.map((p, i) => `${i === 0 ? 'M' : 'L'} ${csx(p.epoch)} ${csy(p.valAcc)}`).join(' ');
  const trPath = hist.map((p, i) => `${i === 0 ? 'M' : 'L'} ${csx(p.epoch)} ${csy(p.trainAcc)}`).join(' ');

  const xTicks = 5;
  const yTicks = 5;

  return (
    <FigurePlate
      id="fig-act1-pareto"
      label="Figure 2"
      title="Act 1 Efficiency Frontier: Parameters vs. Compute on Imagenette"
      controls={
        <div className="seg-group" role="group" aria-label="X axis metric">
          <button
            type="button"
            className={`seg-btn ${xAxis === 'params' ? 'active' : ''}`}
            onClick={() => setXAxis('params')}
          >
            X: Parameters (M)
          </button>
          <button
            type="button"
            className={`seg-btn ${xAxis === 'flops' ? 'active' : ''}`}
            onClick={() => setXAxis('flops')}
          >
            X: FLOPs (G)
          </button>
        </div>
      }
      caption={
        <>
          <strong>Comparing parameters and computation.</strong> Switch the horizontal axis between{' '}
          <em>Parameters</em> (stored weights) and <em>FLOPs</em> (floating-point operations per
          forward pass). Weight-shared looped models move left on the parameter axis while staying
          near their unrolled counterparts on FLOPs and accuracy. On natural image classification,
          looping mainly reduces how many distinct weights the model has to store. Click any point
          to inspect its training curve. ({data.hardware}, {data.epochs} epochs.)
        </>
      }
    >
      <div className="grid-aside">
        <div>
          <svg viewBox={`0 0 ${w} ${h}`} style={{ width: '100%', height: 'auto' }}>
            {/* Gridlines */}
            {Array.from({ length: yTicks + 1 }).map((_, i) => {
              const v = yMin + (i / yTicks) * (yMax - yMin);
              const y = sy(v);
              return (
                <g key={`yg-${i}`}>
                  <line x1={pad.l} y1={y} x2={w - pad.r} y2={y} stroke="#ebe9e3" />
                  <text x={pad.l - 8} y={y + 4} textAnchor="end" fontSize={10.5} fill="#74726b">
                    {v.toFixed(0)}%
                  </text>
                </g>
              );
            })}
            {Array.from({ length: xTicks + 1 }).map((_, i) => {
              const v = xMin + (i / xTicks) * (xMax - xMin);
              const x = sx(v);
              return (
                <g key={`xg-${i}`}>
                  <line x1={x} y1={pad.t} x2={x} y2={h - pad.b} stroke="#ebe9e3" />
                  <text x={x} y={h - pad.b + 16} textAnchor="middle" fontSize={10.5} fill="#74726b">
                    {v.toFixed(2)}
                  </text>
                </g>
              );
            })}

            {/* Axes labels */}
            <text x={pad.l + iw / 2} y={h - 8} textAnchor="middle" fontSize={11.5} fontWeight={600} fill="#4a4945">
              {xAxis === 'params' ? 'Trainable Parameters (Millions)' : 'Forward-Pass FLOPs (Billions, 128×128)'}
            </text>
            <text
              x={15}
              y={pad.t + ih / 2}
              textAnchor="middle"
              fontSize={11.5}
              fontWeight={600}
              fill="#4a4945"
              transform={`rotate(-90 15 ${pad.t + ih / 2})`}
            >
              Best Validation Accuracy (%)
            </text>

            {/* Connecting family lines between deep & looped */}
            {[
              ['iso_cnn_deep', 'iso_cnn_looped_1x8', '#1d5fa7'],
              ['pyr_resnet_normal', 'pyr_resnet_looped', '#197a6e'],
              ['vit_deep', 'vit_looped', '#c24d2c'],
            ].map(([aId, bId, col]) => {
              const a = models.find((m) => m.id === aId);
              const b = models.find((m) => m.id === bId);
              if (!a || !b) return null;
              const ax = sx(xAxis === 'params' ? a.params / 1e6 : a.flops / 1e9);
              const bx = sx(xAxis === 'params' ? b.params / 1e6 : b.flops / 1e9);
              return (
                <line
                  key={`${aId}-${bId}`}
                  x1={ax}
                  y1={sy(a.bestValAcc * 100)}
                  x2={bx}
                  y2={sy(b.bestValAcc * 100)}
                  stroke={col}
                  strokeWidth={1.5}
                  strokeDasharray="4 3"
                  opacity={0.55}
                />
              );
            })}

            {/* Points */}
            {models.map((m) => {
              const xv = xAxis === 'params' ? m.params / 1e6 : m.flops / 1e9;
              const cx = sx(xv);
              const cy = sy(m.bestValAcc * 100);
              const col = colorForModel(m);
              const isSel = selected?.id === m.id;
              return (
                <g
                  key={m.id}
                  onClick={() => setSelectedId(m.id)}
                  style={{ cursor: 'pointer' }}
                >
                  {isSel && (
                    <circle cx={cx} cy={cy} r={12} fill={col} opacity={0.18} />
                  )}
                  <circle
                    cx={cx}
                    cy={cy}
                    r={m.kind === 'looped' ? 7.5 : 6}
                    fill={col}
                    stroke={isSel ? '#111' : '#fff'}
                    strokeWidth={isSel ? 2 : 1.5}
                  />
                  <text
                    x={cx + (cx > w - 150 ? -10 : 10)}
                    y={cy + 3.5}
                    textAnchor={cx > w - 150 ? 'end' : 'start'}
                    fontSize={10}
                    fontWeight={isSel ? 700 : 500}
                    fill={isSel ? '#111' : '#4a4945'}
                  >
                    {m.label.replace('Isotropic ', '').replace('Pyramidal ', '')}
                  </text>
                </g>
              );
            })}
          </svg>
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: '8px 18px', fontSize: 11.5, color: 'var(--ink-secondary)', marginTop: 4 }}>
            <span><span className="legend-dot" style={{ background: '#1d5fa7' }} />Isotropic CNN (Looped)</span>
            <span><span className="legend-dot" style={{ background: '#525866' }} />Isotropic CNN (Deep)</span>
            <span><span className="legend-dot" style={{ background: '#197a6e' }} />Pyramidal ResNet (Looped)</span>
            <span><span className="legend-dot" style={{ background: '#c24d2c' }} />Looped ViT</span>
          </div>
        </div>

        {/* Selected model detail panel */}
        {selected && (
          <div
            style={{
              background: '#faf9f6',
              border: '1px solid var(--border)',
              borderRadius: 6,
              padding: 14,
            }}
          >
            <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 4 }}>
              <span className="legend-dot" style={{ background: colorForModel(selected), margin: 0 }} />
              <strong style={{ fontSize: 14 }}>{selected.label}</strong>
            </div>
            <div style={{ fontSize: 12.5, color: 'var(--ink-secondary)', marginBottom: 12 }}>
              {selected.description}
            </div>
            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(2, 1fr)', gap: 8, marginBottom: 12 }}>
              <div className="metric-chip" style={{ minWidth: 0, background: '#fff' }}>
                <span className="k">Best Val Acc</span>
                <span className="v">{(selected.bestValAcc * 100).toFixed(1)}%</span>
              </div>
              <div className="metric-chip" style={{ minWidth: 0, background: '#fff' }}>
                <span className="k">Params</span>
                <span className="v">{(selected.params / 1e6).toFixed(2)}M</span>
              </div>
              <div className="metric-chip" style={{ minWidth: 0, background: '#fff' }}>
                <span className="k">FLOPs</span>
                <span className="v">{(selected.flops / 1e9).toFixed(2)}G</span>
              </div>
              <div className="metric-chip" style={{ minWidth: 0, background: '#fff' }}>
                <span className="k">Train Time</span>
                <span className="v">{selected.trainSeconds.toFixed(0)}s</span>
              </div>
            </div>

            <div style={{ fontSize: 10.5, fontWeight: 600, textTransform: 'uppercase', letterSpacing: '0.06em', color: 'var(--ink-muted)', marginBottom: 4 }}>
              Training Curve (Train dashed / Val solid)
            </div>
            <svg viewBox={`0 0 ${cw} ${ch}`} style={{ width: '100%', height: 'auto', background: '#fff', border: '1px solid var(--border)', borderRadius: 4 }}>
              {[0, 0.25, 0.5, 0.75, 1.0].map((v) => (
                <g key={v}>
                  <line x1={cp.l} y1={csy(v)} x2={cw - cp.r} y2={csy(v)} stroke="#f0eee8" />
                  <text x={cp.l - 5} y={csy(v) + 3} textAnchor="end" fontSize={9} fill="#74726b">
                    {(v * 100).toFixed(0)}%
                  </text>
                </g>
              ))}
              <path d={trPath} fill="none" stroke={colorForModel(selected)} strokeWidth={1.4} strokeDasharray="3 2" opacity={0.6} />
              <path d={valPath} fill="none" stroke={colorForModel(selected)} strokeWidth={2} />
              <text x={cp.l + (cw - cp.l - cp.r) / 2} y={ch - 6} textAnchor="middle" fontSize={9.5} fill="#74726b">
                Epoch (1 → {maxEp})
              </text>
            </svg>
          </div>
        )}
      </div>
    </FigurePlate>
  );
};
