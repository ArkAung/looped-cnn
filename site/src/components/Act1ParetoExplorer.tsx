import React, { useMemo, useState } from 'react';
import { Act1BenchmarksData, Act1ModelRecord } from '../types/data';
import { FigurePlate } from './Layout';

function colorForModel(m: Act1ModelRecord): string {
  if (m.family === 'Pyramidal ResNet') {
    return m.kind === 'looped' ? '#1e6f5c' : '#6ea8a0';
  }
  if (m.family === 'Isotropic ViT') {
    return m.kind === 'looped' ? '#c84b31' : '#dd967f';
  }
  if (m.kind === 'shallow') return '#989284';
  if (m.kind === 'deep') return '#525866';
  return '#1d4e89';
}

function shortLabelForModel(m: Act1ModelRecord): string {
  switch (m.id) {
    case 'iso_cnn_shallow':
      return 'Shallow CNN';
    case 'iso_cnn_deep':
      return 'Deep CNN (8×)';
    case 'iso_cnn_looped_1x8':
      return 'Looped CNN (1×8)';
    case 'iso_cnn_looped_2x4':
      return 'Looped Cell (2×4)';
    case 'pyr_resnet_normal':
      return 'ResNet (Normal)';
    case 'pyr_resnet_looped':
      return 'Looped ResNet';
    case 'vit_deep':
      return 'Deep ViT (8×)';
    case 'vit_looped':
      return 'Looped ViT (1×8)';
    default:
      return m.label.replace('Isotropic ', '').replace('Pyramidal ', '');
  }
}

interface PlacedLabel {
  id: string;
  text: string;
  px: number;
  py: number;
  lx: number;
  ly: number;
  boxW: number;
  boxH: number;
  anchor: 'start' | 'end';
}

function relaxLabels(
  items: Omit<PlacedLabel, 'lx' | 'ly'>[],
  bounds: { left: number; right: number; top: number; bottom: number }
): PlacedLabel[] {
  const placed: PlacedLabel[] = items.map((it) => {
    const placeLeft = it.anchor === 'end';
    const rawX = placeLeft ? it.px - 11 : it.px + 11;
    // Clamp horizontal box cleanly inside plot bounds
    let lx = rawX;
    if (it.anchor === 'start' && lx + it.boxW > bounds.right) {
      lx = bounds.right - it.boxW;
    } else if (it.anchor === 'end' && lx - it.boxW < bounds.left) {
      lx = bounds.left + it.boxW;
    }
    return {
      ...it,
      lx,
      ly: Math.max(bounds.top + it.boxH / 2, Math.min(bounds.bottom - it.boxH / 2, it.py + 3.5)),
    };
  });

  const getBox = (p: PlacedLabel) => ({
    x0: p.anchor === 'start' ? p.lx : p.lx - p.boxW,
    x1: p.anchor === 'start' ? p.lx + p.boxW : p.lx,
    y0: p.ly - p.boxH / 2 - 2,
    y1: p.ly + p.boxH / 2 + 2,
  });

  // Deterministic iterative vertical repulsion to eliminate overlapping labels
  for (let iter = 0; iter < 40; iter++) {
    let moved = false;
    for (let i = 0; i < placed.length; i++) {
      for (let j = i + 1; j < placed.length; j++) {
        const a = placed[i];
        const b = placed[j];
        const ba = getBox(a);
        const bb = getBox(b);
        const overlapX = Math.min(ba.x1, bb.x1) - Math.max(ba.x0, bb.x0);
        const overlapY = Math.min(ba.y1, bb.y1) - Math.max(ba.y0, bb.y0);
        if (overlapX > -4 && overlapY > 0) {
          const push = overlapY / 2 + 0.8;
          if (a.ly <= b.ly) {
            a.ly -= push;
            b.ly += push;
          } else {
            a.ly += push;
            b.ly -= push;
          }
          a.ly = Math.max(bounds.top + a.boxH / 2, Math.min(bounds.bottom - a.boxH / 2, a.ly));
          b.ly = Math.max(bounds.top + b.boxH / 2, Math.min(bounds.bottom - b.boxH / 2, b.ly));
          moved = true;
        }
      }
    }
    if (!moved) break;
  }

  return placed;
}

export const Act1ParetoExplorer: React.FC<{ data: Act1BenchmarksData | null }> = ({ data }) => {
  const [xAxis, setXAxis] = useState<'params' | 'flops'>('params');
  const [selectedId, setSelectedId] = useState<string>('iso_cnn_looped_1x8');

  const models = data?.models ?? [];
  const selected = useMemo(
    () => models.find((m) => m.id === selectedId) ?? models[0] ?? null,
    [models, selectedId]
  );

  const w = 600;
  const h = 340;
  const pad = { l: 58, r: 28, t: 26, b: 48 };
  const iw = w - pad.l - pad.r;
  const ih = h - pad.t - pad.b;

  const { xMin, xMax, yMin, yMax, sx, sy, placedLabels } = useMemo(() => {
    if (!models.length) {
      return {
        xMin: 0,
        xMax: 1,
        yMin: 0,
        yMax: 100,
        sx: (_v: number) => pad.l,
        sy: (_v: number) => pad.t,
        placedLabels: [] as PlacedLabel[],
      };
    }
    const xVals = models.map((m) => (xAxis === 'params' ? m.params / 1e6 : m.flops / 1e9));
    const yVals = models.map((m) => m.bestValAcc * 100);
    const xLo = Math.max(0, Math.min(...xVals) * 0.78);
    const xHi = Math.max(...xVals) * 1.14;
    const yLo = Math.max(0, Math.floor((Math.min(...yVals) - 4) / 5) * 5);
    const yHi = Math.min(100, Math.ceil((Math.max(...yVals) + 4) / 5) * 5);

    const scaleX = (v: number) => pad.l + ((v - xLo) / Math.max(xHi - xLo, 1e-6)) * iw;
    const scaleY = (v: number) => pad.t + ih - ((v - yLo) / Math.max(yHi - yLo, 1e-6)) * ih;

    const raw = models.map((m) => {
      const text = shortLabelForModel(m);
      const px = scaleX(xAxis === 'params' ? m.params / 1e6 : m.flops / 1e9);
      const py = scaleY(m.bestValAcc * 100);
      const anchor: 'start' | 'end' = px > w - pad.r - 125 ? 'end' : 'start';
      return {
        id: m.id,
        text,
        px,
        py,
        boxW: text.length * 5.7 + 8,
        boxH: 14,
        anchor,
      };
    });

    const relaxed = relaxLabels(raw, {
      left: pad.l + 4,
      right: w - pad.r - 4,
      top: pad.t + 6,
      bottom: h - pad.b - 6,
    });

    return { xMin: xLo, xMax: xHi, yMin: yLo, yMax: yHi, sx: scaleX, sy: scaleY, placedLabels: relaxed };
  }, [models, xAxis]);

  if (!data || models.length === 0) {
    return null;
  }

  // Mini training curve for selected model
  const hist = selected?.history ?? [];
  const cw = 330;
  const ch = 165;
  const cp = { l: 40, r: 14, t: 14, b: 34 };
  const maxEp = Math.max(1, ...hist.map((p) => p.epoch));
  const midEp = Math.max(1, Math.round((1 + maxEp) / 2));
  const epTicks = maxEp <= 2 ? [1, maxEp] : [1, midEp, maxEp];
  const csx = (ep: number) => cp.l + ((ep - 1) / Math.max(maxEp - 1, 1)) * (cw - cp.l - cp.r);
  const csy = (acc: number) => cp.t + (ch - cp.t - cp.b) * (1 - acc);

  const valPath = hist.map((p, i) => `${i === 0 ? 'M' : 'L'} ${csx(p.epoch)} ${csy(p.valAcc)}`).join(' ');
  const trPath = hist.map((p, i) => `${i === 0 ? 'M' : 'L'} ${csx(p.epoch)} ${csy(p.trainAcc)}`).join(' ');

  const xTicks = 5;
  const yTicks = 5;

  return (
    <FigurePlate
      id="fig-act1-pareto"
      label="Figure 5"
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
                  <text x={pad.l - 8} y={y + 3.5} textAnchor="end" fontSize={10} fill="#74726b">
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
                  <text x={x} y={h - pad.b + 16} textAnchor="middle" fontSize={10} fill="#74726b">
                    {v.toFixed(2)}
                  </text>
                </g>
              );
            })}

            {/* Axes labels */}
            <text x={pad.l + iw / 2} y={h - 9} textAnchor="middle" fontSize={11.5} fontWeight={600} fill="#4a4945">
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
              ['iso_cnn_deep', 'iso_cnn_looped_1x8', '#1d4e89'],
              ['pyr_resnet_normal', 'pyr_resnet_looped', '#1e6f5c'],
              ['vit_deep', 'vit_looped', '#c84b31'],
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
                  opacity={0.5}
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
                </g>
              );
            })}

            {/* Collision-relaxed labels with white halo and leader lines */}
            {placedLabels.map((lbl) => {
              const isSel = selected?.id === lbl.id;
              const dist = Math.hypot(lbl.lx - lbl.px, lbl.ly - 3.5 - lbl.py);
              const showLeader = dist > 16;
              return (
                <g
                  key={`lbl-${lbl.id}`}
                  onClick={() => setSelectedId(lbl.id)}
                  style={{ cursor: 'pointer' }}
                >
                  {showLeader && (
                    <line
                      x1={lbl.px}
                      y1={lbl.py}
                      x2={lbl.anchor === 'start' ? lbl.lx - 2 : lbl.lx + 2}
                      y2={lbl.ly - 3}
                      stroke="#b9b6ae"
                      strokeWidth={1}
                    />
                  )}
                  <text
                    x={lbl.lx}
                    y={lbl.ly}
                    textAnchor={lbl.anchor}
                    fontSize={10}
                    fontWeight={isSel ? 700 : 500}
                    fill={isSel ? '#111' : '#4a4945'}
                    paintOrder="stroke"
                    stroke="#ffffff"
                    strokeWidth={3.8}
                    strokeLinejoin="round"
                  >
                    {lbl.text}
                  </text>
                </g>
              );
            })}
          </svg>
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: '8px 16px', fontSize: 11.5, color: 'var(--ink-secondary)', marginTop: 4 }}>
            <span><span className="legend-dot" style={{ background: '#1d4e89' }} />Isotropic CNN (Looped)</span>
            <span><span className="legend-dot" style={{ background: '#525866' }} />Isotropic CNN (Deep)</span>
            <span><span className="legend-dot" style={{ background: '#1e6f5c' }} />Pyramidal ResNet (Looped)</span>
            <span><span className="legend-dot" style={{ background: '#c84b31' }} />Looped ViT</span>
          </div>
        </div>

        {/* Selected model detail panel */}
        {selected && (
          <div
            style={{
              background: '#f2eee4',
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
                  <text x={cp.l - 6} y={csy(v) + 3} textAnchor="end" fontSize={9} fill="#74726b">
                    {(v * 100).toFixed(0)}%
                  </text>
                </g>
              ))}
              {epTicks.map((ep) => (
                <text key={ep} x={csx(ep)} y={ch - cp.b + 13} textAnchor="middle" fontSize={9} fill="#74726b">
                  {ep}
                </text>
              ))}
              <path d={trPath} fill="none" stroke={colorForModel(selected)} strokeWidth={1.4} strokeDasharray="3 2" opacity={0.6} />
              <path d={valPath} fill="none" stroke={colorForModel(selected)} strokeWidth={2} />
              <text x={cp.l + (cw - cp.l - cp.r) / 2} y={ch - 6} textAnchor="middle" fontSize={9.5} fill="#4a4945">
                Epoch
              </text>
            </svg>
          </div>
        )}
      </div>
    </FigurePlate>
  );
};
