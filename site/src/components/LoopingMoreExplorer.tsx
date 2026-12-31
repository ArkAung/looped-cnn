import React, { useState } from 'react';
import { Act1InternalsData, LoopingTransitions } from '../types/data';

interface Props {
  data: Act1InternalsData | null;
}

type SweepMetric = 'accuracy' | 'meanEntropy' | 'flipRate';

const METRIC_META: Record<SweepMetric, { label: string; yFmt: (v: number) => string; desc: string }> = {
  accuracy: {
    label: 'Top-1 Accuracy',
    yFmt: (v) => `${(v * 100).toFixed(0)}%`,
    desc: 'Share of validation photographs classified correctly at each loop step.',
  },
  meanEntropy: {
    label: 'Prediction Entropy',
    yFmt: (v) => v.toFixed(2),
    desc: 'Average uncertainty over the 10 classes in nats (lower means more confident).',
  },
  flipRate: {
    label: 'Class Flip Rate',
    yFmt: (v) => `${(v * 100).toFixed(1)}%`,
    desc: 'Fraction of images whose top-1 predicted class changed from step t-1 to step t.',
  },
};

const TransitionBar: React.FC<{ title: string; tr: LoopingTransitions; total: number }> = ({ title, tr, total }) => {
  const denom = Math.max(total, 1);
  const segs = [
    { k: 'Stayed Right', v: tr.stayedRight, color: '#1e6f5c' },
    { k: 'Wrong -> Right', v: tr.wrongToRight, color: '#1d4e89' },
    { k: 'Right -> Wrong', v: tr.rightToWrong, color: '#c84b31' },
    { k: 'Stayed Wrong', v: tr.stayedWrong, color: '#d4cfc2' },
  ];
  return (
    <div style={{ marginBottom: 12 }}>
      <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 11.4, marginBottom: 3 }}>
        <strong>{title}</strong>
        <span style={{ fontFamily: 'var(--font-mono)', fontSize: 10.6, color: 'var(--ink-secondary)' }}>
          <span style={{ color: '#1d4e89' }}>+{tr.wrongToRight}</span> fixed ·{' '}
          <span style={{ color: '#c84b31' }}>-{tr.rightToWrong}</span> broken
        </span>
      </div>
      <div style={{ display: 'flex', height: 14, border: '1px solid var(--border-strong)', overflow: 'hidden' }}>
        {segs.map((s) => (
          <div
            key={s.k}
            title={`${s.k}: ${s.v} (${((s.v / denom) * 100).toFixed(1)}%)`}
            style={{
              width: `${(s.v / denom) * 100}%`,
              background: s.color,
            }}
          />
        ))}
      </div>
    </div>
  );
};

export const LoopingMoreExplorer: React.FC<Props> = ({ data }) => {
  const [metric, setMetric] = useState<SweepMetric>('accuracy');
  const [transModel, setTransModel] = useState<'iso_cnn_looped_1x8' | 'vit_looped'>('iso_cnn_looped_1x8');

  if (!data) {
    return (
      <figure className="figure-plate">
        <div className="figure-body" style={{ color: 'var(--ink-muted)', fontSize: 13 }}>
          Loading full validation looping sweep...
        </div>
      </figure>
    );
  }

  const cnn = data.loopingMore['iso_cnn_looped_1x8'];
  const vit = data.loopingMore['vit_looped'];
  const steps = cnn?.steps ?? vit?.steps ?? [];
  if (steps.length === 0) return null;

  const maxT = steps[steps.length - 1];
  const trainT = data.trainSteps;

  const W = 720;
  const H = 290;
  const pad = { l: 58, r: 28, t: 36, b: 48 };
  const plotW = W - pad.l - pad.r;
  const plotH = H - pad.t - pad.b;

  const allVals = [
    ...(cnn ? cnn[metric] : []),
    ...(vit ? vit[metric] : []),
  ];
  let yMin = 0;
  let yMax = Math.max(...allVals, 0.05) * 1.12;
  if (metric === 'accuracy') {
    const minAcc = Math.min(...allVals);
    yMin = Math.max(0, Math.floor((minAcc - 0.06) * 10) / 10);
    yMax = Math.min(1, Math.ceil((Math.max(...allVals) + 0.04) * 10) / 10);
  }

  const sx = (t: number) => pad.l + ((t - 1) / Math.max(maxT - 1, 1)) * plotW;
  const sy = (v: number) => pad.t + plotH - ((v - yMin) / Math.max(yMax - yMin, 1e-6)) * plotH;

  const pathFor = (vals: number[]) =>
    vals.map((v, i) => `${i === 0 ? 'M' : 'L'} ${sx(steps[i]).toFixed(1)} ${sy(v).toFixed(1)}`).join(' ');

  const xTicks = steps.filter((t) => t === 1 || t === 4 || t === 8 || t === 12 || t === 16 || t === 20 || t === 24);
  const yTicks = [0, 0.25, 0.5, 0.75, 1].map((u) => yMin + u * (yMax - yMin));
  const activeSweep = data.loopingMore[transModel] ?? cnn ?? vit;

  return (
    <figure className="figure-plate" id="fig-looping-more">
      <div className="figure-header">
        <div>
          <span className="figure-label">Figure 4</span>
          <span className="figure-title">
            What Happens When You Keep Looping Past Training Depth (t = 1 to {maxT})?
          </span>
        </div>
        <div className="seg-group" role="tablist" aria-label="Looping sweep metric">
          {(['accuracy', 'meanEntropy', 'flipRate'] as SweepMetric[]).map((m) => (
            <button
              key={m}
              type="button"
              className={`seg-btn ${metric === m ? 'active' : ''}`}
              onClick={() => setMetric(m)}
            >
              {METRIC_META[m].label}
            </button>
          ))}
        </div>
      </div>

      <div className="figure-body">
        <div className="grid-aside" style={{ alignItems: 'start' }}>
          <div>
            <div style={{ display: 'flex', flexWrap: 'wrap', justifyContent: 'space-between', alignItems: 'baseline', gap: '4px 16px', marginBottom: 8 }}>
              <div style={{ fontSize: 11.4, color: 'var(--ink-muted)' }}>
                {METRIC_META[metric].desc} Evaluated across all{' '}
                <strong>{(cnn?.numVal ?? vit?.numVal ?? 0).toLocaleString()}</strong> validation images.
              </div>
              <div style={{ display: 'flex', alignItems: 'center', gap: 14, fontSize: 11, fontWeight: 600, color: '#18181b', whiteSpace: 'nowrap' }}>
                <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
                  <span style={{ display: 'inline-block', width: 14, height: 2.5, background: '#1d4e89' }} />
                  Looped ConvNeXt CNN
                </span>
                <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
                  <span style={{ display: 'inline-block', width: 14, height: 2.5, background: '#c84b31' }} />
                  Looped ViT
                </span>
              </div>
            </div>
            <svg viewBox={`0 0 ${W} ${H}`} style={{ width: '100%', height: 'auto', display: 'block', background: 'var(--surface)' }}>
              {/* Shaded extrapolation region */}
              {maxT > trainT && (
                <>
                  <rect
                    x={sx(trainT)}
                    y={pad.t}
                    width={W - pad.r - sx(trainT)}
                    height={plotH}
                    fill="rgba(179,116,22,0.075)"
                  />
                  <line
                    x1={sx(trainT)}
                    y1={pad.t}
                    x2={sx(trainT)}
                    y2={H - pad.b}
                    stroke="#b37416"
                    strokeDasharray="4 4"
                    strokeWidth={1.3}
                  />
                  <text
                    x={sx(trainT) - 6}
                    y={pad.t - 10}
                    textAnchor="end"
                    fontSize={10.2}
                    fontWeight={600}
                    fill="#945f0f"
                    fontFamily="var(--font-mono)"
                  >
                    T_train = {trainT}
                  </text>
                  <text
                    x={sx(trainT) + 8}
                    y={pad.t - 10}
                    textAnchor="start"
                    fontSize={10.2}
                    fill="#945f0f"
                    fontFamily="var(--font-mono)"
                  >
                    Extrapolated (t &gt; {trainT})
                  </text>
                </>
              )}

              {/* Grid & Y ticks */}
              {yTicks.map((tv, i) => (
                <g key={i}>
                  <line
                    x1={pad.l}
                    y1={sy(tv)}
                    x2={W - pad.r}
                    y2={sy(tv)}
                    stroke="#e5e0d4"
                    strokeWidth={1}
                  />
                  <text
                    x={pad.l - 9}
                    y={sy(tv) + 3.5}
                    textAnchor="end"
                    fontSize={10.5}
                    fill="#6d6e76"
                    fontFamily="var(--font-mono)"
                  >
                    {METRIC_META[metric].yFmt(tv)}
                  </text>
                </g>
              ))}

              {/* X ticks */}
              {xTicks.map((t) => (
                <g key={t}>
                  <line x1={sx(t)} y1={H - pad.b} x2={sx(t)} y2={H - pad.b + 5} stroke="#bdb4a1" />
                  <text
                    x={sx(t)}
                    y={H - pad.b + 19}
                    textAnchor="middle"
                    fontSize={10.5}
                    fill="#6d6e76"
                    fontFamily="var(--font-mono)"
                  >
                    {t}
                  </text>
                </g>
              ))}
              <text
                x={pad.l + plotW / 2}
                y={H - 8}
                textAnchor="middle"
                fontSize={11.5}
                fill="#42444d"
              >
                Loop iteration count (t)
              </text>

              {/* Curves */}
              {cnn && (
                <path
                  d={pathFor(cnn[metric])}
                  fill="none"
                  stroke="#1d4e89"
                  strokeWidth={2.4}
                  strokeLinejoin="round"
                />
              )}
              {vit && (
                <path
                  d={pathFor(vit[metric])}
                  fill="none"
                  stroke="#c84b31"
                  strokeWidth={2.4}
                  strokeLinejoin="round"
                />
              )}

              {/* End & train-step dots */}
              {cnn &&
                [0, trainT - 1, steps.length - 1].map((idx) => (
                  <circle
                    key={`c-${idx}`}
                    cx={sx(steps[idx])}
                    cy={sy(cnn[metric][idx])}
                    r={idx === trainT - 1 ? 4.2 : 3.2}
                    fill="#1d4e89"
                    stroke="#fdfcf9"
                    strokeWidth={1.2}
                  />
                ))}
              {vit &&
                [0, trainT - 1, steps.length - 1].map((idx) => (
                  <circle
                    key={`v-${idx}`}
                    cx={sx(steps[idx])}
                    cy={sy(vit[metric][idx])}
                    r={idx === trainT - 1 ? 4.2 : 3.2}
                    fill="#c84b31"
                    stroke="#fdfcf9"
                    strokeWidth={1.2}
                  />
                ))}

            </svg>
          </div>

          {/* Mind-change transition breakdown */}
          <div style={{ background: 'var(--surface-subtle)', border: '1px solid var(--border)', padding: 14 }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 12 }}>
              <span style={{ fontSize: 12, fontWeight: 650 }}>Mind-Change Breakdown</span>
              <div className="seg-group">
                <button
                  type="button"
                  className={`seg-btn ${transModel === 'iso_cnn_looped_1x8' ? 'active' : ''}`}
                  style={{ fontSize: 10.6, padding: '3px 7px' }}
                  onClick={() => setTransModel('iso_cnn_looped_1x8')}
                >
                  CNN
                </button>
                <button
                  type="button"
                  className={`seg-btn ${transModel === 'vit_looped' ? 'active' : ''}`}
                  style={{ fontSize: 10.6, padding: '3px 7px' }}
                  onClick={() => setTransModel('vit_looped')}
                >
                  ViT
                </button>
              </div>
            </div>

            {activeSweep && (
              <>
                <TransitionBar
                  title={`t = 1 → ${trainT} (training range)`}
                  tr={activeSweep.transitions_1_to_8}
                  total={activeSweep.numVal}
                />
                <TransitionBar
                  title={`t = ${trainT} → 16 (2× depth)`}
                  tr={activeSweep.transitions_8_to_16}
                  total={activeSweep.numVal}
                />
                <TransitionBar
                  title={`t = ${trainT} → ${maxT} (${Math.round(maxT / trainT)}× depth)`}
                  tr={activeSweep.transitions_8_to_24}
                  total={activeSweep.numVal}
                />
              </>
            )}

            <div style={{ display: 'flex', flexWrap: 'wrap', gap: '6px 12px', fontSize: 10.5, color: 'var(--ink-secondary)', marginTop: 10, paddingTop: 10, borderTop: '1px solid var(--border)' }}>
              <span><span className="legend-dot" style={{ background: '#1e6f5c' }} />Stayed Right</span>
              <span><span className="legend-dot" style={{ background: '#1d4e89' }} />Wrong → Right</span>
              <span><span className="legend-dot" style={{ background: '#c84b31' }} />Right → Wrong</span>
              <span><span className="legend-dot" style={{ background: '#d4cfc2' }} />Stayed Wrong</span>
            </div>
          </div>
        </div>
      </div>

      <figcaption className="figure-caption">
        <strong>What extra loops actually buy:</strong> Inside the training range (<code>t = 1</code>{' '}
        to <code>{trainT}</code>), repeated iterations sharply reduce prediction entropy and turn
        many wrong early guesses into right ones. Beyond <code>T_train</code>, running more loops
        typically stabilizes near a plateau or gently drifts because natural photographs only need
        limited spatial propagation compared with long algorithmic puzzles.
      </figcaption>
    </figure>
  );
};
