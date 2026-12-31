import React, { useState } from 'react';
import { Act1AblationsData, Act1ModelRecord } from '../types/data';
import { FigurePlate } from './Layout';

type TabId = 'norm' | 'injection' | 'supervision';

const MiniLineChart: React.FC<{
  title: string;
  yLabel: string;
  series: { label: string; color: string; xs: number[]; ys: number[]; dashed?: boolean }[];
  yUnit?: string;
  refX?: number;
}> = ({ title, yLabel, series, yUnit = '', refX }) => {
  const w = 450;
  const h = 248;
  const pad = { l: 58, r: 18, t: 30, b: 40 };
  const iw = w - pad.l - pad.r;
  const ih = h - pad.t - pad.b;

  const allX = series.flatMap((s) => s.xs);
  const allY = series.flatMap((s) => s.ys);
  const xMin = Math.min(1, ...allX);
  const xMax = Math.max(8, ...allX);
  const rawYMin = Math.min(...allY);
  const rawYMax = Math.max(...allY);
  const yPad = Math.max((rawYMax - rawYMin) * 0.14, yUnit === '%' ? 5 : 0.1);
  const yMin = yUnit === '%' ? Math.max(0, rawYMin - yPad) : rawYMin - yPad;
  const yMax = yUnit === '%' ? Math.min(100, rawYMax + yPad) : rawYMax + yPad;

  const sx = (x: number) => pad.l + ((x - xMin) / Math.max(xMax - xMin, 1e-6)) * iw;
  const sy = (y: number) => pad.t + ih - ((y - yMin) / Math.max(yMax - yMin, 1e-6)) * ih;

  return (
    <div style={{ background: '#fcfcfa', border: '1px solid var(--border)', borderRadius: 6, padding: 12 }}>
      <div style={{ fontSize: 12, fontWeight: 600, color: 'var(--ink)', marginBottom: 6 }}>{title}</div>
      <svg viewBox={`0 0 ${w} ${h}`} style={{ width: '100%', height: 'auto' }}>
        {[0, 0.25, 0.5, 0.75, 1].map((f) => {
          const v = yMin + f * (yMax - yMin);
          const y = sy(v);
          return (
            <g key={f}>
              <line x1={pad.l} y1={y} x2={w - pad.r} y2={y} stroke="#ebe9e3" />
              <text x={pad.l - 8} y={y + 3.5} textAnchor="end" fontSize={10} fill="#74726b">
                {yUnit === '%' ? `${v.toFixed(0)}%` : v.toFixed(2)}
              </text>
            </g>
          );
        })}
        {[1, 4, 8, 12, 16].filter((t) => t <= xMax).map((t) => (
          <g key={t}>
            <line x1={sx(t)} y1={pad.t} x2={sx(t)} y2={h - pad.b} stroke="#f0eee8" />
            <text x={sx(t)} y={h - pad.b + 14} textAnchor="middle" fontSize={10} fill="#74726b">
              {t}
            </text>
          </g>
        ))}

        {refX !== undefined && refX <= xMax && (
          <g>
            <line x1={sx(refX)} y1={pad.t} x2={sx(refX)} y2={h - pad.b} stroke="#989284" strokeDasharray="4 3" />
            <text
              x={sx(refX)}
              y={pad.t - 9}
              textAnchor="middle"
              fontSize={9.5}
              fontWeight={600}
              fill="#74726b"
              paintOrder="stroke"
              stroke="#fcfcfa"
              strokeWidth={3}
            >
              T = {refX} (train)
            </text>
          </g>
        )}

        {series.map((s) => {
          const d = s.xs.map((x, i) => `${i === 0 ? 'M' : 'L'} ${sx(x)} ${sy(s.ys[i])}`).join(' ');
          return (
            <g key={s.label}>
              <path
                d={d}
                fill="none"
                stroke={s.color}
                strokeWidth={2.2}
                strokeDasharray={s.dashed ? '5 3' : undefined}
              />
              {s.xs.map((x, i) => (
                <circle key={i} cx={sx(x)} cy={sy(s.ys[i])} r={2.8} fill={s.color} />
              ))}
            </g>
          );
        })}

        <text x={pad.l + iw / 2} y={h - 6} textAnchor="middle" fontSize={10.5} fill="#4a4945">
          Loop Iteration t
        </text>
        <text
          x={14}
          y={pad.t + ih / 2}
          textAnchor="middle"
          fontSize={10.5}
          fill="#4a4945"
          transform={`rotate(-90 14 ${pad.t + ih / 2})`}
        >
          {yLabel}
        </text>
      </svg>
      <div style={{ display: 'flex', flexWrap: 'wrap', gap: '6px 14px', marginTop: 6, fontSize: 11, color: 'var(--ink-secondary)' }}>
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

export const AblationLab: React.FC<{ data: Act1AblationsData | null }> = ({ data }) => {
  const [tab, setTab] = useState<TabId>('norm');
  if (!data || !data.ablations.length) return null;

  const byId = (id: string): Act1ModelRecord | undefined =>
    data.ablations.find((m) => m.id === id);

  const base = byId('abl_baseline_ln_inj_prog');
  const bn = byId('abl_batchnorm_trap');
  const noInj = byId('abl_no_input_injection');
  const finalOnly = byId('abl_final_loss_only');
  const stepEmb = byId('abl_step_embed');

  if (!base) return null;

  return (
    <FigurePlate
      id="fig-ablations"
      label="Figure 4"
      title="Ablation Lab: What Actually Breaks When You Loop a CNN?"
      controls={
        <div className="seg-group" role="tablist">
          <button type="button" className={`seg-btn ${tab === 'norm' ? 'active' : ''}`} onClick={() => setTab('norm')}>
            1. BatchNorm Trap
          </button>
          <button type="button" className={`seg-btn ${tab === 'injection' ? 'active' : ''}`} onClick={() => setTab('injection')}>
            2. Input Injection (x₀)
          </button>
          <button type="button" className={`seg-btn ${tab === 'supervision' ? 'active' : ''}`} onClick={() => setTab('supervision')}>
            3. Loss & Step Embeds
          </button>
        </div>
      }
      caption={
        <>
          <strong>Single-variable ablations</strong> on Imagenette ({data.epochs} epochs). Every
          curve uses the same isotropic ConvNeXt-style architecture with one design choice changed.{' '}
          {tab === 'norm' &&
            'Shared BatchNorm2d keeps one running mean and variance across every loop iteration, so the statistics measured on step 1 do not match the features produced on step 8.'}
          {tab === 'injection' &&
            'Without feeding the initial stem features x₀ back into each loop, repeated residual updates lose direct access to early visual details. That effect tends to grow past 8 training steps.'}
          {tab === 'supervision' &&
            'When the loss is applied only to the final step, intermediate iterations are never trained to produce useful predictions, so early exits stay poor. Learned step embeddings tell the block which iteration it is on, which can help within the training range while complicating extrapolation past T = 8.'}
        </>
      }
    >
      {tab === 'norm' && bn && (
        <div className="grid-2">
          <MiniLineChart
            title="Validation Accuracy Across Loop Steps"
            yLabel="Accuracy (%)"
            yUnit="%"
            refX={data.defaultSteps}
            series={[
              {
                label: 'LayerNorm2d (Baseline)',
                color: '#1d5fa7',
                xs: base.dynamics.steps,
                ys: base.dynamics.stepAccuracies.map((v) => v * 100),
              },
              {
                label: 'Shared BatchNorm2d (Trap)',
                color: '#b42318',
                xs: bn.dynamics.steps,
                ys: bn.dynamics.stepAccuracies.map((v) => v * 100),
                dashed: true,
              },
            ]}
          />
          <MiniLineChart
            title="Latent Activation Std Dev Across Steps"
            yLabel="Std Dev (σ)"
            refX={data.defaultSteps}
            series={[
              {
                label: 'LayerNorm2d (Baseline)',
                color: '#1d5fa7',
                xs: base.dynamics.steps,
                ys: base.dynamics.actStds,
              },
              {
                label: 'Shared BatchNorm2d (Trap)',
                color: '#b42318',
                xs: bn.dynamics.steps,
                ys: bn.dynamics.actStds,
                dashed: true,
              },
            ]}
          />
        </div>
      )}

      {tab === 'injection' && noInj && (
        <div className="grid-2">
          <MiniLineChart
            title="Anytime & Extrapolation Accuracy (T = 1..16)"
            yLabel="Accuracy (%)"
            yUnit="%"
            refX={data.defaultSteps}
            series={[
              {
                label: 'With Input Injection (x₀)',
                color: '#1d5fa7',
                xs: base.dynamics.steps,
                ys: base.dynamics.stepAccuracies.map((v) => v * 100),
              },
              {
                label: 'No Input Injection',
                color: '#b87a14',
                xs: noInj.dynamics.steps,
                ys: noInj.dynamics.stepAccuracies.map((v) => v * 100),
                dashed: true,
              },
            ]}
          />
          <MiniLineChart
            title="Relative Residual ‖hₜ − hₜ₋₁‖ / ‖hₜ‖"
            yLabel="Relative Delta"
            refX={data.defaultSteps}
            series={[
              {
                label: 'With Input Injection (x₀)',
                color: '#1d5fa7',
                xs: base.dynamics.steps,
                ys: base.dynamics.relResiduals,
              },
              {
                label: 'No Input Injection',
                color: '#b87a14',
                xs: noInj.dynamics.steps,
                ys: noInj.dynamics.relResiduals,
                dashed: true,
              },
            ]}
          />
        </div>
      )}

      {tab === 'supervision' && (
        <div className="grid-2">
          <MiniLineChart
            title="Anytime Readability & Extrapolation"
            yLabel="Accuracy (%)"
            yUnit="%"
            refX={data.defaultSteps}
            series={[
              {
                label: 'Progressive Loss (Baseline)',
                color: '#1d5fa7',
                xs: base.dynamics.steps,
                ys: base.dynamics.stepAccuracies.map((v) => v * 100),
              },
              ...(finalOnly
                ? [
                    {
                      label: 'Final-Step Loss Only',
                      color: '#525866',
                      xs: finalOnly.dynamics.steps,
                      ys: finalOnly.dynamics.stepAccuracies.map((v) => v * 100),
                      dashed: true,
                    },
                  ]
                : []),
              ...(stepEmb
                ? [
                    {
                      label: 'With Learned Step Embed',
                      color: '#c24d2c',
                      xs: stepEmb.dynamics.steps,
                      ys: stepEmb.dynamics.stepAccuracies.map((v) => v * 100),
                    },
                  ]
                : []),
            ]}
          />
          <div style={{ background: '#fcfcfa', border: '1px solid var(--border)', borderRadius: 6, padding: 14 }}>
            <div style={{ fontSize: 12, fontWeight: 600, marginBottom: 10 }}>Summary Metrics (Best Val Acc)</div>
            <table className="data-table">
              <thead>
                <tr>
                  <th>Variant</th>
                  <th className="num">t = 4</th>
                  <th className="num">t = 8</th>
                  <th className="num">t = max</th>
                </tr>
              </thead>
              <tbody>
                {[base, finalOnly, stepEmb, bn, noInj]
                  .filter((m): m is Act1ModelRecord => Boolean(m))
                  .map((m) => {
                    const accs = m.dynamics.stepAccuracies;
                    const at = (k: number) =>
                      accs[Math.min(k - 1, accs.length - 1)] * 100;
                    return (
                      <tr key={m.id} className={m.id === base.id ? 'highlight' : undefined}>
                        <td>{m.label}</td>
                        <td className="num">{at(4).toFixed(1)}%</td>
                        <td className="num">{at(data.defaultSteps).toFixed(1)}%</td>
                        <td className="num">{(accs[accs.length - 1] * 100).toFixed(1)}%</td>
                      </tr>
                    );
                  })}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </FigurePlate>
  );
};
