import React, { useMemo, useState } from 'react';
import { Act2MazesData, Act2SamplesData } from '../types/data';
import { FigurePlate } from './Layout';

const MODEL_COLORS: Record<string, string> = {
  maze_cnn_looped: '#1d4e89',
  maze_cnn_normal: '#525866',
  maze_vit_looped: '#c84b31',
};

export const Act2OodScalingChart: React.FC<{
  data: Act2MazesData | null;
  samplesData: Act2SamplesData | null;
}> = ({ data, samplesData }) => {
  const sizes = data?.testSizes ?? [];
  const [selectedSize, setSelectedSize] = useState<number>(sizes.includes(25) ? 25 : sizes[sizes.length - 1] ?? 19);
  const [metric, setMetric] = useState<'exactAcc' | 'pathF1'>('exactAcc');
  const [sampleIdx, setSampleIdx] = useState<number>(0);
  const [snapIdx, setSnapIdx] = useState<number>(4);

  const sampleList = samplesData?.samples ?? [];
  const activeSample = sampleList[Math.min(sampleIdx, Math.max(0, sampleList.length - 1))];

  const sizeKey = `${selectedSize}x${selectedSize}`;

  const chartData = useMemo(() => {
    if (!data) return [];
    return data.models.map((m) => ({
      id: m.id,
      label: m.label,
      isLooped: m.isLooped,
      color: MODEL_COLORS[m.id] ?? '#1d4e89',
      entry: m.ood[sizeKey],
    }));
  }, [data, sizeKey]);

  if (!data || !sizes.length) return null;

  const w = 580;
  const h = 305;
  const pad = { l: 58, r: 24, t: 34, b: 44 };
  const iw = w - pad.l - pad.r;
  const ih = h - pad.t - pad.b;
  const maxT = Math.max(...data.evalLoopBudgets, data.trainSteps);
  const sx = (t: number) => pad.l + ((t - 1) / Math.max(maxT - 1, 1)) * iw;
  const sy = (v: number) => pad.t + ih * (1 - v);

  // Filter X tick labels so adjacent labels always have at least 32px clearance
  const labeledXTicks: number[] = [];
  for (const t of data.evalLoopBudgets) {
    if (labeledXTicks.length === 0 || sx(t) - sx(labeledXTicks[labeledXTicks.length - 1]) >= 32) {
      labeledXTicks.push(t);
    }
  }
  const lastBudget = data.evalLoopBudgets[data.evalLoopBudgets.length - 1];
  if (lastBudget !== undefined && !labeledXTicks.includes(lastBudget)) {
    if (labeledXTicks.length > 0 && sx(lastBudget) - sx(labeledXTicks[labeledXTicks.length - 1]) < 26) {
      labeledXTicks.pop();
    }
    labeledXTicks.push(lastBudget);
  }

  // Small multiples overview bar across all grid sizes (at best budget per model)
  const renderMazeMini = (modelId: string, title: string) => {
    if (!activeSample) return null;
    const mPred = activeSample.models[modelId];
    if (!mPred || !mPred.snapshots.length) return null;
    const snap = mPred.snapshots[Math.min(snapIdx, mPred.snapshots.length - 1)];
    const sz = activeSample.size;

    return (
      <div style={{ background: '#fcfcfa', border: '1px solid var(--border)', borderRadius: 6, padding: 10 }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 11.5, marginBottom: 6 }}>
          <strong style={{ color: MODEL_COLORS[modelId] ?? '#1a1a18' }}>{title}</strong>
          <span style={{ fontFamily: 'var(--font-mono)', fontSize: 10.5, color: 'var(--ink-muted)' }}>
            t={snap.step}/{mPred.steps}
          </span>
        </div>
        <div
          style={{
            display: 'grid',
            gridTemplateColumns: `repeat(${sz}, 1fr)`,
            width: '100%',
            aspectRatio: '1 / 1',
            background: '#1e1f22',
            borderRadius: 4,
            overflow: 'hidden',
          }}
        >
          {activeSample.openGrid.flatMap((row, r) =>
            row.map((isOpen, c) => {
              const isStart = activeSample.start[0] === r && activeSample.start[1] === c;
              const isGoal = activeSample.goal[0] === r && activeSample.goal[1] === c;
              const prob = snap.probs[r]?.[c] ?? 0;
              let bg = '#27292e';
              if (isOpen) {
                bg =
                  prob > 0.05
                    ? `rgba(29, 95, 167, ${Math.min(1, prob * 0.95).toFixed(2)})`
                    : '#ffffff';
                if (modelId === 'maze_vit_looped' && prob > 0.05) {
                  bg = `rgba(194, 77, 44, ${Math.min(1, prob * 0.95).toFixed(2)})`;
                }
                if (modelId === 'maze_cnn_normal' && prob > 0.05) {
                  bg = `rgba(82, 88, 102, ${Math.min(1, prob * 0.95).toFixed(2)})`;
                }
              }
              if (isStart) bg = '#1e6f5c';
              if (isGoal) bg = '#d9381e';
              return <div key={`${r}-${c}`} style={{ background: bg }} />;
            })
          )}
        </div>
      </div>
    );
  };

  return (
    <FigurePlate
      id="fig-act2-ood"
      label="Figure 8"
      title="The Core Result: Test-Time Compute Scaling on Unseen Larger Mazes"
      controls={
        <>
          <div className="seg-group" role="group" aria-label="Maze grid size">
            {sizes.map((sz) => (
              <button
                key={sz}
                type="button"
                className={`seg-btn ${selectedSize === sz ? 'active' : ''}`}
                onClick={() => setSelectedSize(sz)}
              >
                {sz}×{sz}
                {data.trainSizes.includes(sz) ? ' · ID' : ' · OOD'}
              </button>
            ))}
          </div>
          <div className="seg-group">
            <button type="button" className={`seg-btn ${metric === 'exactAcc' ? 'active' : ''}`} onClick={() => setMetric('exactAcc')}>
              Exact Match
            </button>
            <button type="button" className={`seg-btn ${metric === 'pathF1' ? 'active' : ''}`} onClick={() => setMetric('pathF1')}>
              Path F1
            </button>
          </div>
        </>
      }
      caption={
        <>
          <strong>Trained only on 9×9 and 13×13 mazes with {data.trainSteps} training steps.</strong>{' '}
          Grid sizes marked <code>ID</code> match the training sizes; sizes marked <code>OOD</code>{' '}
          (out of distribution) are larger than any maze the models saw during training. The
          fixed-depth CNN always executes the same number of layers, so it appears as a flat dashed
          reference line. A looped model can run extra iterations at test time (<code>T</code>),
          giving signals more passes to travel along winding corridors.
        </>
      }
    >
      <div className="grid-aside">
        <div>
          <svg viewBox={`0 0 ${w} ${h}`} style={{ width: '100%', height: 'auto' }}>
            {/* Y grid */}
            {[0, 0.2, 0.4, 0.6, 0.8, 1.0].map((v) => (
              <g key={v}>
                <line x1={pad.l} y1={sy(v)} x2={w - pad.r} y2={sy(v)} stroke="#ebe9e3" />
                <text x={pad.l - 8} y={sy(v) + 3.5} textAnchor="end" fontSize={10} fill="#74726b">
                  {(v * 100).toFixed(0)}%
                </text>
              </g>
            ))}
            {/* X gridlines (all budgets) */}
            {data.evalLoopBudgets.map((t) => (
              <line key={`xg-${t}`} x1={sx(t)} y1={pad.t} x2={sx(t)} y2={h - pad.b} stroke="#f3f1ec" />
            ))}
            {/* X tick labels (spaced cleanly >= 32px) */}
            {labeledXTicks.map((t) => (
              <text key={`xt-${t}`} x={sx(t)} y={h - pad.b + 15} textAnchor="middle" fontSize={10} fill="#74726b">
                {t}
              </text>
            ))}

            {/* Shaded extrapolation zone */}
            <rect
              x={sx(data.trainSteps)}
              y={pad.t}
              width={w - pad.r - sx(data.trainSteps)}
              height={ih}
              fill="rgba(29, 95, 167, 0.04)"
            />
            <line
              x1={sx(data.trainSteps)}
              y1={pad.t}
              x2={sx(data.trainSteps)}
              y2={h - pad.b}
              stroke="#1d4e89"
              strokeWidth={1.2}
              strokeDasharray="4 3"
              opacity={0.65}
            />
            <text x={sx(data.trainSteps) + 4} y={18} fontSize={9.5} fontWeight={600} fill="#1d4e89">
              Test-time extrapolation (T &gt; {data.trainSteps})
            </text>

            {/* Curves */}
            {chartData.map((m) => {
              if (!m.entry) return null;
              const pts = m.entry.results;
              if (!m.isLooped && pts.length === 1) {
                const val = pts[0][metric];
                const y = sy(val);
                const labelY = val > 0.85 ? y + 14 : y - 7;
                return (
                  <g key={m.id}>
                    <line
                      x1={pad.l}
                      y1={y}
                      x2={w - pad.r}
                      y2={y}
                      stroke={m.color}
                      strokeWidth={2}
                      strokeDasharray="6 4"
                    />
                    <text
                      x={w - pad.r - 4}
                      y={labelY}
                      textAnchor="end"
                      fontSize={10}
                      fill={m.color}
                      fontWeight={600}
                      paintOrder="stroke"
                      stroke="#ffffff"
                      strokeWidth={4}
                      strokeLinejoin="round"
                    >
                      Fixed depth {data.trainSteps} ({(val * 100).toFixed(1)}%)
                    </text>
                  </g>
                );
              }
              const path = pts
                .map((p, i) => `${i === 0 ? 'M' : 'L'} ${sx(p.steps)} ${sy(p[metric])}`)
                .join(' ');
              return (
                <g key={m.id}>
                  <path d={path} fill="none" stroke={m.color} strokeWidth={2.5} />
                  {pts.map((p) => (
                    <circle key={p.steps} cx={sx(p.steps)} cy={sy(p[metric])} r={3.5} fill={m.color} stroke="#fff" strokeWidth={1} />
                  ))}
                </g>
              );
            })}

            <text x={pad.l + iw / 2} y={h - 9} textAnchor="middle" fontSize={11} fontWeight={600} fill="#4a4945">
              Test-Time Loop Budget (T)
            </text>
            <text
              x={15}
              y={pad.t + ih / 2}
              textAnchor="middle"
              fontSize={11}
              fontWeight={600}
              fill="#4a4945"
              transform={`rotate(-90 15 ${pad.t + ih / 2})`}
            >
              {metric === 'exactAcc' ? 'Exact-Match Accuracy (%)' : 'Path Pixel F1 (%)'}
            </text>
          </svg>
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: '6px 16px', fontSize: 11.5, color: 'var(--ink-secondary)', marginTop: 4 }}>
            {chartData.map((m) => (
              <span key={m.id}>
                <span className="legend-dot" style={{ background: m.color }} />
                {m.label} ({(m.id === 'maze_cnn_normal' ? 'fixed' : 'scales')})
              </span>
            ))}
          </div>
        </div>

        {/* Summary table across all grid sizes */}
        <div style={{ background: '#f2eee4', border: '1px solid var(--border)', borderRadius: 6, padding: 14, minWidth: 0 }}>
          <div style={{ fontSize: 11.5, fontWeight: 700, textTransform: 'uppercase', letterSpacing: '0.06em', color: 'var(--ink-muted)', marginBottom: 8 }}>
            Peak {metric === 'exactAcc' ? 'Exact Match' : 'Path F1'} Across All Sizes
          </div>
          <div style={{ overflowX: 'auto', WebkitOverflowScrolling: 'touch' }}>
            <table className="data-table" style={{ fontSize: 11.5 }}>
              <thead>
                <tr>
                  <th>Size</th>
                  <th className="num">Mean Len</th>
                  {data.models.map((m) => (
                    <th key={m.id} className="num" style={{ color: MODEL_COLORS[m.id] }}>
                      {m.id === 'maze_cnn_normal' ? 'Normal' : m.id === 'maze_cnn_looped' ? 'Loop CNN' : 'Loop ViT'}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {sizes.map((sz) => {
                  const k = `${sz}x${sz}`;
                  const len = data.models[0]?.ood[k]?.meanPathLen ?? 0;
                  return (
                    <tr
                      key={k}
                      className={sz === selectedSize ? 'highlight' : undefined}
                      style={{ cursor: 'pointer' }}
                      onClick={() => setSelectedSize(sz)}
                    >
                      <td>
                        <strong>{k}</strong>{' '}
                        <span style={{ fontSize: 9.5, color: 'var(--ink-muted)' }}>
                          {data.trainSizes.includes(sz) ? 'ID' : 'OOD'}
                        </span>
                      </td>
                      <td className="num">{len.toFixed(0)}</td>
                      {data.models.map((m) => {
                        const entry = m.ood[k];
                        const best = entry ? Math.max(...entry.results.map((r) => r[metric])) : 0;
                        return (
                          <td key={m.id} className="num">
                            {(best * 100).toFixed(1)}%
                          </td>
                        );
                      })}
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
          <div style={{ marginTop: 10, fontSize: 11, color: 'var(--ink-muted)', lineHeight: 1.45, overflowWrap: 'anywhere' }}>
            Model parameter counts:{' '}
            {data.models.map((m) => `${m.id === 'maze_cnn_normal' ? 'Normal' : m.id === 'maze_cnn_looped' ? 'Loop CNN' : 'Loop ViT'}: ${(m.params / 1000).toFixed(0)}K`).join(' · ')}.
          </div>
        </div>
      </div>

      {/* Precomputed side-by-side rollout inspector */}
      {activeSample && (
        <div style={{ marginTop: 22, paddingTop: 18, borderTop: '1px solid var(--border)' }}>
          <div style={{ display: 'flex', flexWrap: 'wrap', justifyContent: 'space-between', alignItems: 'center', gap: 10, marginBottom: 12 }}>
            <div style={{ fontSize: 12.5, fontWeight: 600 }}>
              Precomputed Rollout Inspector:{' '}
              <span style={{ color: 'var(--ink-muted)', fontWeight: 400 }}>
                {activeSample.size}×{activeSample.size} maze (optimal path length: {activeSample.pathLen})
              </span>
            </div>
            <div className="ctrl-row">
              <div className="seg-group">
                {sampleList.map((s, idx) => (
                  <button
                    key={s.id}
                    type="button"
                    className={`seg-btn ${idx === sampleIdx ? 'active' : ''}`}
                    onClick={() => setSampleIdx(idx)}
                  >
                    {s.size}×{s.size} #{idx % 2 + 1}
                  </button>
                ))}
              </div>
              <label className="slider-wrap">
                <span>Snapshot</span>
                <input
                  type="range"
                  min={0}
                  max={Math.max(0, (activeSample.models['maze_cnn_looped']?.snapshots.length ?? 1) - 1)}
                  value={snapIdx}
                  onChange={(e) => setSnapIdx(Number(e.target.value))}
                />
              </label>
            </div>
          </div>
          <div className="grid-3">
            {renderMazeMini('maze_cnn_normal', `Deep Normal CNN (${data.trainSteps}×)`)}
            {renderMazeMini('maze_cnn_looped', 'Looped Recall CNN')}
            {renderMazeMini('maze_vit_looped', 'Looped ViT')}
          </div>
        </div>
      )}
    </FigurePlate>
  );
};
