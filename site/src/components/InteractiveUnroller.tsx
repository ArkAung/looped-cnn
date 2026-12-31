import React, { useMemo, useState } from 'react';
import { FigurePlate } from './Layout';

type ArchMode = 'shallow' | 'deep' | 'looped';

const GRID_SIZE = 15;

export const InteractiveUnroller: React.FC = () => {
  const [mode, setMode] = useState<ArchMode>('looped');
  const [steps, setSteps] = useState<number>(4);
  const [inputInjection, setInputInjection] = useState<boolean>(true);
  const [target, setTarget] = useState<[number, number]>([7, 7]);

  const effectiveSteps = mode === 'shallow' ? 1 : steps;
  const uniqueBlocks = mode === 'deep' ? effectiveSteps : 1;

  // Approximate unit budget for an isotropic ConvNeXt-like block (C=192, k=5)
  const stemParamsK = 499;
  const blockParamsK = inputInjection && mode !== 'shallow' ? 298 : 224;
  const totalParamsM = (stemParamsK + uniqueBlocks * blockParamsK) / 1000;
  const stemFlopsM = 112;
  const blockFlopsM = 138;
  const totalFlopsG = (stemFlopsM + effectiveSteps * blockFlopsM) / 1000;

  // For a 3x3 conv applied T times, receptive field radius is T cells in Chebyshev distance
  const rfRadius = effectiveSteps;
  const rfWidth = Math.min(GRID_SIZE, 2 * rfRadius + 1);

  const cells = useMemo(() => {
    const arr: { r: number; c: number; dist: number }[] = [];
    for (let r = 0; r < GRID_SIZE; r++) {
      for (let c = 0; c < GRID_SIZE; c++) {
        const dist = Math.max(Math.abs(r - target[0]), Math.abs(c - target[1]));
        arr.push({ r, c, dist });
      }
    }
    return arr;
  }, [target]);

  return (
    <FigurePlate
      id="fig-unroller"
      label="Figure 1"
      title="Looping Unrolled: Parameters, FLOPs, and Expanding Receptive Fields"
      controls={
        <>
          <div className="seg-group" role="group" aria-label="Architecture mode">
            {(['shallow', 'deep', 'looped'] as ArchMode[]).map((m) => (
              <button
                key={m}
                type="button"
                className={`seg-btn ${mode === m ? 'active' : ''}`}
                onClick={() => setMode(m)}
              >
                {m === 'shallow' ? 'Shallow (1×)' : m === 'deep' ? 'Deep Unrolled' : 'Looped'}
              </button>
            ))}
          </div>
          {mode !== 'shallow' && (
            <button
              type="button"
              className={`chip-btn ${inputInjection ? 'active' : ''}`}
              onClick={() => setInputInjection((v) => !v)}
            >
              Input Injection x₀: {inputInjection ? 'ON' : 'OFF'}
            </button>
          )}
          <label className="slider-wrap">
            <span>
              {mode === 'deep' ? 'Layers' : 'Loops'} <strong>T = {effectiveSteps}</strong>
            </span>
            <input
              type="range"
              min={1}
              max={10}
              value={mode === 'shallow' ? 1 : steps}
              disabled={mode === 'shallow'}
              onChange={(e) => setSteps(Number(e.target.value))}
            />
          </label>
        </>
      }
      caption={
        <>
          <strong>How looping separates parameters from computation.</strong> Hover or click any
          cell on the 2D grid to see which input locations affect it after <code>T</code> passes of
          a 3×3 convolution (this region is its <em>receptive field</em>). In the{' '}
          <strong>Looped</strong> mode, each extra iteration expands the receptive field and adds
          arithmetic work (FLOPs), while reusing the exact same set of learned weights.
        </>
      }
    >
      <div className="grid-aside">
        <div>
          <div
            style={{
              fontSize: 11,
              fontWeight: 600,
              textTransform: 'uppercase',
              letterSpacing: '0.07em',
              color: 'var(--ink-muted)',
              marginBottom: 10,
            }}
          >
            Computational Graph: {mode === 'looped' ? 'Shared Weights fθ' : 'Distinct Weights'}
          </div>
          <svg
            viewBox="0 0 540 210"
            style={{
              width: '100%',
              height: 'auto',
              background: '#fcfcfa',
              border: '1px solid var(--border)',
              borderRadius: 6,
            }}
          >
            {/* Input x0 stem */}
            <rect x={16} y={76} width={64} height={58} rx={6} fill="#eae8e1" stroke="#b9b5aa" />
            <text x={48} y={101} textAnchor="middle" fontSize={12} fontWeight={600} fill="#1a1a18">
              Stem
            </text>
            <text x={48} y={118} textAnchor="middle" fontSize={10} fill="#5f5d57">
              x₀ = s(x)
            </text>

            {/* Arrow stem -> body */}
            <line x1={80} y1={105} x2={120} y2={105} stroke="#74726b" strokeWidth={1.6} />
            <polygon points="120,101 128,105 120,109" fill="#74726b" />

            {/* Input injection rail */}
            {inputInjection && mode !== 'shallow' && (() => {
              const bw = Math.min(44, (300 - 6 * (effectiveSteps - 1)) / effectiveSteps);
              const railEndX = mode === 'looped' ? 275 : 128 + (effectiveSteps - 1) * (bw + 6) + bw / 2;
              return (
                <>
                  <path
                    d={`M 48 76 L 48 34 L ${railEndX} 34`}
                    fill="none"
                    stroke="#1e6f5c"
                    strokeWidth={1.6}
                    strokeDasharray="4 3"
                  />
                  <text
                    x={60}
                    y={24}
                    fontSize={10.5}
                    fontWeight={600}
                    fill="#1e6f5c"
                  >
                    x₀ recall rail (prevents representation drift)
                  </text>
                </>
              );
            })()}

            {mode === 'looped' ? (
              <g>
                {/* Feedback loop arc */}
                <path
                  d="M 332 105 C 378 105, 378 176, 275 176 C 172 176, 172 105, 212 105"
                  fill="none"
                  stroke="#1d4e89"
                  strokeWidth={2}
                />
                <polygon points="212,101 220,105 212,109" fill="#1d4e89" />
                <rect x={218} y={162} width={114} height={24} rx={12} fill="#edf3fb" stroke="#1d4e89" />
                <text x={275} y={178} textAnchor="middle" fontSize={11} fontWeight={600} fill="#1d4e89">
                  repeat T = {effectiveSteps}×
                </text>

                {inputInjection && (
                  <>
                    <line x1={275} y1={34} x2={275} y2={66} stroke="#1e6f5c" strokeWidth={1.6} strokeDasharray="4 3" />
                    <polygon points="271,66 275,74 279,66" fill="#1e6f5c" />
                  </>
                )}

                <rect
                  x={220}
                  y={74}
                  width={112}
                  height={62}
                  rx={8}
                  fill="#1d4e89"
                  stroke="#13457b"
                  strokeWidth={1.5}
                />
                <text x={276} y={102} textAnchor="middle" fontSize={13} fontWeight={700} fill="#ffffff">
                  fθ (shared)
                </text>
                <text x={276} y={120} textAnchor="middle" fontSize={10} fill="#dce9f7">
                  1 unique block
                </text>

                <line x1={332} y1={105} x2={446} y2={105} stroke="#74726b" strokeWidth={1.6} />
                <polygon points="446,101 454,105 446,109" fill="#74726b" />
              </g>
            ) : (
              <g>
                {Array.from({ length: effectiveSteps }).map((_, i) => {
                  const maxW = 300;
                  const gap = 6;
                  const bw = Math.min(44, (maxW - gap * (effectiveSteps - 1)) / effectiveSteps);
                  const startX = 128;
                  const x = startX + i * (bw + gap);
                  const fill = mode === 'shallow' ? '#989284' : '#525866';
                  return (
                    <g key={i}>
                      {inputInjection && mode !== 'shallow' && (
                        <line
                          x1={x + bw / 2}
                          y1={34}
                          x2={x + bw / 2}
                          y2={74}
                          stroke="#1e6f5c"
                          strokeWidth={1.2}
                          strokeDasharray="3 3"
                        />
                      )}
                      <rect x={x} y={76} width={bw} height={58} rx={5} fill={fill} />
                      <text
                        x={x + bw / 2}
                        y={109}
                        textAnchor="middle"
                        fontSize={bw < 28 ? 8.5 : 10}
                        fontWeight={600}
                        fill="#fff"
                      >
                        θ{i + 1}
                      </text>
                    </g>
                  );
                })}
                <line
                  x1={128 + effectiveSteps * (Math.min(44, (300 - 6 * (effectiveSteps - 1)) / effectiveSteps) + 6) - 6}
                  y1={105}
                  x2={446}
                  y2={105}
                  stroke="#74726b"
                  strokeWidth={1.6}
                />
                <polygon points="446,101 454,105 446,109" fill="#74726b" />
              </g>
            )}

            {/* Head */}
            <rect x={456} y={76} width={68} height={58} rx={6} fill="#eae8e1" stroke="#b9b5aa" />
            <text x={490} y={101} textAnchor="middle" fontSize={12} fontWeight={600} fill="#1a1a18">
              Head
            </text>
            <text x={490} y={118} textAnchor="middle" fontSize={10} fill="#5f5d57">
              ŷ(hₜ)
            </text>
          </svg>

          <div
            style={{
              display: 'grid',
              gridTemplateColumns: 'repeat(auto-fit, minmax(92px, 1fr))',
              gap: 8,
              marginTop: 14,
            }}
          >
            <div className="metric-chip" style={{ minWidth: 0 }}>
              <span className="k">Unique Blocks</span>
              <span className="v">{uniqueBlocks}</span>
            </div>
            <div className="metric-chip" style={{ minWidth: 0 }}>
              <span className="k">Eff. Depth</span>
              <span className="v">{effectiveSteps}</span>
            </div>
            <div className="metric-chip" style={{ minWidth: 0 }}>
              <span className="k">Est. Params</span>
              <span className="v">{totalParamsM.toFixed(2)}M</span>
            </div>
            <div className="metric-chip" style={{ minWidth: 0 }}>
              <span className="k">Est. FLOPs</span>
              <span className="v">{totalFlopsG.toFixed(2)}G</span>
            </div>
            <div className="metric-chip" style={{ minWidth: 0 }}>
              <span className="k">Rec. Field</span>
              <span className="v">{rfWidth}×{rfWidth}</span>
            </div>
          </div>
        </div>

        {/* 2D Receptive field grid */}
        <div>
          <div
            style={{
              fontSize: 11,
              fontWeight: 600,
              textTransform: 'uppercase',
              letterSpacing: '0.07em',
              color: 'var(--ink-muted)',
              marginBottom: 10,
            }}
          >
            2D Receptive Field Wave (hover / click a cell)
          </div>
          <div
            style={{
              display: 'grid',
              gridTemplateColumns: `repeat(${GRID_SIZE}, 1fr)`,
              gap: 2,
              background: '#e8e6e0',
              padding: 4,
              borderRadius: 6,
              maxWidth: 310,
              aspectRatio: '1 / 1',
            }}
          >
            {cells.map(({ r, c, dist }) => {
              const isTarget = dist === 0;
              const inField = dist <= rfRadius;
              const intensity = inField ? 1 - dist / (rfRadius + 1.5) : 0;
              let bg = '#ffffff';
              if (isTarget) {
                bg = '#c84b31';
              } else if (inField) {
                bg =
                  mode === 'looped'
                    ? `rgba(29, 95, 167, ${0.18 + intensity * 0.62})`
                    : mode === 'deep'
                      ? `rgba(82, 88, 102, ${0.18 + intensity * 0.62})`
                      : 'rgba(152, 146, 132, 0.55)';
              }
              return (
                <button
                  key={`${r}-${c}`}
                  type="button"
                  onMouseEnter={() => setTarget([r, c])}
                  onClick={() => setTarget([r, c])}
                  aria-label={`Cell ${r}, ${c}`}
                  style={{
                    border: 'none',
                    padding: 0,
                    background: bg,
                    borderRadius: 2,
                    cursor: 'crosshair',
                  }}
                />
              );
            })}
          </div>
          <div style={{ marginTop: 8, fontSize: 11.5, color: 'var(--ink-muted)' }}>
            Target cell <code>({target[0]}, {target[1]})</code> integrates information from{' '}
            <strong>
              {cells.filter((c) => c.dist <= rfRadius).length}/{GRID_SIZE * GRID_SIZE}
            </strong>{' '}
            spatial locations after <code>T = {effectiveSteps}</code>.
          </div>
        </div>
      </div>
    </FigurePlate>
  );
};
