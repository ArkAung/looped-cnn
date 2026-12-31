import React, { useEffect, useMemo, useRef, useState } from 'react';
import { Pause, Play, Sparkles } from 'lucide-react';
import { Act1InternalsData } from '../types/data';

interface Props {
  data: Act1InternalsData | null;
}

type LensMode = 'spatial' | 'channels' | 'attention' | 'heads';

function sequentialPalette(v: number, tone: 'blue' | 'terracotta' | 'viridian' | 'ochre'): [number, number, number] {
  const x = Math.max(0, Math.min(1, v));
  if (tone === 'terracotta') {
    return [
      Math.round(250 + (200 - 250) * x),
      Math.round(244 + (75 - 244) * x),
      Math.round(234 + (49 - 234) * x),
    ];
  }
  if (tone === 'viridian') {
    return [
      Math.round(248 + (30 - 248) * x),
      Math.round(246 + (111 - 246) * x),
      Math.round(238 + (92 - 238) * x),
    ];
  }
  if (tone === 'ochre') {
    return [
      Math.round(250 + (179 - 250) * x),
      Math.round(246 + (116 - 246) * x),
      Math.round(234 + (22 - 234) * x),
    ];
  }
  return [
    Math.round(248 + (29 - 248) * x),
    Math.round(245 + (78 - 245) * x),
    Math.round(236 + (137 - 236) * x),
  ];
}

function nearestSnapshotKey(target: number, keys: number[]): number {
  let best = keys[0];
  let bestDist = Math.abs(target - best);
  for (const k of keys) {
    const d = Math.abs(target - k);
    if (d < bestDist) {
      best = k;
      bestDist = d;
    }
  }
  return best;
}

const HeatmapCanvas: React.FC<{
  map: number[][];
  tone: 'blue' | 'terracotta' | 'viridian' | 'ochre';
  size?: number;
  highlightCell?: [number, number] | null;
}> = ({ map, tone, size = 128, highlightCell }) => {
  const ref = useRef<HTMLCanvasElement | null>(null);
  useEffect(() => {
    const c = ref.current;
    if (!c) return;
    const ctx = c.getContext('2d');
    if (!ctx) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    c.width = size * dpr;
    c.height = size * dpr;
    c.style.width = '100%';
    c.style.height = 'auto';
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const h = map.length;
    const w = map[0].length;
    const cw = size / w;
    const ch = size / h;
    for (let r = 0; r < h; r++) {
      for (let col = 0; col < w; col++) {
        const [rr, gg, bb] = sequentialPalette(map[r][col], tone);
        ctx.fillStyle = `rgb(${rr},${gg},${bb})`;
        ctx.fillRect(col * cw, r * ch, cw + 0.35, ch + 0.35);
      }
    }
    if (highlightCell) {
      const [hr, hc] = highlightCell;
      ctx.strokeStyle = '#18181b';
      ctx.lineWidth = 2;
      ctx.strokeRect(hc * cw + 1, hr * ch + 1, cw - 2, ch - 2);
    }
  }, [map, tone, size, highlightCell]);
  return <canvas ref={ref} style={{ display: 'block', aspectRatio: '1 / 1' }} />;
};

const OverlayImage: React.FC<{
  imageUrl: string;
  map: number[][];
  tone: 'blue' | 'terracotta' | 'viridian' | 'ochre';
  opacity?: number;
  gridInteractive?: boolean;
  selectedPatch?: [number, number];
  onSelectPatch?: (pos: [number, number]) => void;
  gridSize?: number;
}> = ({
  imageUrl,
  map,
  tone,
  opacity = 0.56,
  gridInteractive = false,
  selectedPatch,
  onSelectPatch,
  gridSize = 8,
}) => {
  const ref = useRef<HTMLCanvasElement | null>(null);
  const [imgObj, setImgObj] = useState<HTMLImageElement | null>(null);

  useEffect(() => {
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.onload = () => setImgObj(img);
    img.src = `${import.meta.env.BASE_URL}${imageUrl}`;
  }, [imageUrl]);

  useEffect(() => {
    const c = ref.current;
    if (!c) return;
    const ctx = c.getContext('2d');
    if (!ctx) return;
    const S = 256;
    c.width = S;
    c.height = S;
    ctx.clearRect(0, 0, S, S);
    if (imgObj) {
      ctx.drawImage(imgObj, 0, 0, S, S);
    }
    const h = map.length;
    const w = map[0].length;
    const cw = S / w;
    const ch = S / h;
    for (let r = 0; r < h; r++) {
      for (let col = 0; col < w; col++) {
        const v = Math.max(0, Math.min(1, map[r][col]));
        const [rr, gg, bb] = sequentialPalette(v, tone);
        ctx.fillStyle = `rgba(${rr},${gg},${bb},${v * opacity})`;
        ctx.fillRect(col * cw, r * ch, cw + 0.4, ch + 0.4);
      }
    }
    if (gridInteractive) {
      ctx.strokeStyle = 'rgba(255,255,255,0.28)';
      ctx.lineWidth = 0.7;
      const cell = S / gridSize;
      for (let i = 1; i < gridSize; i++) {
        ctx.beginPath();
        ctx.moveTo(i * cell, 0);
        ctx.lineTo(i * cell, S);
        ctx.stroke();
        ctx.beginPath();
        ctx.moveTo(0, i * cell);
        ctx.lineTo(S, i * cell);
        ctx.stroke();
      }
      if (selectedPatch) {
        const [sr, sc] = selectedPatch;
        ctx.strokeStyle = '#ffffff';
        ctx.lineWidth = 3.2;
        ctx.strokeRect(sc * cell + 1.5, sr * cell + 1.5, cell - 3, cell - 3);
        ctx.strokeStyle = '#c84b31';
        ctx.lineWidth = 1.6;
        ctx.strokeRect(sc * cell + 1.5, sr * cell + 1.5, cell - 3, cell - 3);
      }
    }
  }, [imgObj, map, tone, opacity, gridInteractive, selectedPatch, gridSize]);

  const handleClick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (!gridInteractive || !onSelectPatch || !ref.current) return;
    const rect = ref.current.getBoundingClientRect();
    const x = Math.max(0, Math.min(rect.width - 1, e.clientX - rect.left));
    const y = Math.max(0, Math.min(rect.height - 1, e.clientY - rect.top));
    const col = Math.min(gridSize - 1, Math.floor((x / rect.width) * gridSize));
    const row = Math.min(gridSize - 1, Math.floor((y / rect.height) * gridSize));
    onSelectPatch([row, col]);
  };

  return (
    <canvas
      ref={ref}
      onClick={handleClick}
      style={{
        display: 'block',
        width: '100%',
        aspectRatio: '1 / 1',
        border: '1px solid var(--border-strong)',
        cursor: gridInteractive ? 'crosshair' : 'default',
      }}
    />
  );
};

export const InternalsMicroscope: React.FC<Props> = ({ data }) => {
  const [sampleIdx, setSampleIdx] = useState(0);
  const [modelId, setModelId] = useState<'iso_cnn_looped_1x8' | 'vit_looped'>('vit_looped');
  const [lens, setLens] = useState<LensMode>('attention');
  const [spatialKind, setSpatialKind] = useState<'energy' | 'delta'>('energy');
  const [step, setStep] = useState(8);
  const [playing, setPlaying] = useState(false);
  const [selectedPatch, setSelectedPatch] = useState<[number, number]>([3, 3]);

  useEffect(() => {
    if (!playing) return;
    const id = window.setInterval(() => {
      setStep((s) => (s >= 16 ? 1 : s + 1));
    }, 360);
    return () => window.clearInterval(id);
  }, [playing]);

  const sampleMeta = data?.microscopeMeta[sampleIdx];
  const entry = data?.models[modelId]?.samples[sampleIdx];
  const cnnEntry = data?.models['iso_cnn_looped_1x8']?.samples[sampleIdx];
  const vitEntry = data?.models['vit_looped']?.samples[sampleIdx];

  // Auto-select peak patch whenever image changes
  useEffect(() => {
    if (vitEntry?.peakPatch) {
      const [pr, pc] = vitEntry.peakPatch;
      setSelectedPatch([Math.min(7, Math.floor(pr / 2)), Math.min(7, Math.floor(pc / 2))]);
    }
  }, [sampleIdx, vitEntry?.peakPatch]);

  // Keep lens valid when switching CNN <-> ViT
  const effectiveLens: LensMode =
    modelId === 'iso_cnn_looped_1x8' && (lens === 'attention' || lens === 'heads') ? 'channels' : lens;

  const isVit = modelId === 'vit_looped';
  const tone = isVit ? 'terracotta' : 'blue';

  const chKey = useMemo(() => {
    if (!data) return '1';
    return String(nearestSnapshotKey(step, data.channelSteps));
  }, [data, step]);

  const attnKey = useMemo(() => {
    if (!data) return '1';
    return String(nearestSnapshotKey(step, data.attnSteps));
  }, [data, step]);

  const headKey = useMemo(() => {
    if (!data) return '1';
    return String(nearestSnapshotKey(step, data.headSteps));
  }, [data, step]);

  const clickedAttnMap = useMemo(() => {
    const mat = vitEntry?.attnGrid8x8?.[attnKey];
    if (!mat) return null;
    const qIdx = selectedPatch[0] * 8 + selectedPatch[1];
    const row = mat[qIdx] ?? mat[0];
    const grid: number[][] = [];
    for (let r = 0; r < 8; r++) {
      grid.push(row.slice(r * 8, r * 8 + 8).map((v) => v / 100));
    }
    return grid;
  }, [vitEntry, attnKey, selectedPatch]);

  if (!data || !sampleMeta || !entry) {
    return (
      <figure className="figure-plate">
        <div className="figure-body" style={{ color: 'var(--ink-muted)', fontSize: 13 }}>
          Loading deep internal activation microscope...
        </div>
      </figure>
    );
  }

  const sMeta = entry.stepsMeta[Math.min(step - 1, entry.stepsMeta.length - 1)];
  const cnnMeta = cnnEntry?.stepsMeta[Math.min(step - 1, (cnnEntry?.stepsMeta.length ?? 1) - 1)];
  const vitMeta = vitEntry?.stepsMeta[Math.min(step - 1, (vitEntry?.stepsMeta.length ?? 1) - 1)];

  const isFlip = (m: typeof cnnMeta, full: typeof cnnEntry) => {
    if (!m || !full) return false;
    return full.stepsMeta[0].predIdx !== sampleMeta.trueLabel && full.stepsMeta[7]?.predIdx === sampleMeta.trueLabel;
  };

  return (
    <figure className="figure-plate" id="fig-microscope">
      <div className="figure-header">
        <div>
          <span className="figure-label">Figure 3</span>
          <span className="figure-title">
            The Loop Microscope: Watching Activations, Channels, and Attention Evolve
          </span>
        </div>
        <div className="seg-group" role="tablist" aria-label="Looped model selector">
          <button
            type="button"
            className={`seg-btn ${isVit ? 'active' : ''}`}
            onClick={() => setModelId('vit_looped')}
          >
            Looped ViT
          </button>
          <button
            type="button"
            className={`seg-btn ${!isVit ? 'active' : ''}`}
            onClick={() => setModelId('iso_cnn_looped_1x8')}
          >
            Looped ConvNeXt CNN
          </button>
        </div>
      </div>

      <div className="figure-body">
        {/* Image thumbnail selector strip */}
        <div style={{ display: 'flex', gap: 8, overflowX: 'auto', paddingBottom: 10, marginBottom: 14, borderBottom: '1px solid var(--border)' }}>
          {data.microscopeMeta.map((m, i) => {
            const cFlip = isFlip(cnnEntry?.stepsMeta[0], data.models['iso_cnn_looped_1x8']?.samples[i]);
            const vFlip = isFlip(vitEntry?.stepsMeta[0], data.models['vit_looped']?.samples[i]);
            const flipped = m.isFlipCandidate || cFlip || vFlip;
            return (
              <button
                key={m.id}
                type="button"
                onClick={() => setSampleIdx(i)}
                style={{
                  position: 'relative',
                  flex: '0 0 auto',
                  padding: 3,
                  border: i === sampleIdx ? `2px solid ${isVit ? 'var(--c-vit-looped)' : 'var(--c-looped)'}` : '1px solid var(--border-strong)',
                  background: '#fff',
                  cursor: 'pointer',
                  textAlign: 'center',
                }}
              >
                <img
                  src={`${import.meta.env.BASE_URL}${m.imageUrl}`}
                  alt={m.trueClass}
                  style={{ width: 58, height: 58, objectFit: 'cover', display: 'block' }}
                />
                {flipped && (
                  <span
                    title="Model changed its mind between step 1 and step 8"
                    style={{
                      position: 'absolute',
                      top: 1,
                      right: 1,
                      background: 'var(--c-accent-gold)',
                      color: '#fff',
                      fontSize: 8.5,
                      padding: '1px 3px',
                      fontFamily: 'var(--font-mono)',
                      display: 'inline-flex',
                      alignItems: 'center',
                      gap: 2,
                    }}
                  >
                    <Sparkles size={8} /> flip
                  </span>
                )}
                <div style={{ fontSize: 9.2, fontFamily: 'var(--font-sans)', color: 'var(--ink-secondary)', maxWidth: 58, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap', marginTop: 2 }}>
                  {m.trueClass}
                </div>
              </button>
            );
          })}
        </div>

        {/* Play/Pause scrubber + Lens switcher */}
        <div className="ctrl-row" style={{ justifyContent: 'space-between', marginBottom: 16 }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 10, flex: '1 1 300px' }}>
            <button
              type="button"
              className="chip-btn primary"
              style={{
                background: isVit ? 'var(--c-vit-looped)' : 'var(--c-looped)',
                borderColor: isVit ? 'var(--c-vit-looped)' : 'var(--c-looped)',
              }}
              onClick={() => setPlaying((p) => !p)}
            >
              {playing ? <Pause size={12} /> : <Play size={12} />} {playing ? 'Pause' : 'Play'}
            </button>
            <input
              type="range"
              min={1}
              max={16}
              value={step}
              onChange={(e) => {
                setPlaying(false);
                setStep(Number(e.target.value));
              }}
              style={{ flex: 1, maxWidth: 260, accentColor: isVit ? '#c84b31' : '#1d4e89' }}
            />
            <span style={{ fontFamily: 'var(--font-mono)', fontSize: 12, whiteSpace: 'nowrap' }}>
              t = <strong>{step}</strong>/16
              {step > data.trainSteps && (
                <span style={{ color: 'var(--c-accent-gold)', marginLeft: 5, fontSize: 10.5 }}>
                  (extra)
                </span>
              )}
            </span>
          </div>

          <div className="seg-group" role="tablist" aria-label="Inspection lens">
            <button
              type="button"
              className={`seg-btn ${effectiveLens === 'spatial' ? 'active' : ''}`}
              onClick={() => setLens('spatial')}
            >
              Spatial Map
            </button>
            <button
              type="button"
              className={`seg-btn ${effectiveLens === 'channels' ? 'active' : ''}`}
              onClick={() => setLens('channels')}
            >
              Feature Channels
            </button>
            {isVit && (
              <>
                <button
                  type="button"
                  className={`seg-btn ${effectiveLens === 'attention' ? 'active' : ''}`}
                  onClick={() => setLens('attention')}
                >
                  Click-to-Attend
                </button>
                <button
                  type="button"
                  className={`seg-btn ${effectiveLens === 'heads' ? 'active' : ''}`}
                  onClick={() => setLens('heads')}
                >
                  Per-Head Maps
                </button>
              </>
            )}
          </div>
        </div>

        {/* Main Microscope Canvas Area */}
        <div className="grid-aside">
          <div>
            {effectiveLens === 'spatial' && (
              <div>
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 8 }}>
                  <span style={{ fontSize: 11.8, fontWeight: 600 }}>
                    {spatialKind === 'energy'
                      ? 'Activation energy ‖hₜ‖₂ overlaid on photograph'
                      : 'Edit magnitude ‖hₜ − hₜ₋₁‖₂ (where the loop is rewriting features)'}
                  </span>
                  <div className="seg-group">
                    <button
                      type="button"
                      className={`seg-btn ${spatialKind === 'energy' ? 'active' : ''}`}
                      onClick={() => setSpatialKind('energy')}
                    >
                      Energy
                    </button>
                    <button
                      type="button"
                      className={`seg-btn ${spatialKind === 'delta' ? 'active' : ''}`}
                      onClick={() => setSpatialKind('delta')}
                    >
                      Edit Delta
                    </button>
                  </div>
                </div>
                <div className="grid-2" style={{ gap: 14 }}>
                  <div>
                    <OverlayImage
                      imageUrl={sampleMeta.imageUrl}
                      map={(spatialKind === 'energy' ? entry.energyMaps : entry.deltaMaps)[Math.min(step - 1, 15)]}
                      tone={spatialKind === 'energy' ? tone : 'ochre'}
                      opacity={0.62}
                    />
                    <div style={{ fontSize: 10.5, fontFamily: 'var(--font-mono)', color: 'var(--ink-muted)', marginTop: 5 }}>
                      Overlay on {sampleMeta.trueClass}
                    </div>
                  </div>
                  <div>
                    <div style={{ border: '1px solid var(--border-strong)', background: 'var(--surface-subtle)' }}>
                      <HeatmapCanvas
                        map={(spatialKind === 'energy' ? entry.energyMaps : entry.deltaMaps)[Math.min(step - 1, 15)]}
                        tone={spatialKind === 'energy' ? tone : 'ochre'}
                        size={256}
                      />
                    </div>
                    <div style={{ fontSize: 10.5, fontFamily: 'var(--font-mono)', color: 'var(--ink-muted)', marginTop: 5 }}>
                      Raw 16×16 {spatialKind === 'energy' ? 'norm field' : 'change field'} at t = {step}
                    </div>
                  </div>
                </div>
              </div>
            )}

            {effectiveLens === 'channels' && (
              <div>
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 8 }}>
                  <span style={{ fontSize: 11.8, fontWeight: 600 }}>
                    Top 8 evolving internal feature channels (snapshot t = {chKey})
                  </span>
                  <span style={{ fontSize: 10.5, fontFamily: 'var(--font-mono)', color: 'var(--ink-muted)' }}>
                    selected by temporal + spatial variance
                  </span>
                </div>
                <div className="channel-grid">
                  {(entry.channelsByStep[chKey] ?? []).map((chMap, idx) => (
                    <div key={idx} className="channel-cell">
                      <HeatmapCanvas map={chMap} tone={tone} size={120} />
                      <div className="channel-cell-label">ch {entry.channelIds[idx]}</div>
                    </div>
                  ))}
                </div>
              </div>
            )}

            {effectiveLens === 'attention' && isVit && clickedAttnMap && (
              <div>
                <div style={{ fontSize: 11.8, fontWeight: 600, marginBottom: 8 }}>
                  Click any 8×8 patch on the photograph to see where it attends at snapshot t = {attnKey}
                </div>
                <div className="grid-2" style={{ gap: 14 }}>
                  <div>
                    <OverlayImage
                      imageUrl={sampleMeta.imageUrl}
                      map={clickedAttnMap}
                      tone="terracotta"
                      opacity={0.62}
                      gridInteractive
                      gridSize={8}
                      selectedPatch={selectedPatch}
                      onSelectPatch={setSelectedPatch}
                    />
                    <div style={{ fontSize: 10.5, fontFamily: 'var(--font-mono)', color: 'var(--ink-muted)', marginTop: 5 }}>
                      Query patch ({selectedPatch[0] + 1}, {selectedPatch[1] + 1}) · mean over all heads
                    </div>
                  </div>
                  <div>
                    <div style={{ border: '1px solid var(--border-strong)', background: 'var(--surface-subtle)' }}>
                      <HeatmapCanvas
                        map={clickedAttnMap}
                        tone="terracotta"
                        size={256}
                        highlightCell={selectedPatch}
                      />
                    </div>
                    <div style={{ fontSize: 10.5, fontFamily: 'var(--font-mono)', color: 'var(--ink-muted)', marginTop: 5 }}>
                      8×8 attention weights (darker terracotta = stronger link)
                    </div>
                  </div>
                </div>
              </div>
            )}

            {effectiveLens === 'heads' && isVit && (
              <div>
                <div style={{ fontSize: 11.8, fontWeight: 600, marginBottom: 8 }}>
                  Individual attention heads from peak object patch at snapshot t = {headKey}
                </div>
                <div className="heads-grid">
                  {(vitEntry?.headMapsByStep?.[headKey] ?? []).map((hMap, hIdx) => (
                    <div key={hIdx} className="channel-cell">
                      <HeatmapCanvas
                        map={hMap}
                        tone={hIdx % 2 === 0 ? 'terracotta' : 'blue'}
                        size={128}
                        highlightCell={vitEntry?.peakPatch ?? null}
                      />
                      <div className="channel-cell-label">Head {hIdx + 1}</div>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>

          {/* Side Readout Panel */}
          <div style={{ background: 'var(--surface-subtle)', border: '1px solid var(--border)', padding: 14 }}>
            <div style={{ fontFamily: 'var(--font-mono)', fontSize: 10, textTransform: 'uppercase', letterSpacing: '0.09em', color: 'var(--ink-muted)', marginBottom: 6 }}>
              Ground Truth · {sampleMeta.trueClass}
            </div>
            <div style={{ fontSize: 13.5, fontWeight: 650, marginBottom: 2, color: sMeta.predIdx === sampleMeta.trueLabel ? 'var(--c-pyr-looped)' : 'var(--c-danger)' }}>
              {isVit ? 'ViT' : 'CNN'} predicts: {sMeta.predClass}{' '}
              {sMeta.predIdx === sampleMeta.trueLabel ? '✓' : '✗'}
            </div>
            <div style={{ fontFamily: 'var(--font-mono)', fontSize: 10.8, color: 'var(--ink-muted)', marginBottom: 12 }}>
              entropy H = {sMeta.entropy.toFixed(2)} nats · max ln(10) = 2.30
            </div>

            {/* Top-3 probability bars */}
            <div style={{ display: 'flex', flexDirection: 'column', gap: 7, marginBottom: 16 }}>
              {sMeta.top3.map((item) => {
                const isCorrect = item.classIdx === sampleMeta.trueLabel;
                return (
                  <div key={item.classIdx}>
                    <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 11.4, marginBottom: 2 }}>
                      <span style={{ fontWeight: isCorrect ? 650 : 400 }}>{item.className}</span>
                      <span style={{ fontFamily: 'var(--font-mono)' }}>{(item.prob * 100).toFixed(1)}%</span>
                    </div>
                    <div style={{ height: 6, background: '#e3ddd0', overflow: 'hidden' }}>
                      <div
                        style={{
                          width: `${Math.max(1, item.prob * 100)}%`,
                          height: '100%',
                          background: isCorrect ? 'var(--c-pyr-looped)' : isVit ? 'var(--c-vit-looped)' : 'var(--c-looped)',
                        }}
                      />
                    </div>
                  </div>
                );
              })}
            </div>

            {/* Side-by-side prediction comparison strip across both models */}
            {cnnMeta && vitMeta && (
              <div style={{ borderTop: '1px solid var(--border-strong)', paddingTop: 10, fontSize: 11.2, lineHeight: 1.5 }}>
                <div style={{ fontFamily: 'var(--font-mono)', fontSize: 9.6, textTransform: 'uppercase', letterSpacing: '0.08em', color: 'var(--ink-muted)', marginBottom: 4 }}>
                  At step t = {step} (Both Models)
                </div>
                <div>
                  <span className="legend-dot" style={{ background: 'var(--c-looped)' }} />
                  CNN: <strong>{cnnMeta.predClass}</strong>{' '}
                  ({(cnnMeta.top3[0].prob * 100).toFixed(0)}%)
                </div>
                <div>
                  <span className="legend-dot" style={{ background: 'var(--c-vit-looped)' }} />
                  ViT: <strong>{vitMeta.predClass}</strong>{' '}
                  ({(vitMeta.top3[0].prob * 100).toFixed(0)}%)
                </div>
              </div>
            )}

            {/* Quick step history dots */}
            <div style={{ borderTop: '1px solid var(--border-strong)', paddingTop: 10, marginTop: 10 }}>
              <div style={{ fontFamily: 'var(--font-mono)', fontSize: 9.6, textTransform: 'uppercase', letterSpacing: '0.08em', color: 'var(--ink-muted)', marginBottom: 6 }}>
                Correctness Across Steps t = 1..16
              </div>
              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(16, 1fr)', gap: 2 }}>
                {entry.stepsMeta.map((sm) => {
                  const ok = sm.predIdx === sampleMeta.trueLabel;
                  return (
                    <button
                      key={sm.step}
                      type="button"
                      title={`t=${sm.step}: ${sm.predClass} (${(sm.top3[0].prob * 100).toFixed(0)}%)`}
                      onClick={() => {
                        setPlaying(false);
                        setStep(sm.step);
                      }}
                      style={{
                        height: 16,
                        padding: 0,
                        border: sm.step === step ? '1.5px solid #18181b' : '1px solid rgba(24,24,27,0.1)',
                        background: ok ? 'var(--c-pyr-looped)' : 'var(--c-danger)',
                        opacity: sm.step > data.trainSteps ? 0.72 : 1,
                        cursor: 'pointer',
                      }}
                    />
                  );
                })}
              </div>
              <div style={{ display: 'flex', justifyContent: 'space-between', fontFamily: 'var(--font-mono)', fontSize: 9.2, color: 'var(--ink-muted)', marginTop: 3 }}>
                <span>t=1</span>
                <span>train T=8</span>
                <span>t=16</span>
              </div>
            </div>
          </div>
        </div>
      </div>

      <figcaption className="figure-caption">
        <strong>Inside a single forward pass:</strong> Every visualization above is extracted directly
        from real hidden tensors of the trained looped models on unseen Imagenette photographs.
        Tiles marked <code>flip</code> are real cases where a prediction started wrong at{' '}
        <code>t = 1</code> and corrected itself by <code>t = 8</code>. Notice how the{' '}
        <strong>Edit Delta</strong> shrinks near the background while object patches keep refining.
      </figcaption>
    </figure>
  );
};
