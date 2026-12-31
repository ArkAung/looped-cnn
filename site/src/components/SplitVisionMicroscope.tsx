import React, { useEffect, useMemo, useRef, useState } from 'react';
import { Pause, Play, Sparkles } from 'lucide-react';
import { Act1InternalsData } from '../types/data';
import { useExplainer } from '../context/ExplainerContext';
import { EditorialStage, MathDrawerTrigger } from './EditorialChrome';
import { PALETTE, RampTone, seqRgb } from '../styles/palette';
import { Tex } from './Math';

interface Props {
  data: Act1InternalsData | null;
}

type Lens = 'logit' | 'rays' | 'channels' | 'heads';

function nearestKey(target: number, keys: number[]): number {
  let best = keys[0];
  let d = Math.abs(target - best);
  for (const k of keys) {
    const nd = Math.abs(target - k);
    if (nd < d) {
      best = k;
      d = nd;
    }
  }
  return best;
}

const RegisteredOverlay: React.FC<{
  imgObj: HTMLImageElement | null;
  map: number[][];
  tone: RampTone;
  opacity?: number;
  ghostBg?: boolean;
  size?: number;
}> = ({ imgObj, map, tone, opacity = 0.62, ghostBg = false, size = 128 }) => {
  const ref = useRef<HTMLCanvasElement | null>(null);
  useEffect(() => {
    const c = ref.current;
    if (!c) return;
    const ctx = c.getContext('2d');
    if (!ctx) return;
    c.width = size;
    c.height = size;
    ctx.clearRect(0, 0, size, size);
    if (imgObj) {
      if (ghostBg) ctx.filter = 'grayscale(100%) opacity(0.32)';
      ctx.drawImage(imgObj, 0, 0, size, size);
      ctx.filter = 'none';
    }
    const h = map.length;
    const w = map[0].length;
    const cw = size / w;
    const ch = size / h;
    for (let r = 0; r < h; r++) {
      for (let col = 0; col < w; col++) {
        const v = Math.max(0, Math.min(1, map[r][col]));
        const [rr, gg, bb] = seqRgb(v, tone);
        ctx.fillStyle = `rgba(${rr},${gg},${bb},${v * opacity})`;
        ctx.fillRect(col * cw, r * ch, cw + 0.4, ch + 0.4);
      }
    }
  }, [imgObj, map, tone, opacity, ghostBg, size]);
  return <canvas ref={ref} style={{ display: 'block', width: '100%', aspectRatio: '1/1', border: `1px solid ${PALETTE.borderStrong}` }} />;
};

export const SplitVisionMicroscope: React.FC<Props> = ({ data }) => {
  const { selectedSampleIdx, setSelectedSampleIdx } = useExplainer();
  const [lens, setLens] = useState<Lens>('rays');
  const [step, setStep] = useState(8);
  const [playing, setPlaying] = useState(false);
  const [attnMode, setAttnMode] = useState<'single' | 'rollout' | 'diff'>('single');
  const [probe, setProbe] = useState<[number, number]>([3, 3]);
  const [imgObj, setImgObj] = useState<HTMLImageElement | null>(null);

  useEffect(() => {
    if (!playing) return;
    const id = window.setInterval(() => setStep((s) => (s >= 16 ? 1 : s + 1)), 420);
    return () => window.clearInterval(id);
  }, [playing]);

  const meta = data?.microscopeMeta[selectedSampleIdx];
  const cnnEntry = data?.models['iso_cnn_looped_1x8']?.samples[selectedSampleIdx];
  const vitEntry = data?.models['vit_looped']?.samples[selectedSampleIdx];
  const headStats = data?.models['vit_looped']?.headStats;

  useEffect(() => {
    if (!meta) return;
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.onload = () => setImgObj(img);
    img.src = `${import.meta.env.BASE_URL}${meta.imageUrl}`;
  }, [meta?.imageUrl]);

  useEffect(() => {
    if (vitEntry?.peakPatch) {
      setProbe([Math.min(7, Math.floor(vitEntry.peakPatch[0] / 2)), Math.min(7, Math.floor(vitEntry.peakPatch[1] / 2))]);
    }
  }, [selectedSampleIdx, vitEntry?.peakPatch]);

  const chKey = String(data ? nearestKey(step, data.channelSteps) : 1);
  const attnKey = String(data ? nearestKey(step, data.attnSteps) : 1);
  const headKey = String(data ? nearestKey(step, data.headSteps) : 1);

  const cnnCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const vitCanvasRef = useRef<HTMLCanvasElement | null>(null);

  // Extract 8x8 attention distribution for the hovered/clicked patch
  const vitAttnVec = useMemo(() => {
    const q = probe[0] * 8 + probe[1];
    const baseMat = vitEntry?.attnGrid8x8?.[attnKey];
    const rollMat = vitEntry?.rolloutGrid8x8?.[attnKey];
    const mat1 = vitEntry?.attnGrid8x8?.['1'];
    const mat8 = vitEntry?.attnGrid8x8?.['8'];
    if (attnMode === 'rollout' && rollMat) {
      const row = rollMat[q] ?? rollMat[0];
      const maxv = Math.max(...row, 1);
      return row.map((v) => v / maxv);
    }
    if (attnMode === 'diff' && mat1 && mat8) {
      const d = mat8[q].map((v, i) => v - mat1[q][i]);
      const maxAbs = Math.max(...d.map((x) => Math.abs(x)), 1);
      return d.map((v) => v / maxAbs);
    }
    if (!baseMat) return Array(64).fill(0);
    const row = baseMat[q] ?? baseMat[0];
    const maxv = Math.max(...row, 1);
    return row.map((v) => v / maxv);
  }, [vitEntry, attnKey, attnMode, probe]);

  // Draw synchronized CNN photo (Edit Delta / Spatial Logit Lens + receptive box around probe)
  useEffect(() => {
    const c = cnnCanvasRef.current;
    if (!c || !cnnEntry) return;
    const ctx = c.getContext('2d');
    if (!ctx) return;
    const S = 280;
    c.width = S;
    c.height = S;
    ctx.clearRect(0, 0, S, S);
    if (imgObj) ctx.drawImage(imgObj, 0, 0, S, S);

    const sIdx = Math.min(step - 1, cnnEntry.deltaMaps.length - 1);
    const map =
      lens === 'logit'
        ? cnnEntry.spatialLogitTrue?.[sIdx] ?? cnnEntry.energyMaps[sIdx]
        : cnnEntry.deltaMaps[sIdx];
    const tone: RampTone = lens === 'logit' ? 'viridian' : 'ochre';
    const h = map.length;
    const w = map[0].length;
    const cw = S / w;
    const ch = S / h;
    for (let r = 0; r < h; r++) {
      for (let col = 0; col < w; col++) {
        const v = Math.max(0, Math.min(1, map[r][col]));
        const [rr, gg, bb] = seqRgb(v, tone);
        ctx.fillStyle = `rgba(${rr},${gg},${bb},${v * 0.58})`;
        ctx.fillRect(col * cw, r * ch, cw + 0.5, ch + 0.5);
      }
    }
    // Synchronized probe reticle + 5x5 neighborhood box
    const cell8 = S / 8;
    const px = (probe[1] + 0.5) * cell8;
    const py = (probe[0] + 0.5) * cell8;
    if (lens === 'rays') {
      const boxRad = Math.min(4, 1 + Math.floor(step / 3));
      const x0 = Math.max(0, (probe[1] - boxRad) * cell8);
      const y0 = Math.max(0, (probe[0] - boxRad) * cell8);
      const bw = Math.min(S - x0, (boxRad * 2 + 1) * cell8);
      const bh = Math.min(S - y0, (boxRad * 2 + 1) * cell8);
      ctx.strokeStyle = PALETTE.cnn;
      ctx.lineWidth = 2;
      ctx.strokeRect(x0, y0, bw, bh);
    }
    ctx.beginPath(); ctx.arc(px, py, 5, 0, Math.PI * 2);
    ctx.fillStyle = PALETTE.cnn; ctx.fill();
    ctx.strokeStyle = '#fff'; ctx.lineWidth = 1.8; ctx.stroke();
  }, [imgObj, cnnEntry, step, lens, probe]);

  // Draw synchronized ViT photo (Curved Attention Beam Arcs OR Spatial Logit Lens)
  useEffect(() => {
    const c = vitCanvasRef.current;
    if (!c || !vitEntry) return;
    const ctx = c.getContext('2d');
    if (!ctx) return;
    const S = 280;
    c.width = S;
    c.height = S;
    ctx.clearRect(0, 0, S, S);
    if (imgObj) ctx.drawImage(imgObj, 0, 0, S, S);

    const sIdx = Math.min(step - 1, vitEntry.energyMaps.length - 1);
    const cell8 = S / 8;

    if (lens === 'logit') {
      const map = vitEntry.spatialLogitTrue?.[sIdx] ?? vitEntry.energyMaps[sIdx];
      const cw = S / map[0].length;
      const ch = S / map.length;
      for (let r = 0; r < map.length; r++) {
        for (let col = 0; col < map[0].length; col++) {
          const v = Math.max(0, Math.min(1, map[r][col]));
          const [rr, gg, bb] = seqRgb(v, 'viridian');
          ctx.fillStyle = `rgba(${rr},${gg},${bb},${v * 0.58})`;
          ctx.fillRect(col * cw, r * ch, cw + 0.5, ch + 0.5);
        }
      }
    } else {
      // Heatmap wash
      for (let r = 0; r < 8; r++) {
        for (let col = 0; col < 8; col++) {
          const raw = vitAttnVec[r * 8 + col];
          if (attnMode === 'diff') {
            ctx.fillStyle = raw >= 0 ? `rgba(200,75,49,${raw * 0.6})` : `rgba(29,78,137,${-raw * 0.55})`;
          } else {
            const [rr, gg, bb] = seqRgb(Math.max(0, raw), 'terracotta');
            ctx.fillStyle = `rgba(${rr},${gg},${bb},${Math.max(0, raw) * 0.52})`;
          }
          ctx.fillRect(col * cell8, r * cell8, cell8 + 0.4, cell8 + 0.4);
        }
      }

      // Draw curved top-8 attention rays from probe patch!
      const sx = (probe[1] + 0.5) * cell8;
      const sy = (probe[0] + 0.5) * cell8;
      const ranked = vitAttnVec
        .map((v, i) => ({ v, i, score: attnMode === 'diff' ? Math.abs(v) : v }))
        .filter((o) => o.i !== probe[0] * 8 + probe[1])
        .sort((a, b) => b.score - a.score)
        .slice(0, 8);

      for (const item of ranked) {
        if (item.score < 0.22) continue;
        const tr = Math.floor(item.i / 8);
        const tc = item.i % 8;
        const tx = (tc + 0.5) * cell8;
        const ty = (tr + 0.5) * cell8;
        const mx = (sx + tx) / 2;
        const my = (sy + ty) / 2 - Math.min(34, Math.hypot(tx - sx, ty - sy) * 0.22);
        ctx.beginPath();
        ctx.moveTo(sx, sy);
        ctx.quadraticCurveTo(mx, my, tx, ty);
        ctx.strokeStyle =
          attnMode === 'diff' && item.v < 0
            ? `rgba(29,78,137,${0.3 + item.score * 0.65})`
            : `rgba(255,255,255,${0.35 + item.score * 0.6})`;
        ctx.lineWidth = 1 + item.score * 2.4;
        ctx.stroke();

        ctx.beginPath();
        ctx.arc(tx, ty, 2 + item.score * 2.5, 0, Math.PI * 2);
        ctx.fillStyle = attnMode === 'diff' && item.v < 0 ? PALETTE.cnn : PALETTE.vit;
        ctx.fill();
      }
    }

    const px = (probe[1] + 0.5) * cell8;
    const py = (probe[0] + 0.5) * cell8;
    ctx.strokeStyle = '#fff';
    ctx.lineWidth = 2.6;
    ctx.strokeRect(probe[1] * cell8 + 1, probe[0] * cell8 + 1, cell8 - 2, cell8 - 2);
    ctx.strokeStyle = PALETTE.vit;
    ctx.lineWidth = 1.4;
    ctx.strokeRect(probe[1] * cell8 + 1, probe[0] * cell8 + 1, cell8 - 2, cell8 - 2);
    ctx.beginPath(); ctx.arc(px, py, 3.2, 0, Math.PI * 2);
    ctx.fillStyle = '#fff'; ctx.fill();
  }, [imgObj, vitEntry, step, lens, probe, vitAttnVec, attnMode]);

  const handleProbe = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const col = Math.min(7, Math.max(0, Math.floor(((e.clientX - rect.left) / rect.width) * 8)));
    const row = Math.min(7, Math.max(0, Math.floor(((e.clientY - rect.top) / rect.height) * 8)));
    setProbe([row, col]);
  };

  if (!data || !meta || !cnnEntry || !vitEntry) {
    return (
      <EditorialStage label="Lab 3" title="Split-Curtain Microscope: CNN vs. ViT">
        <div style={{ color: PALETTE.inkMuted, fontSize: 13 }}>Loading activation microscope...</div>
      </EditorialStage>
    );
  }

  const cMeta = cnnEntry.stepsMeta[Math.min(step - 1, cnnEntry.stepsMeta.length - 1)];
  const vMeta = vitEntry.stepsMeta[Math.min(step - 1, vitEntry.stepsMeta.length - 1)];
  const cDeltaSeries = cnnEntry.deltaMaps.map((m) => m[probe[0] * 2]?.[probe[1] * 2] ?? 0);
  const cFlip = cnnEntry.stepsMeta[0].predIdx !== meta.trueLabel && cnnEntry.stepsMeta[7]?.predIdx === meta.trueLabel;
  const vFlip = vitEntry.stepsMeta[0].predIdx !== meta.trueLabel && vitEntry.stepsMeta[7]?.predIdx === meta.trueLabel;

  return (
    <EditorialStage
      id="fig-microscope"
      label="Lab 3"
      title="CNN vs. ViT Side-by-Side Microscope: Attention Rays, Logit Lens & Head Roles"
      controls={
        <div className="seg-group" role="tablist">
          <button type="button" className={`seg-btn ${lens === 'rays' ? 'active' : ''}`} onClick={() => setLens('rays')}>
            Attention Rays &amp; Delta
          </button>
          <button type="button" className={`seg-btn ${lens === 'logit' ? 'active' : ''}`} onClick={() => setLens('logit')}>
            Spatial Logit Lens
          </button>
          <button type="button" className={`seg-btn ${lens === 'channels' ? 'active' : ''}`} onClick={() => setLens('channels')}>
            Channels on Photo
          </button>
          <button type="button" className={`seg-btn vit ${lens === 'heads' ? 'active' : ''}`} onClick={() => setLens('heads')}>
            Head Role Switching
          </button>
        </div>
      }
      caption={
        <>
          <strong>Try this:</strong> Move your mouse smoothly across either photograph to cast live
          curved attention rays on the Looped ViT while inspecting the CNN&apos;s local receptive
          box and edit-delta trace at that exact pixel. Switch to{' '}
          <strong>Head Role Switching</strong> to see how one shared Q/K/V matrix lets different
          heads swap between tight local focus and broad global routing across iterations.
          <br />
          <MathDrawerTrigger label="Read Spatial Logit Lens & Rollout formulas" title="Mechanistic Lenses">
            <p>Because both heads apply LayerNorm and a linear map after global average pooling, applying that head at every spatial location yields exact per-patch class votes.</p>
            <p>Multi-hop Attention Rollout tracks cumulative token mixing across loops:</p>
            <Tex display tex="\tilde{A}_t = \prod_{k=1}^{t} \big(0.5\, A_k + 0.5\, I\big)" />
          </MathDrawerTrigger>
        </>
      }
    >
      {/* Photo selector + jump to flip */}
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 10, marginBottom: 12 }}>
        <div className="thumb-strip" style={{ paddingBottom: 2 }}>
          {data.microscopeMeta.map((m, i) => (
            <button
              key={m.id}
              type="button"
              className={`thumb-btn ${i === selectedSampleIdx ? 'active' : ''}`}
              onClick={() => setSelectedSampleIdx(i)}
              title={m.trueClass}
            >
              <img src={`${import.meta.env.BASE_URL}${m.imageUrl}`} alt={m.trueClass} style={{ width: 42, height: 42 }} />
              {m.isFlipCandidate && <span className="flip-pip">flip</span>}
            </button>
          ))}
        </div>
        {(cFlip || vFlip) && (
          <button
            type="button"
            className="chip-btn recall-active"
            onClick={() => {
              setPlaying(false);
              setStep(step === 1 ? 8 : 1);
            }}
          >
            <Sparkles size={11} /> Jump to {step === 1 ? 'Corrected (t=8)' : 'Wrong Start (t=1)'}
          </button>
        )}
      </div>

      {/* Synchronized Timeline Scrubber with honest keyframe markers */}
      <div className="ctrl-row" style={{ justifyContent: 'space-between', marginBottom: 14, paddingBottom: 10, borderBottom: `1px solid ${PALETTE.border}` }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: 10, flex: '1 1 320px' }}>
          <button type="button" className="chip-btn primary" onClick={() => setPlaying((p) => !p)}>
            {playing ? <Pause size={11} /> : <Play size={11} />} {playing ? 'Pause' : 'Play'}
          </button>
          <div style={{ flex: 1, maxWidth: 320 }}>
            <input
              type="range"
              min={1}
              max={16}
              value={step}
              onChange={(e) => {
                setPlaying(false);
                setStep(Number(e.target.value));
              }}
              style={{ width: '100%', accentColor: PALETTE.cnn }}
            />
            <div style={{ display: 'flex', justifyContent: 'space-between', fontFamily: 'var(--font-mono)', fontSize: 9, color: PALETTE.inkMuted }}>
              <span>1</span><span>4</span><span style={{ color: PALETTE.ochre, fontWeight: 600 }}>T=8</span><span>12</span><span>16</span>
            </div>
          </div>
          <span style={{ fontFamily: 'var(--font-mono)', fontSize: 12, fontVariantNumeric: 'tabular-nums' }}>
            t = <strong>{step}</strong>/16
          </span>
        </div>

        {lens === 'rays' && (
          <div className="seg-group">
            <button type="button" className={`seg-btn vit ${attnMode === 'single' ? 'active' : ''}`} onClick={() => setAttnMode('single')}>
              Single-Step Aₜ
            </button>
            <button type="button" className={`seg-btn vit ${attnMode === 'rollout' ? 'active' : ''}`} onClick={() => setAttnMode('rollout')}>
              Rollout Ãₜ
            </button>
            <button type="button" className={`seg-btn vit ${attnMode === 'diff' ? 'active' : ''}`} onClick={() => setAttnMode('diff')}>
              Shift A₈ − A₁
            </button>
          </div>
        )}
      </div>

      {(lens === 'rays' || lens === 'logit') && (
        <div className="grid-2" style={{ alignItems: 'start' }}>
          {/* CNN Side */}
          <div>
            <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 6, fontSize: 12 }}>
              <strong style={{ color: PALETTE.cnn }}>Looped ConvNeXt CNN</strong>
              <span style={{ fontFamily: 'var(--font-mono)', fontSize: 11, color: cMeta.predIdx === meta.trueLabel ? PALETTE.recall : PALETTE.danger, fontVariantNumeric: 'tabular-nums' }}>
                {cMeta.predClass} ({(cMeta.top3[0].prob * 100).toFixed(0)}%) {cMeta.predIdx === meta.trueLabel ? '✓' : '✗'}
              </span>
            </div>
            <canvas
              ref={cnnCanvasRef}
              onMouseMove={handleProbe}
              onClick={handleProbe}
              style={{ width: '100%', maxWidth: 340, aspectRatio: '1/1', display: 'block', border: `1px solid ${PALETTE.borderStrong}`, cursor: 'crosshair' }}
            />
            <div style={{ display: 'flex', alignItems: 'center', gap: 10, marginTop: 8, maxWidth: 340 }}>
              <span style={{ fontFamily: 'var(--font-mono)', fontSize: 9.8, color: PALETTE.inkMuted, whiteSpace: 'nowrap' }}>
                Edit Δ at probe:
              </span>
              <svg viewBox="0 0 160 28" style={{ width: '100%', height: 28, background: PALETTE.surfaceSubtle }}>
                <path
                  d={cDeltaSeries
                    .map((v, i) => `${i === 0 ? 'M' : 'L'} ${((i / 15) * 156 + 2).toFixed(1)} ${(25 - v * 21).toFixed(1)}`)
                    .join(' ')}
                  fill="none"
                  stroke={PALETTE.ochre}
                  strokeWidth={1.7}
                />
                <circle
                  cx={((step - 1) / 15) * 156 + 2}
                  cy={25 - (cDeltaSeries[step - 1] ?? 0) * 21}
                  r={3}
                  fill={PALETTE.cnn}
                />
              </svg>
            </div>
          </div>

          {/* ViT Side */}
          <div>
            <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 6, fontSize: 12 }}>
              <strong style={{ color: PALETTE.vit }}>Looped Vision Transformer</strong>
              <span style={{ fontFamily: 'var(--font-mono)', fontSize: 11, color: vMeta.predIdx === meta.trueLabel ? PALETTE.recall : PALETTE.danger, fontVariantNumeric: 'tabular-nums' }}>
                {vMeta.predClass} ({(vMeta.top3[0].prob * 100).toFixed(0)}%) {vMeta.predIdx === meta.trueLabel ? '✓' : '✗'}
              </span>
            </div>
            <canvas
              ref={vitCanvasRef}
              onMouseMove={handleProbe}
              onClick={handleProbe}
              style={{ width: '100%', maxWidth: 340, aspectRatio: '1/1', display: 'block', border: `1px solid ${PALETTE.borderStrong}`, cursor: 'crosshair' }}
            />
            <div style={{ fontFamily: 'var(--font-mono)', fontSize: 10.2, color: PALETTE.inkMuted, marginTop: 8 }}>
              {lens === 'logit'
                ? `Green = per-patch vote for "${meta.trueClass}" before global pooling`
                : `Probe patch (${probe[0] + 1}, ${probe[1] + 1}) · ${attnMode === 'diff' ? 'red = gained by t=8, blue = lost' : `snapshot t = ${attnKey}`}`}
            </div>
          </div>
        </div>
      )}

      {lens === 'channels' && (
        <div className="grid-2">
          <div>
            <div style={{ fontSize: 11.8, fontWeight: 600, color: PALETTE.cnn, marginBottom: 8 }}>
              Looped CNN Top 8 Channels (registered on photo · snapshot t = {chKey})
            </div>
            <div className="channel-grid">
              {(cnnEntry.channelsByStep[chKey] ?? []).map((m, i) => (
                <div key={i}>
                  <RegisteredOverlay imgObj={imgObj} map={m} tone="blue" ghostBg opacity={0.72} size={112} />
                  <div style={{ fontFamily: 'var(--font-mono)', fontSize: 9.5, color: PALETTE.inkMuted, textAlign: 'center', marginTop: 2 }}>
                    ch {cnnEntry.channelIds[i]}
                  </div>
                </div>
              ))}
            </div>
          </div>
          <div className="panel-rule-left">
            <div style={{ fontSize: 11.8, fontWeight: 600, color: PALETTE.vit, marginBottom: 8 }}>
              Looped ViT Top 8 Channels (registered on photo · snapshot t = {chKey})
            </div>
            <div className="channel-grid">
              {(vitEntry.channelsByStep[chKey] ?? []).map((m, i) => (
                <div key={i}>
                  <RegisteredOverlay imgObj={imgObj} map={m} tone="terracotta" ghostBg opacity={0.72} size={112} />
                  <div style={{ fontFamily: 'var(--font-mono)', fontSize: 9.5, color: PALETTE.inkMuted, textAlign: 'center', marginTop: 2 }}>
                    ch {vitEntry.channelIds[i]}
                  </div>
                </div>
              ))}
            </div>
          </div>
        </div>
      )}

      {lens === 'heads' && (
        <div className="grid-aside" style={{ alignItems: 'start' }}>
          <div>
            <div style={{ fontSize: 11.8, fontWeight: 600, color: PALETTE.vit, marginBottom: 8 }}>
              6 Shared Attention Heads from Peak Object Patch (snapshot t = {headKey})
            </div>
            <div className="heads-grid">
              {(vitEntry.headMapsByStep?.[headKey] ?? []).map((hm, hi) => (
                <div key={hi}>
                  <RegisteredOverlay imgObj={imgObj} map={hm} tone={hi % 2 === 0 ? 'terracotta' : 'blue'} ghostBg opacity={0.76} size={120} />
                  <div style={{ fontFamily: 'var(--font-mono)', fontSize: 9.8, color: PALETTE.inkSecondary, textAlign: 'center', marginTop: 3 }}>
                    Head {hi + 1}
                  </div>
                </div>
              ))}
            </div>
          </div>
          <div className="panel-rule-left">
            <div style={{ fontSize: 11.8, fontWeight: 600, marginBottom: 6 }}>
              Mean Attention Distance Across Loops (t = 1..16)
            </div>
            {headStats && headStats.length > 0 ? (() => {
              const allD = headStats.flatMap((hs) => hs.meanDist);
              const dMin = Math.floor((Math.min(...allD) - 0.25) * 2) / 2;
              const dMax = Math.ceil((Math.max(...allD) + 0.25) * 2) / 2;
              const span = Math.max(dMax - dMin, 0.5);
              const py = (v: number) => 20 + (1 - (v - dMin) / span) * 155;
              const colors = [PALETTE.vit, '#6d6e76', PALETTE.cnn, '#968f80', PALETTE.ochre, PALETTE.recall];
              return (
                <svg viewBox="0 0 320 210" style={{ width: '100%', height: 'auto', display: 'block' }}>
                  {[0, 0.5, 1].map((u) => {
                    const val = dMin + u * span;
                    const y = py(val);
                    return (
                      <g key={u}>
                        <line x1={38} y1={y} x2={308} y2={y} stroke="#e5e0d4" />
                        <text x={33} y={y + 3} textAnchor="end" fontSize={9.5} fill={PALETTE.inkMuted} fontFamily="var(--font-mono)">
                          {val.toFixed(1)}
                        </text>
                      </g>
                    );
                  })}
                  {[1, 4, 8, 12, 16].map((t) => (
                    <text key={t} x={38 + ((t - 1) / 15) * 270} y={191} textAnchor="middle" fontSize={9.5} fill={PALETTE.inkMuted} fontFamily="var(--font-mono)">
                      {t}
                    </text>
                  ))}
                  <text x={173} y={206} textAnchor="middle" fontSize={10} fill={PALETTE.inkSecondary}>Loop step (t)</text>
                  {headStats.map((hs, idx) => {
                    const d = hs.meanDist
                      .map((v, i) => `${i === 0 ? 'M' : 'L'} ${(38 + (i / 15) * 270).toFixed(1)} ${py(v).toFixed(1)}`)
                      .join(' ');
                    const isHighlight = idx === 0 || idx === 1 || idx === 2 || idx === 5;
                    return (
                      <path key={idx} d={d} fill="none" stroke={colors[idx % colors.length]} strokeWidth={isHighlight ? 2.2 : 1.3} opacity={isHighlight ? 1 : 0.65} />
                    );
                  })}
                  <line x1={38 + ((step - 1) / 15) * 270} y1={20} x2={38 + ((step - 1) / 15) * 270} y2={175} stroke={PALETTE.ink} strokeDasharray="3 3" strokeWidth={1} />
                </svg>
              );
            })() : (
              <div style={{ fontSize: 11.8, color: PALETTE.inkMuted }}>
                Per-head distance trajectories will populate once the v2 Tesla T4 internals run finishes.
              </div>
            )}
            <div style={{ display: 'flex', flexWrap: 'wrap', gap: '4px 10px', fontSize: 10, fontFamily: 'var(--font-mono)', marginTop: 6, color: PALETTE.inkSecondary }}>
              <span><span className="legend-dot" style={{ background: PALETTE.vit }} />H1</span>
              <span><span className="legend-dot" style={{ background: PALETTE.cnn }} />H3</span>
              <span><span className="legend-dot" style={{ background: PALETTE.ochre }} />H5</span>
              <span><span className="legend-dot" style={{ background: PALETTE.recall }} />H6</span>
            </div>
          </div>
        </div>
      )}
    </EditorialStage>
  );
};
