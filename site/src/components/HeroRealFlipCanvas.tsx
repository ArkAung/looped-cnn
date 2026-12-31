import React, { useEffect, useRef, useState } from 'react';
import { MoveHorizontal } from 'lucide-react';
import { Act1InternalsData } from '../types/data';
import { useExplainer } from '../context/ExplainerContext';
import { PALETTE, seqRgb } from '../styles/palette';

interface Props {
  data: Act1InternalsData | null;
}

export const HeroRealFlipCanvas: React.FC<Props> = ({ data }) => {
  const { selectedSampleIdx, setSelectedSampleIdx } = useExplainer();
  const [curtain, setCurtain] = useState(0.5);
  const [dragging, setDragging] = useState(false);
  const [modelKey, setModelKey] = useState<'vit_looped' | 'iso_cnn_looped_1x8'>('iso_cnn_looped_1x8');
  const [imgObj, setImgObj] = useState<HTMLImageElement | null>(null);
  const boxRef = useRef<HTMLDivElement | null>(null);
  const leftCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const rightCanvasRef = useRef<HTMLCanvasElement | null>(null);

  const meta = data?.microscopeMeta[selectedSampleIdx];
  const entry = data?.models[modelKey]?.samples[selectedSampleIdx];

  useEffect(() => {
    if (!meta) return;
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.onload = () => setImgObj(img);
    img.src = `${import.meta.env.BASE_URL}${meta.imageUrl}`;
  }, [meta?.imageUrl]);

  const drawSide = (canvas: HTMLCanvasElement | null, stepIdx: number) => {
    if (!canvas || !entry) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    const S = 288;
    canvas.width = S;
    canvas.height = S;
    ctx.clearRect(0, 0, S, S);
    if (imgObj) ctx.drawImage(imgObj, 0, 0, S, S);

    const map =
      entry.spatialLogitTrue?.[stepIdx] ??
      entry.energyMaps[Math.min(stepIdx, entry.energyMaps.length - 1)];
    if (!map) return;
    const h = map.length;
    const w = map[0].length;
    const cw = S / w;
    const ch = S / h;
    const tone = stepIdx === 0 ? 'terracotta' : 'viridian';
    for (let r = 0; r < h; r++) {
      for (let c = 0; c < w; c++) {
        const v = Math.max(0, Math.min(1, map[r][c]));
        const [rr, gg, bb] = seqRgb(v, tone);
        ctx.fillStyle = `rgba(${rr},${gg},${bb},${v * 0.56})`;
        ctx.fillRect(c * cw, r * ch, cw + 0.5, ch + 0.5);
      }
    }
  };

  useEffect(() => {
    drawSide(leftCanvasRef.current, 0);
    drawSide(rightCanvasRef.current, 7);
  }, [imgObj, entry]);

  const updateFromClientX = (clientX: number) => {
    const el = boxRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    setCurtain(Math.min(0.96, Math.max(0.04, (clientX - rect.left) / rect.width)));
  };

  if (!data || !meta || !entry) {
    return (
      <div style={{ borderTop: `2px solid ${PALETTE.ink}`, borderBottom: `1px solid ${PALETTE.borderStrong}`, padding: 20, fontSize: 12.5, color: PALETTE.inkMuted, background: PALETTE.surface }}>
        Loading real model predictions...
      </div>
    );
  }

  const m1 = entry.stepsMeta[0];
  const m8 = entry.stepsMeta[7] ?? entry.stepsMeta[entry.stepsMeta.length - 1];
  const ok1 = m1.predIdx === meta.trueLabel;
  const ok8 = m8.predIdx === meta.trueLabel;

  return (
    <div style={{ borderTop: `2px solid ${PALETTE.ink}`, borderBottom: `1px solid ${PALETTE.borderStrong}`, padding: '12px 14px 12px', background: PALETTE.surface, fontFamily: 'var(--font-sans)' }}>
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 8, gap: 8 }}>
        <span style={{ fontFamily: 'var(--font-mono)', fontSize: 9.8, textTransform: 'uppercase', letterSpacing: '0.1em', color: PALETTE.inkMuted }}>
          Drag curtain: t = 1 vs. t = 8
        </span>
        <div className="seg-group" role="tablist" aria-label="Hero model selector">
          <button
            type="button"
            className={`seg-btn vit ${modelKey === 'vit_looped' ? 'active' : ''}`}
            style={{ fontSize: 10.6, padding: '2px 7px 4px' }}
            onClick={() => setModelKey('vit_looped')}
          >
            Looped ViT
          </button>
          <button
            type="button"
            className={`seg-btn ${modelKey === 'iso_cnn_looped_1x8' ? 'active' : ''}`}
            style={{ fontSize: 10.6, padding: '2px 7px 4px' }}
            onClick={() => setModelKey('iso_cnn_looped_1x8')}
          >
            Looped CNN
          </button>
        </div>
      </div>

      {/* Draggable Split-Curtain Photo */}
      <div
        ref={boxRef}
        onPointerDown={(e) => {
          setDragging(true);
          e.currentTarget.setPointerCapture(e.pointerId);
          updateFromClientX(e.clientX);
        }}
        onPointerMove={(e) => {
          if (dragging) updateFromClientX(e.clientX);
        }}
        onPointerUp={() => setDragging(false)}
        style={{
          position: 'relative',
          width: '100%',
          maxWidth: 320,
          aspectRatio: '1 / 1',
          margin: '0 auto',
          cursor: 'ew-resize',
          userSelect: 'none',
          touchAction: 'none',
          border: `1px solid ${PALETTE.borderStrong}`,
          overflow: 'hidden',
        }}
        aria-label="Draggable split curtain comparing step 1 and step 8 predictions"
      >
        <canvas ref={rightCanvasRef} style={{ position: 'absolute', inset: 0, width: '100%', height: '100%', display: 'block' }} />
        <div
          style={{
            position: 'absolute',
            inset: 0,
            clipPath: `inset(0 ${(1 - curtain) * 100}% 0 0)`,
          }}
        >
          <canvas ref={leftCanvasRef} style={{ position: 'absolute', inset: 0, width: '100%', height: '100%', display: 'block' }} />
        </div>
        <div
          style={{
            position: 'absolute',
            top: 0,
            bottom: 0,
            left: `${curtain * 100}%`,
            width: 2,
            background: '#ffffff',
            boxShadow: '0 0 0 1px rgba(24,24,27,0.45)',
            transform: 'translateX(-1px)',
            pointerEvents: 'none',
          }}
        >
          <div
            style={{
              position: 'absolute',
              top: '50%',
              left: '50%',
              transform: 'translate(-50%, -50%)',
              width: 26,
              height: 26,
              borderRadius: '50%',
              background: '#ffffff',
              border: `1.5px solid ${PALETTE.ink}`,
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
            }}
          >
            <MoveHorizontal size={13} color={PALETTE.ink} />
          </div>
        </div>
        <span style={{ position: 'absolute', top: 6, left: 6, background: 'rgba(24,24,27,0.78)', color: '#fff', fontFamily: 'var(--font-mono)', fontSize: 9.8, padding: '2px 5px' }}>
          t = 1
        </span>
        <span style={{ position: 'absolute', top: 6, right: 6, background: 'rgba(30,111,92,0.88)', color: '#fff', fontFamily: 'var(--font-mono)', fontSize: 9.8, padding: '2px 5px' }}>
          t = 8
        </span>
      </div>

      {/* Live step 1 vs step 8 comparison readout */}
      <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 10, marginTop: 10, paddingTop: 8, borderTop: `1px solid ${PALETTE.border}`, fontSize: 11.4, fontVariantNumeric: 'tabular-nums' }}>
        <div>
          <div style={{ fontFamily: 'var(--font-mono)', fontSize: 9.2, color: PALETTE.inkMuted, textTransform: 'uppercase' }}>
            Pass 1 Guess
          </div>
          <strong style={{ color: ok1 ? PALETTE.recall : PALETTE.danger }}>
            {m1.predClass} ({(m1.top3[0].prob * 100).toFixed(0)}%) {ok1 ? '✓' : '✗'}
          </strong>
        </div>
        <div style={{ textAlign: 'right' }}>
          <div style={{ fontFamily: 'var(--font-mono)', fontSize: 9.2, color: PALETTE.inkMuted, textTransform: 'uppercase' }}>
            Pass 8 Guess
          </div>
          <strong style={{ color: ok8 ? PALETTE.recall : PALETTE.danger }}>
            {m8.predClass} ({(m8.top3[0].prob * 100).toFixed(0)}%) {ok8 ? '✓' : '✗'}
          </strong>
        </div>
      </div>

      {/* Compact photo strip synced across entire explainer */}
      <div style={{ display: 'flex', gap: 4, marginTop: 8, overflowX: 'auto', paddingBottom: 2 }}>
        {data.microscopeMeta.slice(0, 6).map((m, i) => (
          <button
            key={m.id}
            type="button"
            className={`thumb-btn ${i === selectedSampleIdx ? 'active' : ''}`}
            onClick={() => setSelectedSampleIdx(i)}
            title={`Select ${m.trueClass} across the whole guide`}
            style={{ padding: 1 }}
          >
            <img src={`${import.meta.env.BASE_URL}${m.imageUrl}`} alt={m.trueClass} style={{ width: 34, height: 34 }} />
            {m.isFlipCandidate && <span className="flip-pip" style={{ fontSize: 7, padding: '0 2px' }}>flip</span>}
          </button>
        ))}
      </div>
    </div>
  );
};
