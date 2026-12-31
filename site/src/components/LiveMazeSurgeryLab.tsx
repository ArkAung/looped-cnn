import React, { useEffect, useRef, useState } from 'react';
import * as ort from 'onnxruntime-web';
import { Eraser, Flag, Play, RefreshCw, Zap } from 'lucide-react';
import { Act2MazesData } from '../types/data';
import { EditorialStage } from './EditorialChrome';
import { PALETTE } from '../styles/palette';
import { bfsShortestPath, generateMazeJS, MazeState } from '../utils/mazeGen';

interface Props {
  data: Act2MazesData | null;
}

export const LiveMazeSurgeryLab: React.FC<Props> = ({ data }) => {
  const [size, setSize] = useState<number>(17);
  const [maze, setMaze] = useState<MazeState>(() => generateMazeJS(17));
  const [tool, setTool] = useState<'wall' | 'erase' | 'start' | 'goal'>('wall');
  const [maxT, setMaxT] = useState<number>(40);
  const [corruptAt, setCorruptAt] = useState<number>(0); // 0 = off, 15 = inject Gaussian noise into h_t
  const [cutXAt, setCutXAt] = useState<number>(0);       // 0 = off, 12 = zero out x0 recall
  const [viewT, setViewT] = useState<number>(40);
  const [overlay, setOverlay] = useState<'probs' | 'delta'>('probs');
  const [ortStatus, setOrtStatus] = useState<'loading' | 'ready' | 'error'>('loading');
  const [running, setRunning] = useState(false);
  const [painting, setPainting] = useState(false);
  const [loopProbs, setLoopProbs] = useState<number[][][]>([]);
  const [loopDeltas, setLoopDeltas] = useState<number[]>([]);
  const [normProb, setNormProb] = useState<number[][] | null>(null);
  const [elapsedMs, setElapsedMs] = useState<number>(0);

  const sessRef = useRef<{
    stem: ort.InferenceSession;
    step: ort.InferenceSession;
    head: ort.InferenceSession;
    normal: ort.InferenceSession;
  } | null>(null);
  const canvasLoopRef = useRef<HTMLCanvasElement | null>(null);
  const canvasNormRef = useRef<HTMLCanvasElement | null>(null);
  const mazeRef = useRef<MazeState>(maze);
  mazeRef.current = maze;

  useEffect(() => {
    let alive = true;
    async function init() {
      try {
        ort.env.wasm.wasmPaths = `${import.meta.env.BASE_URL}ort/`;
        ort.env.wasm.numThreads = 1;
        const base = `${import.meta.env.BASE_URL}data/onnx/`;
        const opts: ort.InferenceSession.SessionOptions = { executionProviders: ['wasm'] };
        const [stem, step, head, normal] = await Promise.all([
          ort.InferenceSession.create(`${base}maze_looped_stem.onnx`, opts),
          ort.InferenceSession.create(`${base}maze_looped_step.onnx`, opts),
          ort.InferenceSession.create(`${base}maze_looped_head.onnx`, opts),
          ort.InferenceSession.create(`${base}maze_normal.onnx`, opts),
        ]);
        if (!alive) return;
        sessRef.current = { stem, step, head, normal };
        setOrtStatus('ready');
      } catch {
        if (alive) setOrtStatus('error');
      }
    }
    init();
    return () => {
      alive = false;
    };
  }, []);

  const solveLive = async (m = mazeRef.current, tBudget = maxT, cStep = corruptAt, kStep = cutXAt) => {
    const sess = sessRef.current;
    if (!sess || running) return;
    setRunning(true);
    try {
      const H = m.size;
      const W = m.size;
      const plane = H * W;
      const xArr = new Float32Array(3 * plane);
      const zeroArr = new Float32Array(3 * plane);
      for (let i = 0; i < plane; i++) {
        xArr[i] = m.open[i];
      }
      xArr[plane + m.start[0] * W + m.start[1]] = 1.0;
      xArr[2 * plane + m.goal[0] * W + m.goal[1]] = 1.0;
      const xTensor = new ort.Tensor('float32', xArr, [1, 3, H, W]);
      const xZero = new ort.Tensor('float32', zeroArr, [1, 3, H, W]);

      const t0 = performance.now();
      const stemOut = await sess.stem.run({ x: xTensor });
      let h = stemOut.h;
      const probsSeq: number[][][] = [];
      const deltas: number[] = [];

      for (let t = 1; t <= tBudget; t++) {
        const prev = h.data as Float32Array;
        let hIn = h;
        if (cStep > 0 && t === cStep) {
          const noisy = new Float32Array(prev.length);
          for (let i = 0; i < prev.length; i++) {
            const u = Math.max(1e-6, Math.random());
            const v = Math.random();
            noisy[i] = prev[i] + 2.2 * Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
          }
          hIn = new ort.Tensor('float32', noisy, h.dims as number[]);
        }
        const xFeed = kStep > 0 && t >= kStep ? xZero : xTensor;
        const stepOut = await sess.step.run({ h: hIn, x: xFeed });
        h = stepOut.h_next;
        const cur = h.data as Float32Array;
        let diffSq = 0;
        let curSq = 0;
        for (let i = 0; i < cur.length; i++) {
          diffSq += (cur[i] - prev[i]) ** 2;
          curSq += cur[i] ** 2;
        }
        deltas.push(Math.sqrt(diffSq) / Math.max(Math.sqrt(curSq), 1e-6));

        const headOut = await sess.head.run({ h });
        const logits = headOut.logits.data as Float32Array;
        const grid: number[][] = [];
        for (let r = 0; r < H; r++) {
          const row: number[] = [];
          for (let c = 0; c < W; c++) {
            row.push(1 / (1 + Math.exp(-(logits[plane + r * W + c] - logits[r * W + c]))));
          }
          grid.push(row);
        }
        probsSeq.push(grid);
      }

      const normOut = await sess.normal.run({ x: xTensor });
      const nLog = normOut.logits.data as Float32Array;
      const nGrid: number[][] = [];
      for (let r = 0; r < H; r++) {
        const row: number[] = [];
        for (let c = 0; c < W; c++) {
          row.push(1 / (1 + Math.exp(-(nLog[plane + r * W + c] - nLog[r * W + c]))));
        }
        nGrid.push(row);
      }

      setLoopProbs(probsSeq);
      setLoopDeltas(deltas);
      setNormProb(nGrid);
      setViewT(tBudget);
      setElapsedMs(performance.now() - t0);
    } finally {
      setRunning(false);
    }
  };

  useEffect(() => {
    if (ortStatus === 'ready') {
      solveLive(mazeRef.current, maxT, corruptAt, cutXAt);
    }
  }, [ortStatus, corruptAt, cutXAt, maxT]);

  const paintMaze = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const col = Math.min(maze.size - 1, Math.max(0, Math.floor(((e.clientX - rect.left) / rect.width) * maze.size)));
    const row = Math.min(maze.size - 1, Math.max(0, Math.floor(((e.clientY - rect.top) / rect.height) * maze.size)));
    setMaze((prev) => {
      const open = new Uint8Array(prev.open);
      let start = prev.start;
      let goal = prev.goal;
      const idx = row * prev.size + col;
      if (tool === 'wall' && !(row === start[0] && col === start[1]) && !(row === goal[0] && col === goal[1])) {
        open[idx] = 0;
      } else if (tool === 'erase') {
        open[idx] = 1;
      } else if (tool === 'start') {
        open[idx] = 1;
        start = [row, col];
      } else if (tool === 'goal') {
        open[idx] = 1;
        goal = [row, col];
      }
      const sol = bfsShortestPath(prev.size, open, start, goal);
      const updated = { ...prev, open, start, goal, solution: sol.pathMask, pathLen: sol.pathLen };
      mazeRef.current = updated;
      return updated;
    });
    setLoopProbs([]);
    setNormProb(null);
  };

  const drawMaze = (
    canvas: HTMLCanvasElement | null,
    probs: number[][] | null,
    prevProbs: number[][] | null,
    accent: string,
    useDelta: boolean
  ) => {
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    const S = 260;
    canvas.width = S;
    canvas.height = S;
    const cell = S / maze.size;
    for (let r = 0; r < maze.size; r++) {
      for (let c = 0; c < maze.size; c++) {
        const isOpen = maze.open[r * maze.size + c] === 1;
        ctx.fillStyle = isOpen ? '#faf8f3' : '#26272e';
        ctx.fillRect(c * cell, r * cell, cell + 0.3, cell + 0.3);
        if (isOpen && probs) {
          if (useDelta && prevProbs) {
            const d = Math.min(1, Math.abs(probs[r][c] - prevProbs[r][c]) * 3.5);
            if (d > 0.05) {
              ctx.fillStyle = `rgba(179,116,22,${d * 0.9})`;
              ctx.fillRect(c * cell + 0.5, r * cell + 0.5, cell - 1, cell - 1);
            }
          } else {
            const p = probs[r][c];
            if (p > 0.12) {
              ctx.fillStyle = accent === PALETTE.cnn ? `rgba(29,78,137,${p * 0.85})` : `rgba(82,88,102,${p * 0.82})`;
              ctx.fillRect(c * cell + 0.5, r * cell + 0.5, cell - 1, cell - 1);
            }
          }
        }
        if (r === maze.start[0] && c === maze.start[1]) {
          ctx.fillStyle = PALETTE.recall;
          ctx.fillRect(c * cell, r * cell, cell, cell);
        } else if (r === maze.goal[0] && c === maze.goal[1]) {
          ctx.fillStyle = PALETTE.vit;
          ctx.fillRect(c * cell, r * cell, cell, cell);
        }
      }
    }
  };

  useEffect(() => {
    const idx = Math.min(viewT - 1, loopProbs.length - 1);
    const cur = idx >= 0 ? loopProbs[idx] : null;
    const prev = idx > 0 ? loopProbs[idx - 1] : null;
    drawMaze(canvasLoopRef.current, cur, prev, PALETTE.cnn, overlay === 'delta');
    drawMaze(canvasNormRef.current, normProb, null, PALETTE.deep, false);
  }, [maze, loopProbs, viewT, normProb, overlay]);

  const checkExact = (probs: number[][] | null) => {
    if (!probs || maze.pathLen === 0) return null;
    let wrong = 0;
    for (let r = 0; r < maze.size; r++) {
      for (let c = 0; c < maze.size; c++) {
        const pred = probs[r][c] >= 0.5 ? 1 : 0;
        if (pred !== maze.solution[r * maze.size + c]) wrong++;
      }
    }
    return wrong;
  };

  const loopWrong = checkExact(loopProbs[Math.min(viewT - 1, loopProbs.length - 1)] ?? null);
  const normWrong = checkExact(normProb);

  const mNorm = data?.models.find((m) => m.id === 'maze_cnn_normal');
  const mLoop = data?.models.find((m) => m.id === 'maze_cnn_looped');
  const sizes = ['9x9', '13x13', '19x19', '25x25', '31x31'];

  return (
    <EditorialStage
      id="fig-live-maze"
      label="Lab 7 · Closing Case Study"
      title="Live ONNX Maze Brain Surgery: Self-Healing Under Latent Corruption"
      controls={
        <div className="ctrl-row">
          <div className="seg-group">
            {[15, 17, 21, 25].map((s) => (
              <button
                key={s}
                type="button"
                className={`seg-btn ${size === s ? 'active' : ''}`}
                onClick={() => {
                  const nm = generateMazeJS(s);
                  mazeRef.current = nm;
                  setSize(s);
                  setMaze(nm);
                  if (ortStatus === 'ready') solveLive(nm, maxT, corruptAt, cutXAt);
                }}
              >
                {s}×{s}
              </button>
            ))}
          </div>
          <button
            type="button"
            className="chip-btn"
            onClick={() => {
              const nm = generateMazeJS(size);
              mazeRef.current = nm;
              setMaze(nm);
              if (ortStatus === 'ready') solveLive(nm, maxT, corruptAt, cutXAt);
            }}
          >
            <RefreshCw size={11} /> New Maze
          </button>
        </div>
      }
      caption={
        <>
          <strong>Try brain surgery live:</strong> Toggle <strong>Corrupt hₜ at t=15</strong> to
          inject real Gaussian noise into the hidden state mid-loop and watch the 133K-param looped
          CNN heal back onto the exact shortest path. Then toggle <strong>Cut x₀ at t=12</strong> to
          sever raw-maze recall and watch the corridor path dissolve.
        </>
      }
    >
      {mNorm && mLoop && (
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(5, 1fr)', gap: 10, paddingBottom: 14, marginBottom: 14, borderBottom: `1px solid ${PALETTE.border}` }}>
          {sizes.map((sz) => {
            const pN = mNorm.ood[sz] ? Math.max(...mNorm.ood[sz].results.map((r) => r.exactAcc)) * 100 : 0;
            const pL = mLoop.ood[sz] ? Math.max(...mLoop.ood[sz].results.map((r) => r.exactAcc)) * 100 : 0;
            return (
              <div key={sz} style={{ fontVariantNumeric: 'tabular-nums' }}>
                <div style={{ fontFamily: 'var(--font-mono)', fontSize: 10, color: PALETTE.inkMuted, marginBottom: 3 }}>
                  {sz} {sz === '9x9' || sz === '13x13' ? '(ID)' : '(OOD)'}
                </div>
                <div style={{ display: 'flex', flexDirection: 'column', gap: 3 }}>
                  <div style={{ display: 'flex', alignItems: 'center', gap: 5, fontSize: 10.2 }}>
                    <div style={{ flex: 1, height: 6, background: PALETTE.surfaceDeep }}>
                      <div style={{ width: `${pL}%`, height: '100%', background: PALETTE.cnn }} />
                    </div>
                    <span style={{ fontFamily: 'var(--font-mono)', width: 34, textAlign: 'right', color: PALETTE.cnn }}>{pL.toFixed(0)}%</span>
                  </div>
                  <div style={{ display: 'flex', alignItems: 'center', gap: 5, fontSize: 10.2 }}>
                    <div style={{ flex: 1, height: 6, background: PALETTE.surfaceDeep }}>
                      <div style={{ width: `${pN}%`, height: '100%', background: PALETTE.deep }} />
                    </div>
                    <span style={{ fontFamily: 'var(--font-mono)', width: 34, textAlign: 'right', color: PALETTE.deep }}>{pN.toFixed(0)}%</span>
                  </div>
                </div>
              </div>
            );
          })}
        </div>
      )}

      <div className="ctrl-row" style={{ justifyContent: 'space-between', marginBottom: 14 }}>
        <div className="ctrl-row">
          <button type="button" className={`chip-btn ${tool === 'wall' ? 'active' : ''}`} onClick={() => setTool('wall')}>Wall</button>
          <button type="button" className={`chip-btn ${tool === 'erase' ? 'active' : ''}`} onClick={() => setTool('erase')}><Eraser size={11} /> Path</button>
          <button type="button" className={`chip-btn ${tool === 'start' ? 'recall-active' : ''}`} onClick={() => setTool('start')}><Flag size={11} /> Start</button>
          <button type="button" className={`chip-btn ${tool === 'goal' ? 'vit-active' : ''}`} onClick={() => setTool('goal')}>Goal</button>
        </div>

        <div className="ctrl-row">
          <button
            type="button"
            className={`chip-btn ${corruptAt > 0 ? 'danger-active' : ''}`}
            onClick={() => setCorruptAt((c) => (c > 0 ? 0 : 15))}
          >
            <Zap size={11} /> Corrupt hₜ at t=15
          </button>
          <button
            type="button"
            className={`chip-btn ${cutXAt > 0 ? 'vit-active' : ''}`}
            onClick={() => setCutXAt((c) => (c > 0 ? 0 : 12))}
          >
            Cut x₀ at t=12
          </button>
          <button type="button" className="chip-btn primary" onClick={() => solveLive()} disabled={ortStatus !== 'ready' || running}>
            <Play size={11} /> {running ? 'Solving...' : 'Solve'}
          </button>
        </div>
      </div>

      <div className="grid-aside" style={{ alignItems: 'start' }}>
        <div className="grid-2" style={{ gap: 16 }}>
          <div>
            <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 5, fontSize: 12 }}>
              <strong style={{ color: PALETTE.cnn }}>Looped Recall CNN (133K)</strong>
              <span style={{ fontFamily: 'var(--font-mono)', fontSize: 10.5, color: loopWrong === 0 ? PALETTE.recall : PALETTE.danger }}>
                {loopWrong === null ? 'editing...' : loopWrong === 0 ? 'Exact Match ✓' : `${loopWrong} cells off`}
              </span>
            </div>
            <canvas
              ref={canvasLoopRef}
              onPointerDown={(e) => {
                setPainting(true);
                e.currentTarget.setPointerCapture(e.pointerId);
                paintMaze(e);
              }}
              onPointerMove={(e) => {
                if (painting) paintMaze(e);
              }}
              onPointerUp={() => {
                setPainting(false);
                if (ortStatus === 'ready') solveLive(mazeRef.current, maxT, corruptAt, cutXAt);
              }}
              style={{ width: '100%', maxWidth: 270, aspectRatio: '1/1', display: 'block', border: `1.5px solid ${PALETTE.cnn}`, cursor: 'crosshair', touchAction: 'none' }}
            />
          </div>
          <div>
            <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 5, fontSize: 12 }}>
              <strong style={{ color: PALETTE.deep }}>Deep Normal CNN (2.28M)</strong>
              <span style={{ fontFamily: 'var(--font-mono)', fontSize: 10.5, color: normWrong === 0 ? PALETTE.recall : PALETTE.danger }}>
                {normWrong === null ? 'editing...' : normWrong === 0 ? 'Exact Match ✓' : `${normWrong} cells off`}
              </span>
            </div>
            <canvas
              ref={canvasNormRef}
              style={{ width: '100%', maxWidth: 270, aspectRatio: '1/1', display: 'block', border: `1px solid ${PALETTE.borderStrong}` }}
            />
          </div>
        </div>

        <div className="panel-rule-left">
          <div style={{ fontSize: 11.8, fontWeight: 600, marginBottom: 6 }}>
            Scrub Live Trajectory (t = {viewT}/{maxT})
          </div>
          <label className="slider-wrap" style={{ width: '100%', marginBottom: 8 }}>
            <input type="range" min={1} max={Math.max(1, loopProbs.length)} value={Math.min(viewT, Math.max(1, loopProbs.length))} onChange={(e) => setViewT(Number(e.target.value))} style={{ width: '100%' }} />
          </label>
          <svg
            viewBox="0 0 260 96"
            style={{ width: '100%', height: 'auto', display: 'block', background: PALETTE.surfaceSubtle, border: `1px solid ${PALETTE.border}`, cursor: 'ew-resize' }}
            onClick={(e) => {
              const rect = e.currentTarget.getBoundingClientRect();
              const frac = (e.clientX - rect.left) / rect.width;
              setViewT(Math.max(1, Math.min(loopProbs.length, Math.round(frac * loopProbs.length))));
            }}
          >
            {loopDeltas.length > 0 && (() => {
              const maxD = Math.max(...loopDeltas, 0.1);
              const d = loopDeltas
                .map((v, i) => `${i === 0 ? 'M' : 'L'} ${((i / Math.max(loopDeltas.length - 1, 1)) * 250 + 5).toFixed(1)} ${(86 - (v / maxD) * 74).toFixed(1)}`)
                .join(' ');
              const cx = ((Math.min(viewT, loopDeltas.length) - 1) / Math.max(loopDeltas.length - 1, 1)) * 250 + 5;
              return (
                <>
                  <path d={d} fill="none" stroke={corruptAt > 0 ? PALETTE.danger : PALETTE.cnn} strokeWidth={1.8} />
                  <line x1={cx} y1={4} x2={cx} y2={92} stroke={PALETTE.ink} strokeDasharray="3 2" />
                </>
              );
            })()}
          </svg>
          <div style={{ fontFamily: 'var(--font-mono)', fontSize: 10, color: PALETTE.inkMuted, marginTop: 6, fontVariantNumeric: 'tabular-nums' }}>
            {elapsedMs > 0 ? `${maxT} steps in ${elapsedMs.toFixed(0)} ms · Δ=${(loopDeltas[viewT - 1] ?? 0).toFixed(3)}` : 'Waiting for WASM...'}
          </div>
          <div style={{ display: 'flex', gap: 6, marginTop: 10 }}>
            <button type="button" className="chip-btn" onClick={() => setMaxT((m) => (m === 40 ? 60 : 40))}>
              Max T: {maxT}
            </button>
            <button type="button" className="chip-btn" onClick={() => setOverlay((o) => (o === 'probs' ? 'delta' : 'probs'))}>
              View: {overlay === 'probs' ? 'Path' : 'Delta'}
            </button>
          </div>
        </div>
      </div>
    </EditorialStage>
  );
};
