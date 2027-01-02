import React, { useEffect, useRef, useState } from 'react';
import * as ort from 'onnxruntime-web';
import { Eraser, Flag, Play, RefreshCw, Zap } from 'lucide-react';
import { Act2MazesData } from '../types/data';
import { useExplainer } from '../context/ExplainerContext';
import { pick } from '../i18n/helpers';
import { EditorialStage, GuidedMissions, LiveTakeaway } from './EditorialChrome';
import { PALETTE } from '../styles/palette';
import { bfsShortestPath, generateMazeJS, MazeState } from '../utils/mazeGen';

interface Props {
  data: Act2MazesData | null;
}

interface MazeRunParams {
  maze: MazeState;
  maxT: number;
  corruptAt: number;
  cutXAt: number;
}

export const LiveMazeSurgeryLab: React.FC<Props> = ({ data }) => {
  const { markExplored, lang } = useExplainer();
  const [size, setSize] = useState<number>(17);
  const [maze, setMaze] = useState<MazeState>(() => generateMazeJS(17));
  const [tool, setTool] = useState<'wall' | 'erase' | 'start' | 'goal'>('wall');
  const [maxT, setMaxT] = useState<number>(40);
  const [corruptAt, setCorruptAt] = useState<number>(0);
  const [cutXAt, setCutXAt] = useState<number>(0);
  const [viewT, setViewT] = useState<number>(40);
  const [overlay, setOverlay] = useState<'probs' | 'delta'>('probs');
  const [ortStatus, setOrtStatus] = useState<'loading' | 'ready' | 'error'>('loading');
  const [isRunning, setIsRunning] = useState(false);
  const [painting, setPainting] = useState(false);
  const [loopProbs, setLoopProbs] = useState<number[][][]>([]);
  const [loopDeltas, setLoopDeltas] = useState<number[]>([]);
  const [normProb, setNormProb] = useState<number[][] | null>(null);
  const [elapsedMs, setElapsedMs] = useState<number>(0);
  const [activeMission, setActiveMission] = useState<string | undefined>(undefined);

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

  // Ref-based run queue so slider drags or rapid toggles never drop updates
  const runningRef = useRef(false);
  const pendingRef = useRef<MazeRunParams | null>(null);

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
    if (!sess) return;
    if (runningRef.current) {
      pendingRef.current = { maze: m, maxT: tBudget, corruptAt: cStep, cutXAt: kStep };
      return;
    }
    runningRef.current = true;
    setIsRunning(true);
    let nextParams: MazeRunParams | null = { maze: m, maxT: tBudget, corruptAt: cStep, cutXAt: kStep };
    try {
      while (nextParams) {
        const p = nextParams;
        pendingRef.current = null;
        const H = p.maze.size;
        const W = p.maze.size;
        const plane = H * W;
        const xArr = new Float32Array(3 * plane);
        const zeroArr = new Float32Array(3 * plane);
        for (let i = 0; i < plane; i++) xArr[i] = p.maze.open[i];
        xArr[plane + p.maze.start[0] * W + p.maze.start[1]] = 1.0;
        xArr[2 * plane + p.maze.goal[0] * W + p.maze.goal[1]] = 1.0;
        const xTensor = new ort.Tensor('float32', xArr, [1, 3, H, W]);
        const xZero = new ort.Tensor('float32', zeroArr, [1, 3, H, W]);

        const t0 = performance.now();
        const stemOut = await sess.stem.run({ x: xTensor });
        let h = stemOut.h;
        const probsSeq: number[][][] = [];
        const deltas: number[] = [];

        for (let t = 1; t <= p.maxT; t++) {
          const prev = h.data as Float32Array;
          let hIn = h;
          if (p.corruptAt > 0 && t === p.corruptAt) {
            const noisy = new Float32Array(prev.length);
            for (let i = 0; i < prev.length; i++) {
              const u = Math.max(1e-6, Math.random());
              const v = Math.random();
              noisy[i] = prev[i] + 2.2 * Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
            }
            hIn = new ort.Tensor('float32', noisy, h.dims as number[]);
          }
          const xFeed = p.cutXAt > 0 && t >= p.cutXAt ? xZero : xTensor;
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
        setViewT(p.maxT);
        setElapsedMs(performance.now() - t0);
        nextParams = pendingRef.current;
      }
    } finally {
      runningRef.current = false;
      setIsRunning(false);
    }
  };

  useEffect(() => {
    if (ortStatus === 'ready') solveLive(mazeRef.current, maxT, corruptAt, cutXAt);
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
      if (tool === 'wall' && !(row === start[0] && col === start[1]) && !(row === goal[0] && col === goal[1])) open[idx] = 0;
      else if (tool === 'erase') open[idx] = 1;
      else if (tool === 'start') { open[idx] = 1; start = [row, col]; }
      else if (tool === 'goal') { open[idx] = 1; goal = [row, col]; }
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
        ctx.fillStyle = isOpen ? '#f8fafc' : '#1e293b';
        ctx.fillRect(c * cell, r * cell, cell + 0.3, cell + 0.3);
        if (isOpen && probs) {
          if (useDelta && prevProbs) {
            const d = Math.min(1, Math.abs(probs[r][c] - prevProbs[r][c]) * 3.5);
            if (d > 0.05) {
              ctx.fillStyle = `rgba(180,83,9,${d * 0.9})`;
              ctx.fillRect(c * cell + 0.5, r * cell + 0.5, cell - 1, cell - 1);
            }
          } else {
            const p = probs[r][c];
            if (p > 0.12) {
              ctx.fillStyle = accent === PALETTE.cnn ? `rgba(29,78,216,${p * 0.85})` : `rgba(71,85,105,${p * 0.82})`;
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

  const missions = [
    {
      id: 'hard21',
      label: pick(lang, '21×21 unseen maze (T = 60)', '21×21 မမြင်ဖူးတဲ့ maze (T = 60)'),
      onClick: () => {
        const nm = generateMazeJS(21);
        mazeRef.current = nm;
        setSize(21);
        setMaze(nm);
        setMaxT(60);
        setCorruptAt(0);
        setCutXAt(0);
        setActiveMission('hard21');
        if (ortStatus === 'ready') solveLive(nm, 60, 0, 0);
      },
    },
    {
      id: 'shock',
      label: pick(lang, 'Perturb state hₜ at t = 15', 't = 15 မှာ state hₜ ကို noise ထည့်နှောင့်ယှက်ပါ'),
      onClick: () => {
        setCorruptAt(15);
        setCutXAt(0);
        setActiveMission('shock');
      },
    },
    {
      id: 'cut',
      label: pick(lang, 'Zero x₀ input at t = 12', 't = 12 မှာ x₀ input ကို 0 လုပ်ပါ'),
      onClick: () => {
        setCutXAt(12);
        setCorruptAt(0);
        setActiveMission('cut');
      },
    },
  ];

  return (
    <EditorialStage
      id="fig-live-maze"
      label="Figure 8"
      title={pick(
        lang,
        'Client-Side 2D Maze Solver: Edits and Mid-Loop Interventions',
        'Browser တွင်း 2D Maze ဖြေရှင်းစက်: ပြင်ဆင်မှုနဲ့ loop အလယ် ကြားဝင်စမ်းသပ်ချက်တွေ'
      )}
      controls={
        <div className="ctrl-row">
          <div className="seg-group">
            {[15, 17, 21, 25].map((s) => (
              <button
                key={s}
                type="button"
                className={`seg-btn ${size === s ? 'active' : ''}`}
                onClick={() => {
                  markExplored('sec-mazes');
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
              markExplored('sec-mazes');
              const nm = generateMazeJS(size);
              mazeRef.current = nm;
              setMaze(nm);
              if (ortStatus === 'ready') solveLive(nm, maxT, corruptAt, cutXAt);
            }}
          >
            <RefreshCw size={11} /> {pick(lang, 'New Maze', 'Maze အသစ်')}
          </button>
        </div>
      }
      caption={
        <>
          {pick(
            lang,
            <>
              Both models were trained on <code>9×9</code> and <code>13×13</code> mazes. Editing walls or moving the start and goal cells reruns both ONNX models in the browser; scrubbing the pass slider or clicking the delta curve inspects intermediate states across unseen corridor lengths.
            </>,
            <>
              model နှစ်ခုလုံးကို <code>9×9</code> နဲ့ <code>13×13</code> maze တွေပေါ်မှာပဲ လေ့ကျင့်ထားပါတယ်။ နံရံတွေ ပြင်လိုက်တာ၊ အစနဲ့ ပန်းတိုင်အကွက်တွေ ရွှေ့လိုက်တာနဲ့ ONNX model နှစ်ခုလုံး browser ထဲမှာ ပြန် run ပါတယ်။ pass slider ကို ရွှေ့တာ ဒါမှမဟုတ် delta မျဉ်းပေါ် နှိပ်တာနဲ့ မမြင်ဖူးသေးတဲ့ လမ်းအရှည်တွေအတွက် ကြားခံ state တွေကို စစ်ကြည့်နိုင်ပါတယ်။
            </>
          )}
        </>
      }
    >
      <GuidedMissions missions={missions} activeId={activeMission} sectionId="sec-mazes" />

      {mNorm && mLoop && (
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(5, 1fr)', gap: 10, paddingBottom: 14, marginBottom: 14, borderBottom: `1px solid ${PALETTE.border}` }}>
          {sizes.map((sz) => {
            const pN = mNorm.ood[sz] ? Math.max(...mNorm.ood[sz].results.map((r) => r.exactAcc)) * 100 : 0;
            const pL = mLoop.ood[sz] ? Math.max(...mLoop.ood[sz].results.map((r) => r.exactAcc)) * 100 : 0;
            return (
              <div key={sz} style={{ fontVariantNumeric: 'tabular-nums' }}>
                <div style={{ fontFamily: 'var(--font-mono)', fontSize: 10, color: PALETTE.inkMuted, marginBottom: 3 }}>
                  {sz} {sz === '9x9' || sz === '13x13' ? pick(lang, '(seen)', '(လေ့ကျင့်ပြီး)') : pick(lang, '(unseen)', '(မမြင်ဖူး)')}
                </div>
                <div style={{ display: 'flex', flexDirection: 'column', gap: 3 }}>
                  <div style={{ display: 'flex', alignItems: 'center', gap: 5, fontSize: 10.2 }}>
                    <div style={{ flex: 1, height: 6, background: PALETTE.surfaceDeep, borderRadius: 3, overflow: 'hidden' }}>
                      <div style={{ width: `${pL}%`, height: '100%', background: PALETTE.cnn }} />
                    </div>
                    <span style={{ fontFamily: 'var(--font-mono)', width: 32, textAlign: 'right', color: PALETTE.cnn }}>{pL.toFixed(0)}%</span>
                  </div>
                  <div style={{ display: 'flex', alignItems: 'center', gap: 5, fontSize: 10.2 }}>
                    <div style={{ flex: 1, height: 6, background: PALETTE.surfaceDeep, borderRadius: 3, overflow: 'hidden' }}>
                      <div style={{ width: `${pN}%`, height: '100%', background: PALETTE.deep }} />
                    </div>
                    <span style={{ fontFamily: 'var(--font-mono)', width: 32, textAlign: 'right', color: PALETTE.deep }}>{pN.toFixed(0)}%</span>
                  </div>
                </div>
              </div>
            );
          })}
        </div>
      )}

      <div className="ctrl-row" style={{ justifyContent: 'space-between', marginBottom: 14 }}>
        <div className="ctrl-row">
          <button type="button" className={`chip-btn ${tool === 'wall' ? 'active' : ''}`} onClick={() => setTool('wall')}>{pick(lang, 'Wall', 'နံရံ')}</button>
          <button type="button" className={`chip-btn ${tool === 'erase' ? 'active' : ''}`} onClick={() => setTool('erase')}><Eraser size={11} /> {pick(lang, 'Path', 'လမ်း')}</button>
          <button type="button" className={`chip-btn ${tool === 'start' ? 'recall-active' : ''}`} onClick={() => setTool('start')}><Flag size={11} /> {pick(lang, 'Start', 'အစ')}</button>
          <button type="button" className={`chip-btn ${tool === 'goal' ? 'vit-active' : ''}`} onClick={() => setTool('goal')}>{pick(lang, 'Goal', 'ပန်းတိုင်')}</button>
        </div>

        <div className="ctrl-row">
          <button
            type="button"
            className={`chip-btn ${corruptAt > 0 ? 'danger-active' : ''}`}
            onClick={() => {
              markExplored('sec-mazes');
              setCorruptAt((c) => (c > 0 ? 0 : 15));
            }}
          >
            <Zap size={11} /> {pick(lang, 'Perturb hₜ at t=15', 't=15 မှာ hₜ နှောင့်ယှက်')}
          </button>
          <button
            type="button"
            className={`chip-btn ${cutXAt > 0 ? 'vit-active' : ''}`}
            onClick={() => {
              markExplored('sec-mazes');
              setCutXAt((c) => (c > 0 ? 0 : 12));
            }}
          >
            {pick(lang, 'Zero x₀ at t=12', 't=12 မှာ x₀ ဖြတ်')}
          </button>
          <button type="button" className="chip-btn primary" onClick={() => solveLive()} disabled={ortStatus !== 'ready'}>
            <Play size={11} /> {isRunning ? pick(lang, 'Solving...', 'ဖြေရှင်းနေတယ်...') : pick(lang, 'Solve', 'ဖြေရှင်းပါ')}
          </button>
        </div>
      </div>

      <div className="grid-aside" style={{ alignItems: 'start' }}>
        <div className="grid-2" style={{ gap: 16 }}>
          <div>
            <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 5, fontSize: 12 }}>
              <strong style={{ color: PALETTE.cnn }}>Looped Recall CNN (133K)</strong>
              <span style={{ fontFamily: 'var(--font-mono)', fontSize: 10.6, fontWeight: 600, color: loopWrong === 0 ? PALETTE.recall : PALETTE.danger }}>
                {loopWrong === null
                  ? pick(lang, 'editing...', 'ပြင်နေတယ်...')
                  : loopWrong === 0
                    ? pick(lang, 'Exact Match ✓', 'အတိအကျ မှန် ✓')
                    : pick(lang, `${loopWrong} cells off`, `${loopWrong} ကွက် လွဲ`)}
              </span>
            </div>
            <canvas
              ref={canvasLoopRef}
              onPointerDown={(e) => {
                markExplored('sec-mazes');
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
              onPointerCancel={() => setPainting(false)}
              style={{ width: '100%', maxWidth: 270, aspectRatio: '1/1', display: 'block', border: `1.5px solid ${PALETTE.cnn}`, borderRadius: 6, cursor: 'crosshair', touchAction: 'none' }}
            />
          </div>
          <div>
            <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 5, fontSize: 12 }}>
              <strong style={{ color: PALETTE.deep }}>Fixed 20-Layer CNN (2.28M)</strong>
              <span style={{ fontFamily: 'var(--font-mono)', fontSize: 10.6, fontWeight: 600, color: normWrong === 0 ? PALETTE.recall : PALETTE.danger }}>
                {normWrong === null
                  ? pick(lang, 'editing...', 'ပြင်နေတယ်...')
                  : normWrong === 0
                    ? pick(lang, 'Exact Match ✓', 'အတိအကျ မှန် ✓')
                    : pick(lang, `${normWrong} cells off`, `${normWrong} ကွက် လွဲ`)}
              </span>
            </div>
            <canvas
              ref={canvasNormRef}
              style={{ width: '100%', maxWidth: 270, aspectRatio: '1/1', display: 'block', border: `1px solid ${PALETTE.borderStrong}`, borderRadius: 6 }}
            />
          </div>
        </div>

        <div className="panel-rule-left">
          <div style={{ fontSize: 12, fontWeight: 600, marginBottom: 6 }}>
            {pick(lang, `Pass Trajectory (t = ${viewT}/${maxT})`, `Pass လမ်းကြောင်း (t = ${viewT}/${maxT})`)}
          </div>
          <label className="slider-wrap" style={{ width: '100%', marginBottom: 8 }}>
            <input type="range" min={1} max={Math.max(1, loopProbs.length)} value={Math.min(viewT, Math.max(1, loopProbs.length))} onChange={(e) => setViewT(Number(e.target.value))} style={{ width: '100%' }} />
          </label>
          <svg
            viewBox="0 0 260 104"
            style={{ width: '100%', height: 'auto', display: 'block', background: PALETTE.paperTop, border: `1px solid ${PALETTE.border}`, borderRadius: 6, cursor: 'ew-resize' }}
            onClick={(e) => {
              const rect = e.currentTarget.getBoundingClientRect();
              const frac = (e.clientX - rect.left) / rect.width;
              setViewT(Math.max(1, Math.min(loopProbs.length, Math.round(frac * loopProbs.length))));
            }}
          >
            {loopDeltas.length > 0 && (() => {
              const maxD = Math.max(...loopDeltas, 0.1);
              const xOf = (t1: number) => ((t1 - 1) / Math.max(loopDeltas.length - 1, 1)) * 246 + 7;
              const d = loopDeltas
                .map((v, i) => `${i === 0 ? 'M' : 'L'} ${xOf(i + 1).toFixed(1)} ${(90 - (v / maxD) * 70).toFixed(1)}`)
                .join(' ');
              const cx = xOf(Math.min(viewT, loopDeltas.length));
              return (
                <>
                  {corruptAt > 0 && corruptAt <= loopDeltas.length && (
                    <g>
                      <line x1={xOf(corruptAt)} y1={14} x2={xOf(corruptAt)} y2={96} stroke={PALETTE.danger} strokeDasharray="3 2" strokeWidth={1.3} />
                      <text x={Math.min(200, xOf(corruptAt) + 3)} y={11} fontSize={8.6} fontWeight={600} fill={PALETTE.danger} fontFamily="var(--font-mono)">
                        Noise t={corruptAt}
                      </text>
                    </g>
                  )}
                  {cutXAt > 0 && cutXAt <= loopDeltas.length && (
                    <g>
                      <line x1={xOf(cutXAt)} y1={14} x2={xOf(cutXAt)} y2={96} stroke={PALETTE.ochre} strokeDasharray="3 2" strokeWidth={1.3} />
                      <text x={Math.min(200, xOf(cutXAt) + 3)} y={11} fontSize={8.6} fontWeight={600} fill={PALETTE.ochre} fontFamily="var(--font-mono)">
                        Zero x₀ t={cutXAt}
                      </text>
                    </g>
                  )}
                  <path d={d} fill="none" stroke={corruptAt > 0 ? PALETTE.danger : PALETTE.cnn} strokeWidth={1.9} />
                  <line x1={cx} y1={14} x2={cx} y2={96} stroke={PALETTE.ink} strokeDasharray="2 2" />
                </>
              );
            })()}
          </svg>
          <div style={{ fontFamily: 'var(--font-mono)', fontSize: 10.2, color: PALETTE.inkMuted, marginTop: 6, fontVariantNumeric: 'tabular-nums' }}>
            {elapsedMs > 0
              ? pick(
                  lang,
                  `${maxT} steps in ${elapsedMs.toFixed(0)} ms · Δ=${(loopDeltas[viewT - 1] ?? 0).toFixed(3)}`,
                  `${maxT} steps (${elapsedMs.toFixed(0)} ms) · Δ=${(loopDeltas[viewT - 1] ?? 0).toFixed(3)}`
                )
              : pick(lang, 'Waiting for WASM...', 'WASM ကို စောင့်နေပါတယ်...')}
          </div>
          <div style={{ display: 'flex', gap: 6, marginTop: 10 }}>
            <button type="button" className="chip-btn" onClick={() => setMaxT((m) => (m === 40 ? 60 : 40))}>
              {pick(lang, `Max passes: ${maxT}`, `အများဆုံး pass: ${maxT}`)}
            </button>
            <button type="button" className="chip-btn" onClick={() => setOverlay((o) => (o === 'probs' ? 'delta' : 'probs'))}>
              {overlay === 'probs'
                ? pick(lang, 'View: Path', 'မြင်ကွင်း: လမ်းကြောင်း')
                : pick(lang, 'View: Step Delta', 'မြင်ကွင်း: Step Delta')}
            </button>
          </div>
        </div>
      </div>

      <LiveTakeaway tone={corruptAt > 0 && loopWrong === 0 ? 'viridian' : cutXAt > 0 ? 'ochre' : 'blue'}>
        {corruptAt > 0 ? (
          pick(
            lang,
            <>
              After adding Gaussian noise (σ = 2.2) to <code>hₜ</code> at <strong>t = {corruptAt}</strong> (red marker on the delta curve), the 133K-parameter looped CNN is currently{' '}
              <strong>{loopWrong === 0 ? 'at an exact match' : `${loopWrong} cells off`}</strong> at pass <strong>{viewT}</strong>. Continued input recall via <code>x₀</code> supplies the maze geometry on subsequent passes so the predicted path recovers.
            </>,
            <>
              <strong>t = {corruptAt}</strong> မှာ <code>hₜ</code> ထဲ Gaussian noise (σ = 2.2) ထည့်လိုက်ပြီးနောက် (delta မျဉ်းပေါ်က အနီအမှတ်) pass <strong>{viewT}</strong> မှာ 133K parameter looped CNN က{' '}
              <strong>{loopWrong === 0 ? 'အတိအကျ မှန်နေပါတယ်' : `${loopWrong} ကွက် လွဲနေပါတယ်`}</strong>။ အမြဲပြန်ပေးနေတဲ့ <code>x₀</code> input recall က နောက် pass တွေမှာ maze ပုံသဏ္ဌာန်ကို ပြန်ပံ့ပိုးပေးလို့ ခန့်မှန်းထားတဲ့ လမ်းကြောင်း ပြန်မှန်လာပါတယ်။
            </>
          )
        ) : cutXAt > 0 ? (
          pick(
            lang,
            <>
              With <strong>x₀ zeroed from t = {cutXAt}</strong> (amber marker), the recurrent block loses access to the maze layout and the predicted path degrades ({loopWrong ?? '?'} cells off at pass {viewT}).
            </>,
            <>
              <strong>t = {cutXAt} ကနေစပြီး x₀ ကို 0 လုပ်လိုက်တဲ့အခါ</strong> (ပယင်းရောင် အမှတ်) recurrent block က maze ဖွဲ့စည်းပုံကို ပြန်မကြည့်နိုင်တော့လို့ ခန့်မှန်းထားတဲ့ လမ်းကြောင်း ပျက်သွားပါတယ် (pass {viewT} မှာ {loopWrong ?? '?'} ကွက် လွဲ)။
            </>
          )
        ) : loopWrong === 0 && (normWrong ?? 0) > 0 ? (
          pick(
            lang,
            <>
              On this <strong>{size}×{size}</strong> maze, the <strong>133K</strong> looped model reached an exact match in <strong>{maxT} passes</strong>, while the <strong>2.28M</strong> fixed-depth model missed <strong>{normWrong} cells</strong>.
            </>,
            <>
              ဒီ <strong>{size}×{size}</strong> maze ပေါ်မှာ <strong>133K</strong> looped model က <strong>{maxT} passes</strong> အတွင်း အတိအကျ မှန်ကန်ပြီး <strong>2.28M</strong> ပုံသေ depth model ကတော့ <strong>{normWrong} ကွက်</strong> လွဲနေပါတယ်။
            </>
          )
        ) : (
          pick(
            lang,
            <>
              Select a preset above or draw a longer detour on the left grid to compare both models when the shortest path exceeds the fixed 20-layer receptive field.
            </>,
            <>
              အပေါ်က preset တစ်ခုကို ရွေးပါ၊ ဒါမှမဟုတ် အတိုဆုံးလမ်းကြောင်းက 20-layer ပုံသေ receptive field ထက် ကျော်သွားအောင် ဘယ်ဘက် grid ပေါ်မှာ ပိုရှည်တဲ့ လမ်းကွေ့တစ်ခု ဆွဲကြည့်ပြီး model နှစ်ခုကို နှိုင်းယှဉ်ပါ။
            </>
          )
        )}
      </LiveTakeaway>
    </EditorialStage>
  );
};
