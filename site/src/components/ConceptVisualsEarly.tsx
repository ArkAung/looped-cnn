import React, { useMemo, useState } from 'react';
import { ArrowDownRight, Check, Layers, RefreshCw, X } from 'lucide-react';
import { Act1BenchmarksData, Act2MazesData } from '../types/data';
import { EditorialStage, LiveTakeaway } from './EditorialChrome';
import { PALETTE } from '../styles/palette';
import { useExplainer } from '../context/ExplainerContext';
import { pick } from '../i18n/helpers';

export interface StudyOverviewDiagramProps {
  benchmarks: Act1BenchmarksData | null;
  mazes: Act2MazesData | null;
}

type StudyTask = 'imagenette' | 'mazes';
type CellId = 'cnn-unrolled' | 'cnn-looped' | 'vit-unrolled' | 'vit-looped';

interface CellSpec {
  id: CellId;
  family: 'cnn' | 'vit';
  regime: 'unrolled' | 'looped';
  title: string;
  subtitle: string;
  accent: string;
  softBg: string;
  paramsLabel: string;
  metricPrimaryLabel: string;
  metricPrimaryValue: string;
  metricSecondary: string;
  summary: string;
  jumps: { href: string; label: string }[];
  notEvaluated?: boolean;
}

function fmtParams(n?: number): string {
  if (n === undefined) return 'n/a';
  if (n >= 1e6) return `${(n / 1e6).toFixed(2)}M`;
  return `${(n / 1e3).toFixed(0)}K`;
}

function bestMazeAcc(
  mazes: Act2MazesData | null,
  modelId: string,
  gridKey: string
): { acc: number; steps: number } | null {
  const m = mazes?.models.find((rec) => rec.id === modelId);
  const entry = m?.ood[gridKey];
  if (!entry || entry.results.length === 0) return null;
  return entry.results.reduce(
    (best, r) => (r.exactAcc > best.acc ? { acc: r.exactAcc, steps: r.steps } : best),
    { acc: -1, steps: entry.results[0].steps }
  );
}

const MatrixMiniIcon: React.FC<{ family: 'cnn' | 'vit'; regime: 'unrolled' | 'looped'; color: string }> = ({
  family,
  regime,
  color,
}) => (
  <svg width="56" height="28" viewBox="0 0 56 28" aria-hidden="true" style={{ flexShrink: 0 }}>
    {regime === 'unrolled' ? (
      <g>
        {[0, 1, 2, 3].map((i) => (
          <rect
            key={i}
            x={3 + i * 7}
            y={5}
            width={5}
            height={18}
            rx={1.5}
            fill={color}
            opacity={0.28 + i * 0.22}
          />
        ))}
      </g>
    ) : (
      <g>
        <rect x={6} y={7} width={16} height={14} rx={3} fill={color} opacity={0.16} stroke={color} strokeWidth={1.5} />
        <path
          d="M 22 11 C 27 11, 27 3.5, 14 3.5 C 5 3.5, 5 7, 9 7"
          fill="none"
          stroke={color}
          strokeWidth={1.4}
          strokeLinecap="round"
        />
        <polygon points="9.5,5.2 12.2,7.2 8.8,8.8" fill={color} />
      </g>
    )}

    <line x1={32} y1={4} x2={32} y2={24} stroke={PALETTE.borderStrong} strokeWidth={1} />

    {family === 'cnn' ? (
      <g transform="translate(36, 4)">
        {[0, 1, 2].map((r) =>
          [0, 1, 2].map((c) => (
            <rect
              key={`${r}-${c}`}
              x={c * 6}
              y={r * 6}
              width={5}
              height={5}
              rx={1}
              fill={r === 1 && c === 1 ? color : PALETTE.borderStrong}
              opacity={r === 1 && c === 1 ? 0.9 : 0.65}
            />
          ))
        )}
      </g>
    ) : (
      <g transform="translate(36, 4)">
        {[
          [3, 3],
          [15, 3],
          [3, 15],
          [15, 15],
        ].map(([x1, y1], i, pts) =>
          pts.slice(i + 1).map(([x2, y2], j) => (
            <line
              key={`${i}-${j}`}
              x1={x1}
              y1={y1}
              x2={x2}
              y2={y2}
              stroke={color}
              strokeWidth={1}
              opacity={0.45}
            />
          ))
        )}
        {[
          [3, 3],
          [15, 3],
          [3, 15],
          [15, 15],
        ].map(([cx, cy], i) => (
          <circle key={i} cx={cx} cy={cy} r={2.4} fill={color} />
        ))}
      </g>
    )}
  </svg>
);

export const StudyOverviewDiagram: React.FC<StudyOverviewDiagramProps> = ({ benchmarks, mazes }) => {
  const { lang } = useExplainer();
  const [task, setTask] = useState<StudyTask>('imagenette');
  const [selected, setSelected] = useState<CellId>('cnn-looped');

  const cells = useMemo<Record<CellId, CellSpec>>(() => {
    if (task === 'imagenette') {
      const mCnnDeep = benchmarks?.models.find((m) => m.id === 'iso_cnn_deep');
      const mCnnLoop = benchmarks?.models.find((m) => m.id === 'iso_cnn_looped_1x8');
      const mVitDeep = benchmarks?.models.find((m) => m.id === 'vit_deep');
      const mVitLoop = benchmarks?.models.find((m) => m.id === 'vit_looped');

      const cnnRatio = mCnnDeep && mCnnLoop ? (mCnnDeep.params / mCnnLoop.params).toFixed(1) : '3.6';
      const vitRatio = mVitDeep && mVitLoop ? (mVitDeep.params / mVitLoop.params).toFixed(1) : '6.2';

      const cnnDeepAcc = mCnnDeep ? `${(mCnnDeep.bestValAcc * 100).toFixed(1)}%` : '84.4%';
      const cnnDeepParams = mCnnDeep ? fmtParams(mCnnDeep.params) : '2.92M';
      const cnnLoopAcc = mCnnLoop ? `${(mCnnLoop.bestValAcc * 100).toFixed(1)}%` : '84.1%';
      const cnnLoopParams = mCnnLoop ? fmtParams(mCnnLoop.params) : '0.81M';
      const vitDeepAcc = mVitDeep ? `${(mVitDeep.bestValAcc * 100).toFixed(1)}%` : '79.5%';
      const vitDeepParams = mVitDeep ? fmtParams(mVitDeep.params) : '3.01M';
      const vitLoopAcc = mVitLoop ? `${(mVitLoop.bestValAcc * 100).toFixed(1)}%` : '77.4%';
      const vitLoopParams = mVitLoop ? fmtParams(mVitLoop.params) : '0.48M';

      return {
        'cnn-unrolled': {
          id: 'cnn-unrolled',
          family: 'cnn',
          regime: 'unrolled',
          title: pick(lang, 'Unrolled 8-Layer CNN', '8-Layer Unrolled CNN'),
          subtitle: pick(lang, '8 distinct ConvNeXt blocks · 5×5 DWConv', 'ConvNeXt block သီးခြား 8 ခု · 5×5 DWConv'),
          accent: PALETTE.deep,
          softBg: 'rgba(71, 85, 105, 0.08)',
          paramsLabel: mCnnDeep ? fmtParams(mCnnDeep.params) : '2.92M',
          metricPrimaryLabel: 'Val Acc',
          metricPrimaryValue: cnnDeepAcc,
          metricSecondary: pick(lang, '8 unique weight sets', 'သီးခြား weight 8 စုံ'),
          summary: pick(
            lang,
            `Eight distinct 5×5 ConvNeXt layers on a 16×16 grid reach ${cnnDeepAcc} validation accuracy with ${cnnDeepParams} parameters.`,
            `16×16 grid ပေါ်က သီးခြား 5×5 ConvNeXt layer 8 ခုဟာ parameter ${cnnDeepParams} နဲ့ validation accuracy ${cnnDeepAcc} ရပါတယ်။`
          ),
          jumps: [
            { href: '#sec-fold', label: pick(lang, '01 Shared Weights', '01 Weight မျှဝေသုံးခြင်း') },
            { href: '#sec-kernel', label: pick(lang, '03 Deep vs. Looped Filters', '03 Filter ထပ်သုံးခြင်း') },
            { href: '#sec-traps', label: pick(lang, '07 Efficiency Frontier', '07 Efficiency နဲ့ Ablations') },
          ],
        },
        'cnn-looped': {
          id: 'cnn-looped',
          family: 'cnn',
          regime: 'looped',
          title: pick(lang, 'Looped 1-Block CNN', '1-Block Looped CNN'),
          subtitle: pick(lang, '1 shared ConvNeXt block × 8 passes · x₀ recall', 'ConvNeXt block 1 ခုတည်း × 8 passes · x₀ recall'),
          accent: PALETTE.cnn,
          softBg: PALETTE.cnnSoft,
          paramsLabel: mCnnLoop ? fmtParams(mCnnLoop.params) : '0.81M',
          metricPrimaryLabel: 'Val Acc',
          metricPrimaryValue: cnnLoopAcc,
          metricSecondary: pick(
            lang,
            `${cnnRatio}× fewer params than unrolled`,
            `unrolled ထက် parameter ${cnnRatio}× ပိုနည်း`
          ),
          summary: pick(
            lang,
            `One shared 5×5 block repeated 8 times reaches ${cnnLoopAcc} validation accuracy with ${cnnLoopParams} parameters (${cnnRatio}× compression).`,
            `5×5 block တစ်ခုတည်းကို 8 passes ထပ်သုံးတဲ့ model ဟာ parameter ${cnnLoopParams} နဲ့ validation accuracy ${cnnLoopAcc} ရပါတယ် (parameter ${cnnRatio}× ပိုနည်းပါတယ်)။`
          ),
          jumps: [
            { href: '#sec-fold', label: pick(lang, '01 Shared Weights', '01 Weight မျှဝေသုံးခြင်း') },
            { href: '#sec-rf', label: pick(lang, '02 Receptive Field', '02 Receptive Field') },
            { href: '#sec-kernel', label: pick(lang, '03 Repeated Filters', '03 Filter ထပ်သုံးခြင်း') },
            { href: '#sec-extrapolation', label: pick(lang, '06 Extrapolation', '06 Depth Extrapolation') },
          ],
        },
        'vit-unrolled': {
          id: 'vit-unrolled',
          family: 'vit',
          regime: 'unrolled',
          title: pick(lang, 'Unrolled 8-Layer ViT', '8-Layer Unrolled ViT'),
          subtitle: pick(lang, '8 distinct attention blocks · 256 patches', 'attention block သီးခြား 8 ခု · 256 patches'),
          accent: PALETTE.deep,
          softBg: 'rgba(71, 85, 105, 0.08)',
          paramsLabel: mVitDeep ? fmtParams(mVitDeep.params) : '3.01M',
          metricPrimaryLabel: 'Val Acc',
          metricPrimaryValue: vitDeepAcc,
          metricSecondary: pick(lang, '8 unique Q/K/V stacks', 'သီးခြား Q/K/V 8 စုံ'),
          summary: pick(
            lang,
            `Eight distinct self-attention blocks over 16×16 patches reach ${vitDeepAcc} validation accuracy with ${vitDeepParams} parameters.`,
            `16×16 patch တွေပေါ်က သီးခြား self-attention block 8 ခုဟာ parameter ${vitDeepParams} နဲ့ validation accuracy ${vitDeepAcc} ရပါတယ်။`
          ),
          jumps: [
            { href: '#sec-fold', label: pick(lang, '01 Shared Weights', '01 Weight မျှဝေသုံးခြင်း') },
            { href: '#sec-traps', label: pick(lang, '07 Efficiency Frontier', '07 Efficiency နဲ့ Ablations') },
          ],
        },
        'vit-looped': {
          id: 'vit-looped',
          family: 'vit',
          regime: 'looped',
          title: pick(lang, 'Looped 1-Block ViT', '1-Block Looped ViT'),
          subtitle: pick(lang, '1 shared attention block × 8 passes · 6 heads', 'attention block 1 ခုတည်း × 8 passes · 6 heads'),
          accent: PALETTE.vit,
          softBg: PALETTE.vitSoft,
          paramsLabel: mVitLoop ? fmtParams(mVitLoop.params) : '0.48M',
          metricPrimaryLabel: 'Val Acc',
          metricPrimaryValue: vitLoopAcc,
          metricSecondary: pick(
            lang,
            `${vitRatio}× fewer params than unrolled`,
            `unrolled ထက် parameter ${vitRatio}× ပိုနည်း`
          ),
          summary: pick(
            lang,
            `One shared 6-head attention block repeated 8 times reaches ${vitLoopAcc} with ${vitLoopParams} parameters (${vitRatio}× compression, 91.9% of weights inside the shared block).`,
            `6-head attention block တစ်ခုတည်းကို 8 passes ထပ်သုံးတဲ့ model ဟာ parameter ${vitLoopParams} နဲ့ ${vitLoopAcc} ရပါတယ် (parameter ${vitRatio}× ချွေတာနိုင်ပြီး weight တွေရဲ့ 91.9% က block တစ်ခုတည်းထဲမှာ ရှိပါတယ်)။`
          ),
          jumps: [
            { href: '#sec-rf', label: pick(lang, '02 Receptive Field', '02 Receptive Field') },
            { href: '#sec-microscope', label: pick(lang, '04 CNN vs. ViT', '04 CNN နဲ့ ViT') },
            { href: '#sec-surgery', label: pick(lang, '05 Live Interventions', '05 လက်တွေ့ ဝင်ရောက်စမ်းခြင်း') },
          ],
        },
      };
    }

    const mzNorm = mazes?.models.find((m) => m.id === 'maze_cnn_normal');
    const mzLoop = mazes?.models.find((m) => m.id === 'maze_cnn_looped');
    const mzVit = mazes?.models.find((m) => m.id === 'maze_vit_looped');

    const norm13 = bestMazeAcc(mazes, 'maze_cnn_normal', '13x13');
    const norm19 = bestMazeAcc(mazes, 'maze_cnn_normal', '19x19');
    const norm25 = bestMazeAcc(mazes, 'maze_cnn_normal', '25x25');

    const loop13 = bestMazeAcc(mazes, 'maze_cnn_looped', '13x13');
    const loop19 = bestMazeAcc(mazes, 'maze_cnn_looped', '19x19');
    const loop25 = bestMazeAcc(mazes, 'maze_cnn_looped', '25x25');

    const vit13 = bestMazeAcc(mazes, 'maze_vit_looped', '13x13');
    const vit19 = bestMazeAcc(mazes, 'maze_vit_looped', '19x19');
    const vit25 = bestMazeAcc(mazes, 'maze_vit_looped', '25x25');

    const mzNormParams = mzNorm ? fmtParams(mzNorm.params) : '2.28M';
    const mzNorm19 = norm19 ? (norm19.acc * 100).toFixed(1) : '68.5';
    const mzNorm25 = norm25 ? (norm25.acc * 100).toFixed(1) : '27.0';
    const mzLoopParams = mzLoop ? fmtParams(mzLoop.params) : '133K';
    const mzLoop19 = loop19 ? (loop19.acc * 100).toFixed(1) : '92.5';
    const mzLoop25 = loop25 ? (loop25.acc * 100).toFixed(1) : '66.5';
    const mzVitParams = mzVit ? fmtParams(mzVit.params) : '52K';
    const mzVit13 = vit13 ? (vit13.acc * 100).toFixed(1) : '2.0';

    return {
      'cnn-unrolled': {
        id: 'cnn-unrolled',
        family: 'cnn',
        regime: 'unrolled',
        title: pick(lang, 'Unrolled 20-Layer Maze CNN', '20-Layer Unrolled Maze CNN'),
        subtitle: pick(lang, 'Fixed 20 distinct 3×3 residual layers', 'သီးခြား 3×3 residual layer 20 ခု (အသေ)'),
        accent: PALETTE.deep,
        softBg: 'rgba(71, 85, 105, 0.08)',
        paramsLabel: mzNormParams,
        metricPrimaryLabel: '13→19→25',
        metricPrimaryValue: `${norm13 ? (norm13.acc * 100).toFixed(0) : '100'}% → ${norm19 ? (norm19.acc * 100).toFixed(1) : '68.5'}% → ${norm25 ? (norm25.acc * 100).toFixed(0) : '27'}%`,
        metricSecondary: pick(lang, 'Fixed at 20 layers', 'layer 20 ခုနဲ့ ကန့်သတ်ထား'),
        summary: pick(
          lang,
          `The 20-layer unrolled CNN (${mzNormParams} params) solves 13×13 mazes at 100%, then drops to ${mzNorm19}% on 19×19 and ${mzNorm25}% on 25×25 because depth is fixed.`,
          `20-layer unrolled CNN (${mzNormParams} params) ဟာ 13×13 maze တွေကို 100% ဖြေရှင်းနိုင်ပေမဲ့ layer အရေအတွက် အသေဖြစ်နေလို့ 19×19 မှာ ${mzNorm19}% နဲ့ 25×25 မှာ ${mzNorm25}% အထိ ကျဆင်းသွားပါတယ်။`
        ),
        jumps: [{ href: '#sec-mazes', label: pick(lang, '08 2D Maze Solver', '08 2D Maze ဖြေရှင်းခြင်း') }],
      },
      'cnn-looped': {
        id: 'cnn-looped',
        family: 'cnn',
        regime: 'looped',
        title: pick(lang, 'Looped Recall Maze CNN', 'Looped Recall Maze CNN'),
        subtitle: pick(lang, '1 shared 3×3 block × T passes (trained to 20)', 'မျှဝေသုံး 3×3 block 1 ခု × T passes (20 အထိ လေ့ကျင့်)'),
        accent: PALETTE.cnn,
        softBg: PALETTE.cnnSoft,
        paramsLabel: mzLoopParams,
        metricPrimaryLabel: '13→19→25',
        metricPrimaryValue: `${loop13 ? (loop13.acc * 100).toFixed(0) : '100'}% → ${loop19 ? (loop19.acc * 100).toFixed(1) : '92.5'}% → ${loop25 ? (loop25.acc * 100).toFixed(1) : '66.5'}%`,
        metricSecondary: pick(lang, '17× fewer params, variable T', 'parameter 17× ပိုနည်း၊ T ပြောင်းနိုင်'),
        summary: pick(
          lang,
          `The single-block looped CNN (${mzLoopParams} params) allocates extra passes at test time (T = 40 on 19×19, T = 80 on 25×25) to reach ${mzLoop19}% on 19×19 and ${mzLoop25}% on 25×25.`,
          `block တစ်ခုတည်းပါတဲ့ looped CNN (${mzLoopParams} params) ဟာ စမ်းသပ်ချိန်မှာ pass အရေအတွက် ထပ်တိုးပြီး (19×19 အတွက် T = 40၊ 25×25 အတွက် T = 80) 19×19 မှာ ${mzLoop19}% နဲ့ 25×25 မှာ ${mzLoop25}% ရပါတယ်။`
        ),
        jumps: [{ href: '#sec-mazes', label: pick(lang, '08 2D Maze Solver', '08 2D Maze ဖြေရှင်းခြင်း') }],
      },
      'vit-unrolled': {
        id: 'vit-unrolled',
        family: 'vit',
        regime: 'unrolled',
        title: pick(lang, 'Unrolled Maze ViT', 'Unrolled Maze ViT'),
        subtitle: pick(lang, 'Not evaluated on variable-size mazes', 'အရွယ်အစားပြောင်း maze တွေမှာ စမ်းမထားပါ'),
        accent: PALETTE.inkMuted,
        softBg: PALETTE.surfaceSubtle,
        paramsLabel: 'n/a',
        metricPrimaryLabel: pick(lang, 'Status', 'အခြေအနေ'),
        metricPrimaryValue: pick(lang, 'Omitted', 'ချန်လှပ်ထား'),
        metricSecondary: pick(lang, 'Fixed token sequence length', 'token အရေအတွက် အသေ'),
        summary: pick(
          lang,
          'An unrolled ViT is fixed in both depth and token grid size. Section 08 tests the looped ViT directly against both local CNNs across 9×9 through 31×31 mazes.',
          'unrolled ViT ဟာ depth ရော token grid အရွယ်အစားပါ အသေဖြစ်နေပါတယ်။ အခန်း 08 မှာ 9×9 ကနေ 31×31 အထိ maze တွေပေါ် looped ViT ကို CNN နှစ်မျိုးနဲ့ တိုက်ရိုက် နှိုင်းယှဉ်ထားပါတယ်။'
        ),
        jumps: [
          { href: '#sec-mazes', label: pick(lang, '08 2D Maze Solver', '08 2D Maze ဖြေရှင်းခြင်း') },
          { href: '#sec-rf', label: pick(lang, '02 Receptive Field', '02 Receptive Field') },
        ],
        notEvaluated: true,
      },
      'vit-looped': {
        id: 'vit-looped',
        family: 'vit',
        regime: 'looped',
        title: pick(lang, 'Looped Maze ViT', 'Looped Maze ViT'),
        subtitle: pick(lang, '1 shared attention block × T passes', 'မျှဝေသုံး attention block 1 ခု × T passes'),
        accent: PALETTE.vit,
        softBg: PALETTE.vitSoft,
        paramsLabel: mzVitParams,
        metricPrimaryLabel: '13→19→25',
        metricPrimaryValue: `${vit13 ? (vit13.acc * 100).toFixed(1) : '2.0'}% → ${vit19 ? (vit19.acc * 100).toFixed(1) : '0.0'}% → ${vit25 ? (vit25.acc * 100).toFixed(1) : '0.0'}%`,
        metricSecondary: pick(lang, '0.0% on larger grids', 'ပိုကြီးတဲ့ grid တွေမှာ 0.0%'),
        summary: pick(
          lang,
          `The looped ViT (${mzVitParams} params) reaches ${mzVit13}% exact path accuracy on 13×13 and 0.0% on 19×19 and 25×25 when token count changes.`,
          `looped ViT (${mzVitParams} params) ဟာ 13×13 မှာ လမ်းကြောင်းတိကျမှု ${mzVit13}% ပဲ ရပြီး token အရေအတွက် ပြောင်းသွားတဲ့ 19×19 နဲ့ 25×25 မှာ 0.0% ဖြစ်သွားပါတယ်။`
        ),
        jumps: [{ href: '#sec-mazes', label: pick(lang, '08 2D Maze Solver', '08 2D Maze ဖြေရှင်းခြင်း') }],
      },
    };
  }, [task, benchmarks, mazes, lang]);

  const activeCell = cells[selected];

  const renderCell = (cell: CellSpec) => {
    const isSel = selected === cell.id;
    return (
      <button
        key={cell.id}
        type="button"
        onClick={() => setSelected(cell.id)}
        aria-pressed={isSel}
        style={{
          textAlign: 'left',
          width: '100%',
          padding: '12px 14px',
          borderRadius: 6,
          border: `1.5px solid ${isSel ? cell.accent : PALETTE.border}`,
          background: isSel ? cell.softBg : PALETTE.surface,
          cursor: 'pointer',
          transition: 'border-color 0.14s, background 0.14s',
          display: 'flex',
          flexDirection: 'column',
          gap: 8,
          opacity: cell.notEvaluated && !isSel ? 0.78 : 1,
        }}
      >
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', gap: 10 }}>
          <div style={{ minWidth: 0 }}>
            <div style={{ fontSize: 13.4, fontWeight: 600, color: isSel ? cell.accent : PALETTE.ink }}>
              {cell.title}
            </div>
            <div style={{ fontSize: 11.4, color: PALETTE.inkMuted, marginTop: 2 }}>{cell.subtitle}</div>
          </div>
          <MatrixMiniIcon family={cell.family} regime={cell.regime} color={cell.accent} />
        </div>

        <div
          style={{
            display: 'flex',
            justifyContent: 'space-between',
            alignItems: 'baseline',
            flexWrap: 'wrap',
            gap: '4px 12px',
            paddingTop: 8,
            borderTop: `1px solid ${PALETTE.border}`,
            fontFamily: 'var(--font-mono)',
            fontVariantNumeric: 'tabular-nums',
          }}
        >
          <span style={{ fontSize: 11.2, color: PALETTE.inkSecondary }}>
            Params: <strong style={{ color: PALETTE.ink }}>{cell.paramsLabel}</strong>
          </span>
          <span style={{ fontSize: 12.2, fontWeight: 600, color: cell.accent }}>
            {cell.metricPrimaryLabel}: {cell.metricPrimaryValue}
          </span>
        </div>

        <div style={{ fontSize: 11, color: PALETTE.inkMuted }}>{cell.metricSecondary}</div>
      </button>
    );
  };

  return (
    <EditorialStage
      id="fig-study-overview"
      label={pick(lang, 'Study Matrix', 'လေ့လာမှု ဇယား')}
      title={pick(lang, '2×2 Architecture Grid Across Two Benchmarks', 'Benchmark နှစ်ခုပေါ်က 2×2 Architecture ဇယား')}
      controls={
        <div className="seg-group" role="tablist" aria-label={pick(lang, 'Benchmark selector', 'Benchmark ရွေးချယ်ရန်')}>
          <button
            type="button"
            role="tab"
            aria-selected={task === 'imagenette'}
            className={`seg-btn ${task === 'imagenette' ? 'active' : ''}`}
            onClick={() => setTask('imagenette')}
          >
            Imagenette 128×128
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={task === 'mazes'}
            className={`seg-btn ${task === 'mazes' ? 'active' : ''}`}
            onClick={() => setTask('mazes')}
          >
            {pick(lang, '2D Mazes (13×13 → 25×25)', '2D Maze တွေ (13×13 → 25×25)')}
          </button>
        </div>
      }
      caption={pick(
        lang,
        'Select any cell to inspect its checkpoint parameter count, measured validation accuracy, and direct section links. Both tasks pair local convolutions against global self-attention across unrolled and weight-tied depth.',
        'အကွက်တစ်ခုချင်းကို နှိပ်ပြီး parameter အရေအတွက်၊ တိုင်းတာထားတဲ့ validation accuracy နဲ့ သက်ဆိုင်ရာ အခန်းလင့်ခ်တွေကို ကြည့်နိုင်ပါတယ်။ စမ်းသပ်ချက် နှစ်ခုလုံးမှာ local convolution နဲ့ global self-attention ကို unrolled နဲ့ weight-tied depth နှစ်မျိုးလုံးနဲ့ နှိုင်းယှဉ်ထားပါတယ်။'
      )}
    >
      {/* Column Legend Strip */}
      <div
        className="grid-2"
        style={{
          gap: '8px 24px',
          marginBottom: 10,
          paddingBottom: 6,
          borderBottom: `1px solid ${PALETTE.border}`,
          fontFamily: lang === 'my' ? 'var(--font-my)' : 'var(--font-mono)',
          fontSize: 10.2,
          fontWeight: 600,
          textTransform: lang === 'my' ? 'none' : 'uppercase',
          letterSpacing: lang === 'my' ? 0 : '0.07em',
          color: PALETTE.inkMuted,
        }}
      >
        <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
          <Layers size={12} color={PALETTE.deep} />
          <span>
            {task === 'imagenette'
              ? pick(lang, 'Column A: Unrolled 8-Layer Stack', 'ကော်လံ A: 8-Layer Unrolled Stack')
              : pick(lang, 'Column A: Unrolled 20-Layer Stack', 'ကော်လံ A: 20-Layer Unrolled Stack')}
          </span>
        </div>
        <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
          <RefreshCw size={12} color={PALETTE.cnn} />
          <span>{pick(lang, 'Column B: Looped 1-Block (Shared Weights)', 'ကော်လံ B: 1-Block Looped (Weight မျှဝေသုံး)')}</span>
        </div>
      </div>

      {/* Row 1: Local CNN */}
      <div style={{ marginBottom: 14 }}>
        <div
          style={{
            display: 'flex',
            alignItems: 'center',
            gap: 6,
            fontFamily: lang === 'my' ? 'var(--font-my)' : 'var(--font-mono)',
            fontSize: 10.4,
            fontWeight: 600,
            color: PALETTE.cnn,
            textTransform: lang === 'my' ? 'none' : 'uppercase',
            letterSpacing: lang === 'my' ? 0 : '0.06em',
            marginBottom: 6,
          }}
        >
          <span className="legend-dot" style={{ background: PALETTE.cnn, marginRight: 0 }} />
          <span>
            {task === 'imagenette'
              ? pick(lang, 'Row 1 · Local CNN (5×5 Depthwise)', 'အတန်း 1 · Local CNN (5×5 Depthwise)')
              : pick(lang, 'Row 1 · Local CNN (3×3 Residual)', 'အတန်း 1 · Local CNN (3×3 Residual)')}
          </span>
        </div>
        <div className="grid-2" style={{ gap: 14 }}>
          {renderCell(cells['cnn-unrolled'])}
          {renderCell(cells['cnn-looped'])}
        </div>
      </div>

      {/* Row 2: Global ViT */}
      <div>
        <div
          style={{
            display: 'flex',
            alignItems: 'center',
            gap: 6,
            fontFamily: lang === 'my' ? 'var(--font-my)' : 'var(--font-mono)',
            fontSize: 10.4,
            fontWeight: 600,
            color: PALETTE.vit,
            textTransform: lang === 'my' ? 'none' : 'uppercase',
            letterSpacing: lang === 'my' ? 0 : '0.06em',
            marginBottom: 6,
          }}
        >
          <span className="legend-dot" style={{ background: PALETTE.vit, marginRight: 0 }} />
          <span>{pick(lang, 'Row 2 · Global ViT (Self-Attention)', 'အတန်း 2 · Global ViT (Self-Attention)')}</span>
        </div>
        <div className="grid-2" style={{ gap: 14 }}>
          {renderCell(cells['vit-unrolled'])}
          {renderCell(cells['vit-looped'])}
        </div>
      </div>

      <LiveTakeaway tone={activeCell.family === 'vit' ? 'terracotta' : 'blue'}>
        <span>{activeCell.summary}</span>
        <span style={{ display: 'inline-flex', flexWrap: 'wrap', gap: 6, marginTop: 6, width: '100%' }}>
          {activeCell.jumps.map((j) => (
            <a
              key={j.href}
              href={j.href}
              style={{
                display: 'inline-flex',
                alignItems: 'center',
                gap: 4,
                padding: '2px 8px',
                borderRadius: 4,
                border: `1px solid ${PALETTE.borderStrong}`,
                background: PALETTE.surface,
                fontFamily: 'var(--font-mono)',
                fontSize: 10.6,
                color: PALETTE.ink,
                textDecoration: 'none',
              }}
            >
              <ArrowDownRight size={11} color={activeCell.accent} />
              {j.label}
            </a>
          ))}
        </span>
      </LiveTakeaway>
    </EditorialStage>
  );
};

type ShapeMode = 'forward' | 'feedback' | 'stage-loop';

export const TensorShapeLoopVisual: React.FC = () => {
  const { lang } = useExplainer();
  const [mode, setMode] = useState<ShapeMode>('feedback');

  return (
    <EditorialStage
      id="fig-tensor-shape"
      label={pick(lang, 'Tensor Geometry', 'Tensor ပုံသဏ္ဌာန်')}
      title={pick(
        lang,
        'Isotropic 16×16×192 vs. Pyramidal 32→16→8 Feedback Paths',
        'Isotropic 16×16×192 နဲ့ Pyramidal 32→16→8 ပြန်ပတ်လမ်းကြောင်းများ'
      )}
      controls={
        <div className="ctrl-row">
          <button
            type="button"
            className={`chip-btn ${mode === 'forward' ? 'active' : ''}`}
            onClick={() => setMode('forward')}
          >
            {pick(lang, 'Forward pass', 'Forward pass (တစ်ဆင့်ချင်း)')}
          </button>
          <button
            type="button"
            className={`chip-btn ${mode === 'feedback' ? 'primary' : ''}`}
            onClick={() => setMode('feedback')}
          >
            <RefreshCw size={11} /> {pick(lang, 'Feed output back into input', 'Output ကို ပြန်သွင်း')}
          </button>
          <button
            type="button"
            className={`chip-btn ${mode === 'stage-loop' ? 'recall-active' : ''}`}
            onClick={() => setMode('stage-loop')}
          >
            {pick(lang, 'Loop inside each stage', 'Stage အလိုက် loop ပတ်')}
          </button>
        </div>
      }
      caption={pick(
        lang,
        'A single shared block can only consume its own output when spatial height, spatial width, and channel count stay unchanged. Pyramidal networks must either project shapes back or loop separately within each resolution stage.',
        'Shared block တစ်ခုတည်းက သူ့ output ကို ပြန်လက်ခံဖို့ အမြင့်၊ အကျယ် နဲ့ channel အရေအတွက် မပြောင်းဘဲ တူညီနေရပါတယ်။ Pyramidal network တွေကတော့ shape ပြန်ပြောင်းတာ ဒါမှမဟုတ် resolution stage တစ်ခုချင်းအလိုက် သီးခြား loop ပတ်တာ လုပ်ရပါတယ်။'
      )}
    >
      <div className="grid-2" style={{ gap: 20, alignItems: 'start' }}>
        {/* Left: Isotropic 16x16x192 */}
        <div>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 8, gap: 8 }}>
            <strong style={{ fontSize: 13.2, color: PALETTE.cnn }}>
              {pick(lang, 'Isotropic Grid (16×16×192)', 'Isotropic Grid (16×16×192)')}
            </strong>
            <span
              style={{
                display: 'inline-flex',
                alignItems: 'center',
                gap: 4,
                fontFamily: 'var(--font-mono)',
                fontSize: 10.6,
                fontWeight: 600,
                color: mode === 'forward' ? PALETTE.inkMuted : PALETTE.recall,
              }}
            >
              {mode !== 'forward' && <Check size={12} />}
              {mode === 'forward'
                ? pick(lang, 'constant shape', 'shape မပြောင်း')
                : mode === 'feedback'
                  ? pick(lang, 'Shapes match: loop valid', 'shape တူ: loop ပတ်လို့ရ')
                  : pick(lang, 'Single stage (1 block × 8)', 'stage 1 ခုတည်း (1 block × 8)')}
            </span>
          </div>

          <svg
            viewBox="0 0 420 222"
            style={{
              width: '100%',
              height: 'auto',
              display: 'block',
              background: PALETTE.paperTop,
              border: `1px solid ${mode === 'feedback' ? PALETTE.cnn : PALETTE.border}`,
              borderRadius: 6,
            }}
            role="img"
            aria-label={pick(
              lang,
              'Isotropic 16 by 16 by 192 tensor shape diagram',
              'Isotropic 16×16×192 tensor shape ပုံ'
            )}
          >
            <defs>
              <marker id="iso-arrow-ink" markerWidth="7" markerHeight="7" refX="6" refY="3.5" orient="auto">
                <polygon points="0 0, 7 3.5, 0 7" fill={PALETTE.inkSecondary} />
              </marker>
              <marker id="iso-arrow-ok" markerWidth="7" markerHeight="7" refX="6" refY="3.5" orient="auto">
                <polygon points="0 0, 7 3.5, 0 7" fill={PALETTE.recall} />
              </marker>
            </defs>

            {/* Input Tensor Slab (16x16x192) */}
            <g transform="translate(24, 82)">
              <rect x={8} y={-6} width={60} height={60} rx={4} fill="#dbeafe" stroke={PALETTE.cnn} strokeWidth={1.1} />
              <rect x={4} y={-3} width={60} height={60} rx={4} fill="#eff6ff" stroke={PALETTE.cnn} strokeWidth={1.1} />
              <rect x={0} y={0} width={60} height={60} rx={4} fill="#ffffff" stroke={PALETTE.cnn} strokeWidth={1.8} />
              {[15, 30, 45].map((p) => (
                <g key={p}>
                  <line x1={p} y1={0} x2={p} y2={60} stroke={PALETTE.border} strokeWidth={0.8} />
                  <line x1={0} y1={p} x2={60} y2={p} stroke={PALETTE.border} strokeWidth={0.8} />
                </g>
              ))}
              <text x={30} y={-13} textAnchor="middle" fontSize={10.5} fontWeight={600} fill={PALETTE.ink}>
                Input hₜ₋₁
              </text>
              <text x={30} y={76} textAnchor="middle" fontFamily="var(--font-mono)" fontSize={10.2} fontWeight={600} fill={PALETTE.cnn}>
                16×16×192
              </text>
            </g>

            {/* Arrow: Input -> Block */}
            <line x1={96} y1={112} x2={140} y2={112} stroke={PALETTE.inkSecondary} strokeWidth={1.8} markerEnd="url(#iso-arrow-ink)" />

            {/* Shared Block */}
            <g transform="translate(148, 76)">
              <rect
                x={0}
                y={0}
                width={122}
                height={72}
                rx={7}
                fill="#ffffff"
                stroke={PALETTE.cnn}
                strokeWidth={2}
              />
              <text x={61} y={28} textAnchor="middle" fontSize={12} fontWeight={700} fill={PALETTE.cnn}>
                Shared Block f_θ
              </text>
              <text x={61} y={46} textAnchor="middle" fontFamily="var(--font-mono)" fontSize={9.6} fill={PALETTE.inkSecondary}>
                5×5 DWConv + MLP
              </text>
              <text x={61} y={60} textAnchor="middle" fontFamily="var(--font-mono)" fontSize={9.2} fill={PALETTE.inkMuted}>
                in: 192 → out: 192
              </text>
            </g>

            {/* Arrow: Block -> Output */}
            <line x1={270} y1={112} x2={316} y2={112} stroke={PALETTE.inkSecondary} strokeWidth={1.8} markerEnd="url(#iso-arrow-ink)" />

            {/* Output Tensor Slab (16x16x192) */}
            <g transform="translate(326, 82)">
              <rect x={8} y={-6} width={60} height={60} rx={4} fill="#dcfce7" stroke={PALETTE.recall} strokeWidth={1.1} />
              <rect x={4} y={-3} width={60} height={60} rx={4} fill="#f0fdf4" stroke={PALETTE.recall} strokeWidth={1.1} />
              <rect
                x={0}
                y={0}
                width={60}
                height={60}
                rx={4}
                fill="#ffffff"
                stroke={mode === 'forward' ? PALETTE.cnn : PALETTE.recall}
                strokeWidth={1.8}
              />
              {[15, 30, 45].map((p) => (
                <g key={p}>
                  <line x1={p} y1={0} x2={p} y2={60} stroke={PALETTE.border} strokeWidth={0.8} />
                  <line x1={0} y1={p} x2={60} y2={p} stroke={PALETTE.border} strokeWidth={0.8} />
                </g>
              ))}
              <text x={30} y={-13} textAnchor="middle" fontSize={10.5} fontWeight={600} fill={PALETTE.ink}>
                Output hₜ
              </text>
              <text
                x={30}
                y={76}
                textAnchor="middle"
                fontFamily="var(--font-mono)"
                fontSize={10.2}
                fontWeight={600}
                fill={mode === 'forward' ? PALETTE.cnn : PALETTE.recall}
              >
                16×16×192
              </text>
            </g>

            {/* Valid Feedback Arc */}
            {mode !== 'forward' && (
              <g>
                <path
                  d="M 356 66 C 356 20, 58 20, 58 62"
                  fill="none"
                  stroke={PALETTE.recall}
                  strokeWidth={2.3}
                  strokeDasharray="6 4"
                  markerEnd="url(#iso-arrow-ok)"
                >
                  <animate attributeName="stroke-dashoffset" from="20" to="0" dur="1.1s" repeatCount="indefinite" />
                </path>
                <rect x={126} y={14} width={166} height={22} rx={11} fill="#ffffff" stroke={PALETTE.recall} strokeWidth={1.4} />
                <text x={209} y={29} textAnchor="middle" fontFamily="var(--font-mono)" fontSize={10} fontWeight={600} fill={PALETTE.recall}>
                  16×16×192 → 16×16×192 ✓
                </text>
              </g>
            )}

            {/* Footer readout inside SVG */}
            <text
              x={210}
              y={204}
              textAnchor="middle"
              fontFamily={lang === 'my' ? 'var(--font-my)' : 'var(--font-mono)'}
              fontSize={lang === 'my' ? 9.6 : 10.2}
              fill={PALETTE.inkSecondary}
            >
              {mode === 'forward'
                ? pick(
                    lang,
                    'Uniform 16×16 spatial grid throughout the network',
                    'network တစ်လျှောက် 16×16 grid တစ်မျိုးတည်း ဖြစ်နေတယ်'
                  )
                : pick(
                    lang,
                    'Same shape at every pass: 1 shared block runs 8 times (0.81M params)',
                    'shape တူလို့ 1 block × 8 passes လည်နိုင်တယ် (0.81M)'
                  )}
            </text>
          </svg>
        </div>

        {/* Right: Pyramidal 32 -> 16 -> 8 */}
        <div className="panel-rule-left">
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 8, gap: 8 }}>
            <strong style={{ fontSize: 13.2, color: mode === 'feedback' ? PALETTE.danger : PALETTE.recall }}>
              Pyramidal ResNet (32→16→8)
            </strong>
            <span
              style={{
                display: 'inline-flex',
                alignItems: 'center',
                gap: 4,
                fontFamily: 'var(--font-mono)',
                fontSize: 10.6,
                fontWeight: 600,
                color: mode === 'feedback' ? PALETTE.danger : mode === 'stage-loop' ? PALETTE.recall : PALETTE.inkMuted,
              }}
            >
              {mode === 'feedback' && <X size={12} />}
              {mode === 'stage-loop' && <Check size={12} />}
              {mode === 'forward'
                ? pick(lang, '3 resolution stages', 'resolution stage 3 ခု')
                : mode === 'feedback'
                  ? pick(lang, 'Mismatch: 8×8 ≠ 32×32', 'မတူပါ: 8×8 ≠ 32×32')
                  : pick(lang, '3 stage loops (×4 each)', 'stage 3 ခု (တစ်ခုချင်း ×4)')}
            </span>
          </div>

          <svg
            viewBox="0 0 420 222"
            style={{
              width: '100%',
              height: 'auto',
              display: 'block',
              background: PALETTE.paperTop,
              border: `1px solid ${mode === 'feedback' ? PALETTE.danger : mode === 'stage-loop' ? PALETTE.recall : PALETTE.border}`,
              borderRadius: 6,
            }}
            role="img"
            aria-label={pick(
              lang,
              'Pyramidal 32 to 16 to 8 tensor shape diagram',
              'Pyramidal 32→16→8 tensor shape ပုံ'
            )}
          >
            <defs>
              <marker id="pyr-arrow-ink" markerWidth="7" markerHeight="7" refX="6" refY="3.5" orient="auto">
                <polygon points="0 0, 7 3.5, 0 7" fill={PALETTE.inkSecondary} />
              </marker>
              <marker id="pyr-arrow-ok" markerWidth="6" markerHeight="6" refX="5" refY="3" orient="auto">
                <polygon points="0 0, 6 3, 0 6" fill={PALETTE.recall} />
              </marker>
              <marker id="pyr-arrow-bad" markerWidth="7" markerHeight="7" refX="6" refY="3.5" orient="auto">
                <polygon points="0 0, 7 3.5, 0 7" fill={PALETTE.danger} />
              </marker>
            </defs>

            {/* Stage 1: 32x32x64 */}
            <g transform="translate(22, 74)">
              <rect
                x={0}
                y={0}
                width={76}
                height={76}
                rx={4}
                fill="#ffffff"
                stroke={mode === 'feedback' ? PALETTE.danger : PALETTE.recall}
                strokeWidth={mode === 'feedback' ? 2 : 1.7}
              />
              {[19, 38, 57].map((p) => (
                <g key={p}>
                  <line x1={p} y1={0} x2={p} y2={76} stroke={PALETTE.border} strokeWidth={0.8} />
                  <line x1={0} y1={p} x2={76} y2={p} stroke={PALETTE.border} strokeWidth={0.8} />
                </g>
              ))}
              <text x={38} y={-8} textAnchor="middle" fontSize={10.2} fontWeight={600} fill={PALETTE.ink}>
                Stage 1
              </text>
              <text x={38} y={92} textAnchor="middle" fontFamily="var(--font-mono)" fontSize={10} fontWeight={600} fill={mode === 'feedback' ? PALETTE.danger : PALETTE.inkSecondary}>
                32×32×64
              </text>
            </g>

            {/* Stride 2 arrow 1 -> 2 */}
            <line x1={104} y1={112} x2={158} y2={112} stroke={PALETTE.inkSecondary} strokeWidth={1.6} markerEnd="url(#pyr-arrow-ink)" />
            <text x={131} y={104} textAnchor="middle" fontFamily="var(--font-mono)" fontSize={9} fill={PALETTE.inkMuted}>
              stride 2
            </text>

            {/* Stage 2: 16x16x128 */}
            <g transform="translate(168, 88)">
              <rect x={6} y={-4} width={52} height={52} rx={4} fill="#eef7f1" stroke={PALETTE.recall} strokeWidth={1} />
              <rect x={0} y={0} width={52} height={52} rx={4} fill="#ffffff" stroke={PALETTE.recall} strokeWidth={1.7} />
              {[17, 34].map((p) => (
                <g key={p}>
                  <line x1={p} y1={0} x2={p} y2={52} stroke={PALETTE.border} strokeWidth={0.8} />
                  <line x1={0} y1={p} x2={52} y2={p} stroke={PALETTE.border} strokeWidth={0.8} />
                </g>
              ))}
              <text x={26} y={-10} textAnchor="middle" fontSize={10.2} fontWeight={600} fill={PALETTE.ink}>
                Stage 2
              </text>
              <text x={26} y={78} textAnchor="middle" fontFamily="var(--font-mono)" fontSize={10} fontWeight={600} fill={PALETTE.inkSecondary}>
                16×16×128
              </text>
            </g>

            {/* Stride 2 arrow 2 -> 3 */}
            <line x1={232} y1={112} x2={292} y2={112} stroke={PALETTE.inkSecondary} strokeWidth={1.6} markerEnd="url(#pyr-arrow-ink)" />
            <text x={262} y={104} textAnchor="middle" fontFamily="var(--font-mono)" fontSize={9} fill={PALETTE.inkMuted}>
              stride 2
            </text>

            {/* Stage 3: 8x8x256 */}
            <g transform="translate(304, 96)">
              <rect x={12} y={-8} width={36} height={36} rx={3} fill="#dcfce7" stroke={mode === 'feedback' ? PALETTE.danger : PALETTE.recall} strokeWidth={1} />
              <rect x={6} y={-4} width={36} height={36} rx={3} fill="#f0fdf4" stroke={mode === 'feedback' ? PALETTE.danger : PALETTE.recall} strokeWidth={1} />
              <rect
                x={0}
                y={0}
                width={36}
                height={36}
                rx={3}
                fill="#ffffff"
                stroke={mode === 'feedback' ? PALETTE.danger : PALETTE.recall}
                strokeWidth={mode === 'feedback' ? 2 : 1.7}
              />
              <line x1={18} y1={0} x2={18} y2={36} stroke={PALETTE.border} strokeWidth={0.8} />
              <line x1={0} y1={18} x2={36} y2={18} stroke={PALETTE.border} strokeWidth={0.8} />
              <text x={22} y={-14} textAnchor="middle" fontSize={10.2} fontWeight={600} fill={PALETTE.ink}>
                Stage 3
              </text>
              <text x={22} y={70} textAnchor="middle" fontFamily="var(--font-mono)" fontSize={10} fontWeight={600} fill={mode === 'feedback' ? PALETTE.danger : PALETTE.inkSecondary}>
                8×8×256
              </text>
            </g>

            {/* Invalid global feedback path */}
            {mode === 'feedback' && (
              <g>
                <path
                  d="M 326 78 C 326 18, 60 18, 60 58"
                  fill="none"
                  stroke={PALETTE.danger}
                  strokeWidth={2.2}
                  strokeDasharray="5 4"
                  markerEnd="url(#pyr-arrow-bad)"
                />
                <rect x={118} y={13} width={182} height={24} rx={12} fill="#fef2f2" stroke={PALETTE.danger} strokeWidth={1.5} />
                <text x={209} y={29} textAnchor="middle" fontFamily="var(--font-mono)" fontSize={10.2} fontWeight={700} fill={PALETTE.danger}>
                  8×8×256 ≠ 32×32×64 ✕
                </text>
              </g>
            )}

            {/* Per-stage local loops (4 passes inside each stage) */}
            {mode === 'stage-loop' && (
              <g>
                {[
                  { cx: 60, topY: 56, label: '×4' },
                  { cx: 194, topY: 66, label: '×4' },
                  { cx: 326, topY: 70, label: '×4' },
                ].map((s, idx) => (
                  <g key={idx}>
                    <path
                      d={`M ${s.cx + 16} ${s.topY} C ${s.cx + 28} ${s.topY - 34}, ${s.cx - 28} ${s.topY - 34}, ${s.cx - 16} ${s.topY}`}
                      fill="none"
                      stroke={PALETTE.recall}
                      strokeWidth={2}
                      strokeDasharray="4 3"
                      markerEnd="url(#pyr-arrow-ok)"
                    >
                      <animate attributeName="stroke-dashoffset" from="14" to="0" dur="1s" repeatCount="indefinite" />
                    </path>
                    <rect x={s.cx - 14} y={s.topY - 38} width={28} height={16} rx={8} fill="#ffffff" stroke={PALETTE.recall} strokeWidth={1.2} />
                    <text x={s.cx} y={s.topY - 26.5} textAnchor="middle" fontFamily="var(--font-mono)" fontSize={9.6} fontWeight={700} fill={PALETTE.recall}>
                      {s.label}
                    </text>
                  </g>
                ))}
              </g>
            )}

            <text
              x={210}
              y={204}
              textAnchor="middle"
              fontFamily={lang === 'my' ? 'var(--font-my)' : 'var(--font-mono)'}
              fontSize={lang === 'my' ? 9.6 : 10.2}
              fill={mode === 'feedback' ? PALETTE.danger : PALETTE.inkSecondary}
            >
              {mode === 'forward'
                ? pick(
                    lang,
                    'Spatial grid shrinks (32→16→8) while channels double (64→128→256)',
                    '32→16→8 သေးသွားပြီး channel 64→128→256 တိုးတယ်'
                  )
                : mode === 'feedback'
                  ? pick(
                      lang,
                      'Global feedback fails: Stage 3 (8×8×256) cannot feed Stage 1 (32×32×64)',
                      'မရ: 8×8×256 ကို 32×32×64 ထဲ မသွင်းနိုင်ဘူး'
                    )
                  : pick(
                      lang,
                      'Per-stage looped ResNet: 3 separate blocks × 4 passes (2.10M params, 80.0%)',
                      'stage အလိုက် block 3 ခု × 4 passes (2.10M, 80.0%)'
                    )}
            </text>
          </svg>
        </div>
      </div>

      <LiveTakeaway tone={mode === 'feedback' ? 'danger' : mode === 'stage-loop' ? 'viridian' : 'blue'}>
        {mode === 'forward' ? (
          pick(
            lang,
            <>
              Isotropic models keep a fixed <strong>16×16×192</strong> tensor throughout the trunk, whereas pyramidal ResNets halve height and width twice (<strong>32→16→8</strong>) while doubling channels from 64 to 256. Click <strong>Feed output back into input</strong> to test whole-network weight tying.
            </>,
            <>
              Isotropic model တွေဟာ network တစ်လျှောက် <strong>16×16×192</strong> shape အတိုင်း ထားပါတယ်။ Pyramidal ResNet ကတော့ အမြင့်နဲ့ အကျယ်ကို နှစ်ခါထက်ဝက်လျှော့ပြီး (<strong>32→16→8</strong>) channel တွေကို 64 ကနေ 256 အထိ နှစ်ဆတိုးသွားပါတယ်။ Whole-network weight tying စမ်းကြည့်ဖို့ <strong>Output ကို ပြန်သွင်း</strong> ကို နှိပ်ကြည့်ပါ။
            </>
          )
        ) : mode === 'feedback' ? (
          pick(
            lang,
            <>
              Feeding the final output straight back to the first block works on the <strong>isotropic 16×16×192</strong> grid (1 shared block, <strong>0.81M</strong> params, <strong>84.1%</strong> val acc). On a pyramidal ResNet, Stage 3 (<strong>8×8×256</strong>) conflicts with Stage 1 (<strong>32×32×64</strong>) in both spatial resolution and channel count.
            </>,
            <>
              နောက်ဆုံး output ကို ပထမဆုံး block ထဲ တိုက်ရိုက် ပြန်သွင်းတာဟာ <strong>isotropic 16×16×192</strong> grid ပေါ်မှာ အလုပ်ဖြစ်ပါတယ် (1 shared block၊ <strong>0.81M</strong> params၊ <strong>84.1%</strong> val acc)။ Pyramidal ResNet မှာတော့ Stage 3 (<strong>8×8×256</strong>) နဲ့ Stage 1 (<strong>32×32×64</strong>) ဟာ resolution ရော channel အရေအတွက်ပါ မတူညီပါဘူး။
            </>
          )
        ) : (
          pick(
            lang,
            <>
              Looping <strong>4 times inside each resolution stage</strong> avoids the shape mismatch, since each stage repeats a block at its own fixed resolution (32×32, 16×16, or 8×8). That still requires three separate weight blocks (<strong>2.10M</strong> params, <strong>80.0%</strong> val acc); toggle <strong>Add Pyramidal ResNet</strong> in Figure 2 below to compare its receptive field growth.
            </>,
            <>
              <strong>Resolution stage တစ်ခုချင်းအတွင်း 4 ကြိမ် loop ပတ်ရင်</strong> shape မတူတဲ့ ပြဿနာကို ရှောင်နိုင်ပါတယ် (32×32၊ 16×16၊ 8×8 အလိုက် သီးခြားစီ)။ ဒါပေမဲ့ သီးခြား weight block 3 ခု လိုအပ်နေဆဲဖြစ်ပြီး (<strong>2.10M</strong> params၊ <strong>80.0%</strong> val acc)၊ အောက်က Figure 2 မှာ <strong>Pyramidal ResNet ထည့်ပါ</strong> ကို ဖွင့်ပြီး receptive field ကြီးထွားပုံကို နှိုင်းယှဉ်နိုင်ပါတယ်။
            </>
          )
        )}
      </LiveTakeaway>
    </EditorialStage>
  );
};
