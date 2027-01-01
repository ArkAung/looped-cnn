/** Single source of truth for editorial palette hex values and canvas color ramps. */

export const PALETTE = {
  bg: '#ffffff',
  paperTop: '#f6f7fb',
  surface: '#ffffff',
  surfaceSubtle: '#f6f7fb',
  surfaceDeep: '#edf0f7',
  border: '#e2e5ee',
  borderStrong: '#cbd2e1',
  ink: '#151821',
  inkSecondary: '#475066',
  inkMuted: '#6b7280',

  cnn: '#1d4ed8',        // Cobalt Blue: Looped ConvNeXt CNN
  cnnSoft: 'rgba(29, 78, 216, 0.10)',
  vit: '#d9482b',        // Terracotta Coral: Looped ViT
  vitSoft: 'rgba(217, 72, 43, 0.11)',
  recall: '#15803d',     // Textbook Emerald: x0 recall / ResNet / stabilized
  recallSoft: 'rgba(21, 128, 61, 0.10)',
  ochre: '#b45309',      // Amber Ochre: extrapolation / delta / flip
  ochreSoft: 'rgba(180, 83, 9, 0.11)',
  deep: '#475569',       // Slate: Deep unrolled baselines
  shallow: '#94a3b8',    // Cool Gray: Shallow baseline
  pyrNormal: '#65a382',
  vitDeep: '#e59a89',
  danger: '#b91c1c',
} as const;

export type RampTone = 'blue' | 'terracotta' | 'viridian' | 'ochre' | 'slate';

export function seqRgb(v: number, tone: RampTone): [number, number, number] {
  const x = Math.max(0, Math.min(1, v));
  const targets: Record<RampTone, [number, number, number]> = {
    blue: [29, 78, 216],
    terracotta: [217, 72, 43],
    viridian: [21, 128, 61],
    ochre: [180, 83, 9],
    slate: [71, 85, 105],
  };
  const [tr, tg, tb] = targets[tone];
  return [
    Math.round(248 + (tr - 248) * x),
    Math.round(250 + (tg - 250) * x),
    Math.round(252 + (tb - 252) * x),
  ];
}

export function divergingRgb(v: number): [number, number, number] {
  // v in [-1, 1]: Cobalt blue (negative) -> crisp neutral (0) -> terracotta (positive)
  const x = Math.max(-1, Math.min(1, v));
  if (x >= 0) {
    return [
      Math.round(248 + (217 - 248) * x),
      Math.round(250 + (72 - 250) * x),
      Math.round(252 + (43 - 252) * x),
    ];
  }
  const u = -x;
  return [
    Math.round(248 + (29 - 248) * u),
    Math.round(250 + (78 - 250) * u),
    Math.round(252 + (216 - 252) * u),
  ];
}
