/** Single source of truth for editorial palette hex values and canvas color ramps. */

export const PALETTE = {
  bg: '#faf8f3',
  paperTop: '#f4efe4',
  surface: '#fdfcf9',
  surfaceSubtle: '#f2eee4',
  surfaceDeep: '#ebe5d8',
  border: '#dbd5c7',
  borderStrong: '#bdb4a1',
  ink: '#18181b',
  inkSecondary: '#42444d',
  inkMuted: '#6d6e76',

  cnn: '#1d4e89',        // Prussian Blue: Looped ConvNeXt CNN
  cnnSoft: 'rgba(29, 78, 137, 0.12)',
  vit: '#c84b31',        // Terracotta: Looped ViT
  vitSoft: 'rgba(200, 75, 49, 0.12)',
  recall: '#1e6f5c',     // Forest Viridian: x0 recall / ResNet / stabilized
  recallSoft: 'rgba(30, 111, 92, 0.12)',
  ochre: '#b37416',      // Ochre: extrapolation / delta / flip
  ochreSoft: 'rgba(179, 116, 22, 0.12)',
  deep: '#525866',       // Slate: Deep unrolled baselines
  shallow: '#968f80',    // Warm Stone: Shallow baseline
  pyrNormal: '#6fa396',
  vitDeep: '#df9a8b',
  danger: '#a62626',
} as const;

export type RampTone = 'blue' | 'terracotta' | 'viridian' | 'ochre' | 'slate';

export function seqRgb(v: number, tone: RampTone): [number, number, number] {
  const x = Math.max(0, Math.min(1, v));
  const targets: Record<RampTone, [number, number, number]> = {
    blue: [29, 78, 137],
    terracotta: [200, 75, 49],
    viridian: [30, 111, 92],
    ochre: [179, 116, 22],
    slate: [82, 88, 102],
  };
  const [tr, tg, tb] = targets[tone];
  return [
    Math.round(248 + (tr - 248) * x),
    Math.round(245 + (tg - 245) * x),
    Math.round(236 + (tb - 236) * x),
  ];
}

export function divergingRgb(v: number): [number, number, number] {
  // v in [-1, 1]: Prussian blue (negative) -> warm ivory (0) -> terracotta (positive)
  const x = Math.max(-1, Math.min(1, v));
  if (x >= 0) {
    return [
      Math.round(248 + (200 - 248) * x),
      Math.round(245 + (75 - 245) * x),
      Math.round(238 + (49 - 238) * x),
    ];
  }
  const u = -x;
  return [
    Math.round(248 + (29 - 248) * u),
    Math.round(245 + (78 - 245) * u),
    Math.round(238 + (137 - 238) * u),
  ];
}
