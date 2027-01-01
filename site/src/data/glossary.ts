export interface GlossaryEntry {
  id: string;
  term: string;
  symbol?: string;
  definition: string;
  sectionId: string;
  sectionLabel: string;
  aliases?: string[];
}

export const GLOSSARY: GlossaryEntry[] = [
  {
    id: 'looped-architecture',
    term: 'Looped architecture',
    symbol: 'h_t = f_\\theta(h_{t-1}, x_0)',
    definition:
      'A neural network that shares one block (or small cell of blocks) across multiple sequential passes. Each pass takes the previous output as its input and applies the same weights again.',
    sectionId: 'sec-fold',
    sectionLabel: '01 · Shared Weights',
    aliases: ['weight sharing', 'weight-tied', 'recurrent depth'],
  },
  {
    id: 'stem',
    term: 'Stem',
    symbol: 'x_0',
    definition:
      'The entry layers that convert raw image pixels into the initial feature grid before the loop starts. In the isotropic CNN, three strided convolutions form the stem (62.3% of total looped parameters); in the ViT, a single 8×8 patch embedding layer accounts for 7.6%.',
    sectionId: 'sec-fold',
    sectionLabel: '01 · Shared Weights',
  },
  {
    id: 'isotropic',
    term: 'Isotropic backbone',
    definition:
      'A network that preserves spatial height, width, and channel count across every repeated block. Matching input and output shapes allow a block output to serve as its own next input.',
    sectionId: 'sec-rf',
    sectionLabel: '02 · Receptive Field',
    aliases: ['isotropic'],
  },
  {
    id: 'receptive-field',
    term: 'Receptive field',
    definition:
      'The region of the input image that can influence a single cell in a feature map. Each convolutional pass widens this window locally, while self-attention connects all patches in one pass.',
    sectionId: 'sec-rf',
    sectionLabel: '02 · Receptive Field',
  },
  {
    id: 'erf',
    term: 'Effective receptive field (ERF)',
    symbol: '|\\partial h_t[y,x] / \\partial x|',
    definition:
      'The region of an input image that measurably changes a hidden unit in a trained network, computed from the gradient magnitude of that unit with respect to the input pixels. In practice it is much narrower than the theoretical receptive field.',
    sectionId: 'sec-rf',
    sectionLabel: '02 · Receptive Field',
    aliases: ['gradient erf'],
  },
  {
    id: 'convnext',
    term: 'ConvNeXt block',
    definition:
      'A convolutional residual block structured around a 5×5 depthwise convolution, per-pixel LayerNorm, an inverted channel MLP (1×1 expand, GELU, 1×1 project), and a scaled residual addition.',
    sectionId: 'sec-kernel',
    sectionLabel: '03 · Repeated Filters',
    aliases: ['ConvNeXt'],
  },
  {
    id: 'depthwise-conv',
    term: 'Depthwise convolution',
    definition:
      'A spatial convolution that applies a separate 5×5 kernel to each channel independently. Subsequent 1×1 pointwise layers handle channel mixing, which keeps spatial filtering low-cost and isolates one kernel per channel.',
    sectionId: 'sec-kernel',
    sectionLabel: '03 · Repeated Filters',
    aliases: ['depthwise kernels', 'depthwise'],
  },
  {
    id: 'input-injection',
    term: 'Input injection (recall)',
    symbol: '[h_{t-1},\\, x_0]',
    definition:
      'Concatenating the initial stem features x₀ with the current hidden state hₜ₋₁ on every pass before projecting back to the block width. Re-injecting x₀ keeps the original spatial layout available after many residual updates.',
    sectionId: 'sec-kernel',
    sectionLabel: '03 · Repeated Filters',
    aliases: ['recall', 'x0 recall'],
  },
  {
    id: 'layerscale',
    term: 'LayerScale',
    symbol: '\\gamma',
    definition:
      'A learned per-channel vector multiplying the residual branch before addition: hₜ = hₜ₋₁ + γ ⊙ Δₜ. Initializing γ small restricts each pass to a small residual update.',
    sectionId: 'sec-kernel',
    sectionLabel: '03 · Repeated Filters',
    aliases: ['gamma'],
  },
  {
    id: 'spatial-logit-lens',
    term: 'Spatial logit lens',
    definition:
      'Applying the final normalization and linear classifier head at each spatial location (y, x) before global average pooling. Because the head is linear, averaging these per-location scores recovers the image-level logits.',
    sectionId: 'sec-microscope',
    sectionLabel: '04 · CNN vs. ViT',
    aliases: ['logit lens'],
  },
  {
    id: 'self-attention',
    term: 'Self-attention',
    symbol: '\\mathrm{softmax}(QK^\\top / \\sqrt{d}) V',
    definition:
      'The Vision Transformer mixing operation in which each patch computes similarity weights over all other patches and takes a weighted sum of their values. Every patch can exchange information with any other patch in one pass.',
    sectionId: 'sec-microscope',
    sectionLabel: '04 · CNN vs. ViT',
  },
  {
    id: 'attention-rollout',
    term: 'Attention rollout',
    symbol: '\\tilde{A}_t = \\prod_{k=1}^t (0.5 A_k + 0.5 I)',
    definition:
      'A product of attention matrices across passes that incorporates the residual skip (0.5 I). Single-step attention Aₜ captures direct weights at pass t, while rollout approximates cumulative multi-hop flow from step 1 to step t.',
    sectionId: 'sec-microscope',
    sectionLabel: '04 · CNN vs. ViT',
    aliases: ['rollout'],
  },
  {
    id: 'entropy',
    term: 'Prediction entropy',
    symbol: 'H(p) = -\\sum_k p_k \\ln p_k',
    definition:
      'A measure of uncertainty over class probabilities in nats. Across 10 Imagenette classes, 0.00 nats corresponds to full probability on one class, and ln(10) ≈ 2.30 nats corresponds to a uniform distribution.',
    sectionId: 'sec-extrapolation',
    sectionLabel: '06 · Depth Extrapolation',
    aliases: ['nats', 'entropy'],
  },
  {
    id: 'progressive-supervision',
    term: 'Progressive supervision',
    definition:
      'Computing the classification loss at every intermediate pass t = 1..T during training. Supervising intermediate states calibrates the classifier head at early steps so inference can stop early.',
    sectionId: 'sec-traps',
    sectionLabel: '07 · Efficiency & Ablations',
  },
  {
    id: 'detached-warmup',
    term: 'Detached random warm-up',
    definition:
      'A training method from Bansal et al. (2022) that runs a random number of unrolled steps without gradients, detaches the state, and backpropagates only through the next k steps. Varying the starting step prevents step-count overfitting and trains a step-invariant update rule.',
    sectionId: 'sec-extrapolation',
    sectionLabel: '06 · Depth Extrapolation',
    aliases: ['progressive detached training'],
  },
  {
    id: 'fixed-point',
    term: 'Fixed point',
    symbol: 'h^* = f_\\theta(h^*, x_0)',
    definition:
      'A hidden state that remains unchanged under another pass of the shared block (‖hₜ − hₜ₋₁‖₂ → 0). Deep Equilibrium Models solve for this state explicitly, whereas unrolled looped networks need not converge to one.',
    sectionId: 'sec-extrapolation',
    sectionLabel: '06 · Depth Extrapolation',
  },
  {
    id: 'linear-ray-drift',
    term: 'Linear ray drift',
    definition:
      'A regime in which the residual update norm ‖Δhₜ‖₂ remains roughly constant across passes while the state norm ‖hₜ‖₂ grows linearly with t. The relative ratio ‖Δhₜ‖ / ‖hₜ‖ decays as 1/t even though updates never vanish, and unnormalized x₀ recall becomes diluted as ‖hₜ‖₂ grows.',
    sectionId: 'sec-extrapolation',
    sectionLabel: '06 · Depth Extrapolation',
    aliases: ['fixed-point illusion'],
  },
  {
    id: 'linear-cka',
    term: 'Linear CKA',
    definition:
      'Centered Kernel Alignment measures how closely two feature representations preserve pairwise similarity across a batch of images. Scores range from 0 (unrelated) to 1 (identical up to orthogonal rotation and uniform scaling).',
    sectionId: 'sec-extrapolation',
    sectionLabel: '06 · Depth Extrapolation',
    aliases: ['CKA'],
  },
  {
    id: 'batchnorm-trap',
    term: 'Shared BatchNorm',
    definition:
      'Reusing one BatchNorm2d layer across every pass averages running means and variances across both early and late feature distributions. At evaluation time, those pooled statistics mismatch individual passes and degrade accuracy.',
    sectionId: 'sec-traps',
    sectionLabel: '07 · Efficiency & Ablations',
    aliases: ['shared batchnorm trap'],
  },
  {
    id: 'flops',
    term: 'FLOPs',
    definition:
      'Floating-point operations executed in one forward pass. Running one block for 8 passes keeps parameter count near 1× while incurring roughly 8× the block compute.',
    sectionId: 'sec-traps',
    sectionLabel: '07 · Efficiency & Ablations',
  },
  {
    id: 'translation-equivariance',
    term: 'Translation equivariance',
    definition:
      'A property of convolutions in which shifting the input grid shifts the output feature map by the same offset under the same kernel weights. Because the weights do not depend on grid dimensions, the learned update runs unchanged on larger unseen mazes.',
    sectionId: 'sec-mazes',
    sectionLabel: '08 · 2D Maze Solver',
    aliases: ['translation-equivariant'],
  },
  {
    id: 'pre-norm-inject',
    term: 'Pre-normalized recall',
    symbol: '[\\mathrm{LN}(h_{t-1}),\\, \\mathrm{LN}(x_0)]',
    definition:
      'Normalizing the recycled hidden state hₜ₋₁ and the stem features x₀ separately with LayerNorm before concatenation. Separate normalization keeps x₀ at fixed relative scale even when ‖hₜ‖₂ grows over many passes.',
    sectionId: 'sec-extrapolation',
    sectionLabel: '06 · Depth Extrapolation',
  },
];

export function findGlossaryEntry(key: string): GlossaryEntry | undefined {
  const q = key.trim().toLowerCase();
  return GLOSSARY.find(
    (g) =>
      g.id === q ||
      g.term.toLowerCase() === q ||
      (g.aliases ?? []).some((a) => a.toLowerCase() === q)
  );
}
