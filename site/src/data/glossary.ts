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
      'A neural network that learns one reusable block (or small cell of blocks) and runs that exact same set of weights multiple times in a row, feeding the output of each pass back as the input to the next.',
    sectionId: 'sec-intro',
    sectionLabel: '01 · Receptive Field',
    aliases: ['weight sharing', 'weight-tied', 'recurrent depth'],
  },
  {
    id: 'stem',
    term: 'Stem',
    symbol: 'x_0',
    definition:
      'The small entry network that converts raw image pixels into the initial feature grid before looping begins. In our isotropic CNN the stem uses three strided convolutions (62.3% of total looped parameters), whereas in our ViT the stem is one 8×8 patch embedding layer (7.6%).',
    sectionId: 'sec-intro',
    sectionLabel: '01 · Receptive Field',
  },
  {
    id: 'isotropic',
    term: 'Isotropic backbone',
    definition:
      'A network that keeps the exact same spatial height, width, and channel count across every repeated block. Because the input and output shapes match identically, the output of a block can feed directly back into its own input.',
    sectionId: 'sec-intro',
    sectionLabel: '01 · Receptive Field',
    aliases: ['isotropic'],
  },
  {
    id: 'receptive-field',
    term: 'Receptive field',
    definition:
      'The region of the input image that can mathematically send information to a single cell in a feature map. Stacking more convolutional passes widens that window step by step; self-attention covers the entire image in one pass.',
    sectionId: 'sec-intro',
    sectionLabel: '01 · Receptive Field',
  },
  {
    id: 'erf',
    term: 'Effective receptive field (ERF)',
    symbol: '|\\partial h_t[y,x] / \\partial x|',
    definition:
      'The region of the input photograph that actually moves a hidden unit strongly in a trained network, measured by the gradient magnitude from that center feature back to the input pixels. It is usually much tighter and more object-focused than the theoretical box.',
    sectionId: 'sec-intro',
    sectionLabel: '01 · Receptive Field',
    aliases: ['gradient erf'],
  },
  {
    id: 'convnext',
    term: 'ConvNeXt block',
    definition:
      'A modern convolutional residual block inspired by Transformers: it applies a large spatial depthwise convolution (5×5 here), normalizes per pixel with LayerNorm, mixes channels through an inverted MLP (1×1 expand, GELU, 1×1 project), and adds the scaled result back to the residual stream.',
    sectionId: 'sec-anatomy',
    sectionLabel: '02 · Kernels & Recall',
    aliases: ['ConvNeXt'],
  },
  {
    id: 'depthwise-conv',
    term: 'Depthwise convolution',
    definition:
      'A spatial filter that slides a separate 5×5 weight matrix across each channel independently without mixing channels together. Channel mixing happens right afterward inside 1×1 pointwise projections, keeping spatial filters easy to visualize and inexpensive to run.',
    sectionId: 'sec-anatomy',
    sectionLabel: '02 · Kernels & Recall',
    aliases: ['depthwise kernels', 'depthwise'],
  },
  {
    id: 'input-injection',
    term: 'Input injection (recall)',
    symbol: '[h_{t-1},\\, x_0]',
    definition:
      'Concatenating the original stem features x_0 with the current hidden state h_{t-1} at every iteration before projecting back to the block width. This gives the shared block direct access to fresh image evidence so repeated updates do not forget walls, textures, or object boundaries.',
    sectionId: 'sec-anatomy',
    sectionLabel: '02 · Kernels & Recall',
    aliases: ['recall', 'x0 recall'],
  },
  {
    id: 'layerscale',
    term: 'LayerScale',
    symbol: '\\gamma',
    definition:
      'A small learned vector multiplying the residual branch of a block before adding it back to the state: h_t = h_{t-1} + γ ⊙ Δ_t. Starting γ small keeps each loop iteration closer to a gentle refinement.',
    sectionId: 'sec-anatomy',
    sectionLabel: '02 · Kernels & Recall',
    aliases: ['gamma'],
  },
  {
    id: 'spatial-logit-lens',
    term: 'Spatial logit lens',
    definition:
      'Applying the network’s final normalization and linear classifier head to every spatial location (y, x) before global average pooling. Because the classifier head is linear, the average of those per-patch votes produces the exact image-level logits.',
    sectionId: 'sec-microscope',
    sectionLabel: '03 · Microscope',
    aliases: ['logit lens'],
  },
  {
    id: 'self-attention',
    term: 'Self-attention',
    symbol: '\\mathrm{softmax}(QK^\\top / \\sqrt{d}) V',
    definition:
      'The core Vision Transformer mixing step in which every image patch scores its similarity against every other patch in one shot and takes a weighted average of their features, enabling global communication in a single iteration.',
    sectionId: 'sec-microscope',
    sectionLabel: '03 · Microscope',
  },
  {
    id: 'attention-rollout',
    term: 'Attention rollout',
    symbol: '\\tilde{A}_t = \\prod_{k=1}^t (0.5 A_k + 0.5 I)',
    definition:
      'A matrix product across loop iterations that includes the residual identity skip (0.5 I). While single-step attention A_t shows direct links created at pass t, rollout estimates multi-hop information flow accumulated from step 1 through step t.',
    sectionId: 'sec-microscope',
    sectionLabel: '03 · Microscope',
    aliases: ['rollout'],
  },
  {
    id: 'entropy',
    term: 'Prediction entropy',
    symbol: 'H(p) = -\\sum_k p_k \\ln p_k',
    definition:
      'A measure of uncertainty over class probabilities in nats. For 10 Imagenette classes, 0.00 nats means 100% certainty on one class, and ln(10) ≈ 2.30 nats means a completely flat guess across all ten classes.',
    sectionId: 'sec-extrapolation',
    sectionLabel: '05 · Extrapolation',
    aliases: ['nats', 'entropy'],
  },
  {
    id: 'progressive-supervision',
    term: 'Progressive supervision',
    definition:
      'Applying the classification loss at every intermediate loop step t = 1..T during training, rather than only at the final step. It encourages early steps to produce readable guesses so the model can exit early under a tight compute budget.',
    sectionId: 'sec-frontier',
    sectionLabel: '06 · Frontier & Ablations',
  },
  {
    id: 'detached-warmup',
    term: 'Detached random warm-up',
    definition:
      'A training recipe from Bansal et al. (2022) that runs a random number of unrolled loop steps with gradients turned off, detaches the state, and trains only through the next k steps. This removes any step-count clock so the block learns a true repeatable update rule.',
    sectionId: 'sec-extrapolation',
    sectionLabel: '05 · Extrapolation',
    aliases: ['progressive detached training'],
  },
  {
    id: 'fixed-point',
    term: 'Fixed point',
    symbol: 'h^* = f_\\theta(h^*, x_0)',
    definition:
      'A hidden state where applying the shared block one more time produces zero change (‖h_t − h_{t-1}‖₂ → 0). Deep Equilibrium Models explicitly solve for this point; standard unrolled looped models do not automatically converge to one.',
    sectionId: 'sec-extrapolation',
    sectionLabel: '05 · Extrapolation',
  },
  {
    id: 'linear-ray-drift',
    term: 'Linear ray drift',
    definition:
      'A failure mode where the residual update norm ‖Δh_t‖₂ stays roughly constant instead of shrinking to zero, so the total state norm ‖h_t‖₂ grows linearly with t. Because the ratio ‖Δh_t‖ / ‖h_t‖ still falls as 1/t, relative residual plots can falsely look like convergence while unnormalized x_0 recall gets drowned out.',
    sectionId: 'sec-extrapolation',
    sectionLabel: '05 · Extrapolation',
    aliases: ['fixed-point illusion'],
  },
  {
    id: 'linear-cka',
    term: 'Linear CKA',
    definition:
      'Centered Kernel Alignment compares two layers by asking whether they arrange a batch of images into similar pairwise geometry, scoring 0 for unrelated layouts and 1 for identical layouts up to rotation and uniform scaling.',
    sectionId: 'sec-extrapolation',
    sectionLabel: '05 · Extrapolation',
    aliases: ['CKA'],
  },
  {
    id: 'batchnorm-trap',
    term: 'Shared BatchNorm trap',
    definition:
      'Reusing one BatchNorm2d layer across every loop step forces a single running mean and variance to cover early low-level features and late semantic features simultaneously, distorting activations at evaluation time.',
    sectionId: 'sec-frontier',
    sectionLabel: '06 · Frontier & Ablations',
  },
  {
    id: 'flops',
    term: 'FLOPs',
    definition:
      'Floating-point operations performed during a single forward pass. Looping a block 8 times keeps parameter storage at 1× while spending roughly 8× as many FLOPs.',
    sectionId: 'sec-frontier',
    sectionLabel: '06 · Frontier & Ablations',
  },
  {
    id: 'translation-equivariance',
    term: 'Translation equivariance',
    definition:
      'A built-in property of convolutions: shifting the input grid by one cell shifts the feature map by the same amount using the exact same weights, which lets convolutional rules run unchanged on larger unseen maze grids.',
    sectionId: 'sec-mazes',
    sectionLabel: '07 · 2D Mazes',
    aliases: ['translation-equivariant'],
  },
  {
    id: 'pre-norm-inject',
    term: 'Pre-normalized recall',
    symbol: '[\\mathrm{LN}(h_{t-1}),\\, \\mathrm{LN}(x_0)]',
    definition:
      'Normalizing both the recycled hidden state h_{t-1} and the original stem features x_0 separately before concatenating them into the injection projection. This keeps fresh image evidence at equal scale even if ‖h_t‖ grows over many iterations.',
    sectionId: 'sec-extrapolation',
    sectionLabel: '05 · Extrapolation',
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
