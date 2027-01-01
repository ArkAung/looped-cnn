export interface GlossaryEntry {
  id: string;
  term: string;
  symbol?: string;
  definition: string;
  sectionId: string;
  sectionLabel: string;
  refId?: string;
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
    refId: 'dehghani2019',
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
    refId: 'dosovitskiy2020',
    aliases: ['isotropic'],
  },
  {
    id: 'receptive-field',
    term: 'Receptive field',
    definition:
      'The region of the input image that can influence a single cell in a feature map. Each convolutional pass widens this window locally, while self-attention connects all patches in one pass.',
    sectionId: 'sec-rf',
    sectionLabel: '02 · Receptive Field',
    refId: 'luo2016',
  },
  {
    id: 'erf',
    term: 'Effective receptive field (ERF)',
    symbol: '|\\partial h_t[y,x] / \\partial x|',
    definition:
      'The region of an input image that measurably changes a hidden unit in a trained network, computed from the gradient magnitude of that unit with respect to the input pixels. In practice it is much narrower than the theoretical receptive field.',
    sectionId: 'sec-rf',
    sectionLabel: '02 · Receptive Field',
    refId: 'luo2016',
    aliases: ['gradient erf'],
  },
  {
    id: 'convnext',
    term: 'ConvNeXt block',
    definition:
      'A convolutional residual block structured around a 5×5 depthwise convolution, per-pixel LayerNorm, an inverted channel MLP (1×1 expand, GELU, 1×1 project), and a scaled residual addition.',
    sectionId: 'sec-kernel',
    sectionLabel: '03 · Repeated Filters',
    refId: 'liu2022',
    aliases: ['ConvNeXt'],
  },
  {
    id: 'depthwise-conv',
    term: 'Depthwise convolution',
    definition:
      'A spatial convolution that applies a separate 5×5 kernel to each channel independently. Subsequent 1×1 pointwise layers handle channel mixing, which keeps spatial filtering low-cost and isolates one kernel per channel.',
    sectionId: 'sec-kernel',
    sectionLabel: '03 · Repeated Filters',
    refId: 'liu2022',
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
    refId: 'bansal2022',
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
    refId: 'touvron2021',
    aliases: ['gamma'],
  },
  {
    id: 'spatial-logit-lens',
    term: 'Spatial logit lens',
    definition:
      'Applying the final normalization and linear classifier head at each spatial location (y, x) before global average pooling. Because the head is linear, averaging these per-location scores recovers the image-level logits.',
    sectionId: 'sec-microscope',
    sectionLabel: '04 · CNN vs. ViT',
    refId: 'nostalgebraist2020',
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
    refId: 'dosovitskiy2020',
  },
  {
    id: 'attention-rollout',
    term: 'Attention rollout',
    symbol: '\\tilde{A}_t = \\prod_{k=1}^t (0.5 A_k + 0.5 I)',
    definition:
      'A product of attention matrices across passes that incorporates the residual skip (0.5 I). Single-step attention Aₜ captures direct weights at pass t, while rollout approximates cumulative multi-hop flow from step 1 to step t.',
    sectionId: 'sec-microscope',
    sectionLabel: '04 · CNN vs. ViT',
    refId: 'abnar2020',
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
    refId: 'bansal2022',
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
    refId: 'bai2019',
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
    refId: 'kornblith2019',
    aliases: ['CKA'],
  },
  {
    id: 'batchnorm-trap',
    term: 'Shared BatchNorm',
    definition:
      'Reusing one BatchNorm2d layer across every pass averages running means and variances across both early and late feature distributions. At evaluation time, those pooled statistics mismatch individual passes and degrade accuracy.',
    sectionId: 'sec-traps',
    sectionLabel: '07 · Efficiency & Ablations',
    refId: 'ioffe2015',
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
    refId: 'schwarzschild2021',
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
  {
    id: 'vision-transformer',
    term: 'Vision Transformer (ViT)',
    definition:
      'An isotropic image architecture that splits an image into non-overlapping patches, projects each patch to a token vector, adds positional embeddings, and applies multi-head self-attention plus channel MLPs.',
    sectionId: 'sec-fold',
    sectionLabel: '01 · Shared Weights',
    refId: 'dosovitskiy2020',
    aliases: ['ViT', 'ViTs'],
  },
  {
    id: 'pyramidal-cnn',
    term: 'Pyramidal CNN',
    definition:
      'A multi-stage convolutional network (such as ResNet) that halves spatial resolution and doubles channel width between stages. Because feature shapes change between stages, weight sharing applies only inside each stage.',
    sectionId: 'sec-rf',
    sectionLabel: '02 · Receptive Field',
    refId: 'he2016',
    aliases: ['pyramidal CNNs', 'ResNet'],
  },
  {
    id: 'layernorm',
    term: 'LayerNorm',
    symbol: '\\frac{x - \\mu}{\\sqrt{\\sigma^2 + \\epsilon}}',
    definition:
      'Per-sample normalization across channels at each spatial position. Because it computes mean and variance on each forward call with no running batch buffers, one shared LayerNorm stays valid at every pass.',
    sectionId: 'sec-traps',
    sectionLabel: '07 · Efficiency & Ablations',
    refId: 'ba2016',
    aliases: ['Layer Normalization', 'LN'],
  },
  {
    id: 'skip-connection',
    term: 'Skip connection',
    symbol: 'h_t = h_{t-1} + \\Delta_t',
    definition:
      'An additive shortcut that carries the previous hidden state forward around a block. With the shortcut in place, each pass computes an incremental residual update.',
    sectionId: 'sec-fold',
    sectionLabel: '01 · Shared Weights',
    refId: 'he2016',
    aliases: ['residual connection', 'residual update'],
  },
  {
    id: 'channel-mlp',
    term: 'Channel MLP',
    definition:
      'A two-layer pointwise feed-forward network (1×1 expansion, GELU activation, 1×1 projection) applied independently at every spatial location to mix features across channels.',
    sectionId: 'sec-kernel',
    sectionLabel: '03 · Repeated Filters',
    refId: 'liu2022',
    aliases: ['MLP', 'pointwise MLP'],
  },
  {
    id: 'global-avg-pool',
    term: 'Global average pooling',
    symbol: '\\frac{1}{HW}\\sum_{y,x} h_T[y,x]',
    definition:
      'Averaging the final feature map across all spatial coordinates (y, x) into one channel vector before the linear classification head.',
    sectionId: 'sec-microscope',
    sectionLabel: '04 · CNN vs. ViT',
    aliases: ['global pooling'],
  },
  {
    id: 'inductive-bias',
    term: 'Inductive bias',
    definition:
      'Structural constraints built into an architecture that favor specific functions before training begins. Local convolutions assume spatial locality and translation equivariance, whereas self-attention starts with all-to-all patch connectivity.',
    sectionId: 'sec-microscope',
    sectionLabel: '04 · CNN vs. ViT',
    aliases: ['inductive biases'],
  },
  {
    id: 'imagenette',
    term: 'Imagenette',
    definition:
      'A 10-class subset of ImageNet curated by fast.ai (9,469 training images and 3,925 validation images) resized here to 128×128 for the Act 1 classification benchmarks.',
    sectionId: 'sec-fold',
    sectionLabel: '01 · Shared Weights',
    refId: 'imagenette',
  },
  {
    id: 'onnx-wasm',
    term: 'ONNX Runtime WebAssembly',
    definition:
      'A browser execution engine that runs exported ONNX computation graphs locally on the CPU via WebAssembly. In Sections 05 and 08, split stem, step, and head graphs execute live edits per pass.',
    sectionId: 'sec-surgery',
    sectionLabel: '05 · Live Interventions',
    refId: 'onnxruntime',
    aliases: ['ONNX', 'WebAssembly'],
  },
  {
    id: 'chebyshev-distance',
    term: 'Chebyshev distance',
    symbol: '\\max(|\\Delta y|, |\\Delta x|)',
    definition:
      'The maximum coordinate offset between two grid cells along either axis. A 5×5 convolution widens a feature cell by 2 units in Chebyshev distance on every pass.',
    sectionId: 'sec-rf',
    sectionLabel: '02 · Receptive Field',
    aliases: ['grid distance', 'L-infinity distance'],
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
