export interface GlossaryEntry {
  id: string;
  term: string;
  symbol?: string;
  definition: string;
  definitionMy: string;
  sectionId: string;
  sectionLabel: string;
  sectionLabelMy: string;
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
    definitionMy:
      'block တစ်ခု (သို့မဟုတ် block အစုငယ်တစ်ခု) ကို အကြိမ်ကြိမ် ဆက်တိုက် loop ပတ်ပြီး weight မျှဝေသုံးတဲ့ neural network ဖြစ်ပါတယ်။ pass တစ်ခုစီက ရှေ့ pass ရဲ့ output ကို input အဖြစ် ပြန်ယူပြီး တူညီတဲ့ weight တွေကိုပဲ ထပ်အသုံးပြုပါတယ်။',
    sectionId: 'sec-fold',
    sectionLabel: '01 · Shared Weights',
    sectionLabelMy: '01 · Weight မျှဝေသုံးခြင်း',
    refId: 'dehghani2019',
    aliases: ['weight sharing', 'weight-tied', 'recurrent depth'],
  },
  {
    id: 'stem',
    term: 'Stem',
    symbol: 'x_0',
    definition:
      'The entry layers that convert raw image pixels into the initial feature grid before the loop starts. In the isotropic CNN, three strided convolutions form the stem (62.3% of total looped parameters); in the ViT, a single 8×8 patch embedding layer accounts for 7.6%.',
    definitionMy:
      'loop မစခင် မူလ image pixel တွေကို ကနဦး feature grid အဖြစ် ပြောင်းပေးတဲ့ အဝင် layer တွေ ဖြစ်ပါတယ်။ isotropic CNN မှာ strided convolution 3 ခုနဲ့ stem ကို ဖွဲ့စည်းထားပြီး looped parameter စုစုပေါင်းရဲ့ 62.3% ရှိပါတယ်။ ViT မှာတော့ 8×8 patch embedding layer တစ်ခုတည်းက 7.6% ရှိပါတယ်။',
    sectionId: 'sec-fold',
    sectionLabel: '01 · Shared Weights',
    sectionLabelMy: '01 · Weight မျှဝေသုံးခြင်း',
  },
  {
    id: 'isotropic',
    term: 'Isotropic backbone',
    definition:
      'A network that preserves spatial height, width, and channel count across every repeated block. Matching input and output shapes allow a block output to serve as its own next input.',
    definitionMy:
      'ထပ်ခါထပ်ခါ ဖြတ်သန်းတဲ့ block တိုင်းမှာ spatial height၊ width နဲ့ channel အရေအတွက်ကို မပြောင်းဘဲ တစ်သမတ်တည်း ထားတဲ့ network ဖြစ်ပါတယ်။ input နဲ့ output အရွယ်အစား တူနေတဲ့အတွက် block တစ်ခုရဲ့ output ကို သူ့ရဲ့ နောက် pass အတွက် input အဖြစ် တိုက်ရိုက် ပြန်ထည့်နိုင်ပါတယ်။',
    sectionId: 'sec-rf',
    sectionLabel: '02 · Receptive Field',
    sectionLabelMy: '02 · Receptive Field',
    refId: 'dosovitskiy2020',
    aliases: ['isotropic'],
  },
  {
    id: 'receptive-field',
    term: 'Receptive field',
    definition:
      'The region of the input image that can influence a single cell in a feature map. Each convolutional pass widens this window locally, while self-attention connects all patches in one pass.',
    definitionMy:
      'feature map ထဲက cell တစ်ခုအပေါ် သက်ရောက်မှုရှိနိုင်တဲ့ မူလ input ပုံရဲ့ ဧရိယာ ဖြစ်ပါတယ်။ convolution pass တစ်ခုစီက ဒီနယ်ပယ်ကို အနီးနားကနေ တဖြည်းဖြည်း ချဲ့သွားပေမဲ့ self-attention ကတော့ pass တစ်ခုတည်းမှာ patch အားလုံးကို တစ်ခါတည်း ချိတ်ဆက်ပေးပါတယ်။',
    sectionId: 'sec-rf',
    sectionLabel: '02 · Receptive Field',
    sectionLabelMy: '02 · Receptive Field',
    refId: 'luo2016',
  },
  {
    id: 'erf',
    term: 'Effective receptive field (ERF)',
    symbol: '|\\partial h_t[y,x] / \\partial x|',
    definition:
      'The region of an input image that measurably changes a hidden unit in a trained network, computed from the gradient magnitude of that unit with respect to the input pixels. In practice it is much narrower than the theoretical receptive field.',
    definitionMy:
      'လေ့ကျင့်ပြီးသား network တစ်ခုထဲက hidden unit တစ်ခုကို လက်တွေ့ သိသိသာသာ ပြောင်းလဲစေနိုင်တဲ့ input ပုံဧရိယာ ဖြစ်ပါတယ်။ input pixel တွေအပေါ် အဲဒီ unit ရဲ့ gradient ပမာဏကနေ တွက်ယူတာ ဖြစ်ပြီး လက်တွေ့မှာ သီအိုရီအရ receptive field ထက် အများကြီး ပိုကျဉ်းတတ်ပါတယ်။',
    sectionId: 'sec-rf',
    sectionLabel: '02 · Receptive Field',
    sectionLabelMy: '02 · Receptive Field',
    refId: 'luo2016',
    aliases: ['gradient erf'],
  },
  {
    id: 'convnext',
    term: 'ConvNeXt block',
    definition:
      'A convolutional residual block structured around a 5×5 depthwise convolution, per-pixel LayerNorm, an inverted channel MLP (1×1 expand, GELU, 1×1 project), and a scaled residual addition.',
    definitionMy:
      '5×5 depthwise convolution၊ pixel တစ်ခုချင်းစီအတွက် LayerNorm၊ channel MLP (1×1 ချဲ့၊ GELU၊ 1×1 ပြန်ချုံ့) နဲ့ scale ချိန်ထားတဲ့ residual ပေါင်းထည့်မှုတို့နဲ့ ဖွဲ့စည်းထားတဲ့ convolutional residual block တစ်ခု ဖြစ်ပါတယ်။',
    sectionId: 'sec-kernel',
    sectionLabel: '03 · Repeated Filters',
    sectionLabelMy: '03 · Filter ထပ်သုံးခြင်း',
    refId: 'liu2022',
    aliases: ['ConvNeXt'],
  },
  {
    id: 'depthwise-conv',
    term: 'Depthwise convolution',
    definition:
      'A spatial convolution that applies a separate 5×5 kernel to each channel independently. Subsequent 1×1 pointwise layers handle channel mixing, which keeps spatial filtering low-cost and isolates one kernel per channel.',
    definitionMy:
      'channel တစ်ခုစီကို သီးခြားစီ 5×5 kernel တစ်ခုစီနဲ့ တွက်တဲ့ spatial convolution ဖြစ်ပါတယ်။ နောက်က လိုက်တဲ့ 1×1 pointwise layer တွေက channel အချင်းချင်း ရောနှောပေးတဲ့အတွက် တွက်ချက်မှု စရိတ်သက်သာပြီး channel တစ်ခုမှာ kernel တစ်ခုစီ သီးသန့် ရှိနေပါတယ်။',
    sectionId: 'sec-kernel',
    sectionLabel: '03 · Repeated Filters',
    sectionLabelMy: '03 · Filter ထပ်သုံးခြင်း',
    refId: 'liu2022',
    aliases: ['depthwise kernels', 'depthwise'],
  },
  {
    id: 'input-injection',
    term: 'Input injection (recall)',
    symbol: '[h_{t-1},\\, x_0]',
    definition:
      'Concatenating the initial stem features x₀ with the current hidden state hₜ₋₁ on every pass before projecting back to the block width. Re-injecting x₀ keeps the original spatial layout available after many residual updates.',
    definitionMy:
      'pass တိုင်းမှာ ကနဦး stem feature x₀ ကို လက်ရှိ hidden state hₜ₋₁ နဲ့ ပူးတွဲ (concatenate) ပြီးမှ block အကျယ်ဆီ ပြန်ချုံ့ပေးတဲ့ နည်းလမ်း ဖြစ်ပါတယ်။ residual update တွေ အကြိမ်များလာရင်တောင် x₀ ကို ပြန်ထည့်ပေးထားတဲ့အတွက် မူလ spatial ပုံစံကို ဆက်ထိန်းထားနိုင်ပါတယ်။',
    sectionId: 'sec-kernel',
    sectionLabel: '03 · Repeated Filters',
    sectionLabelMy: '03 · Filter ထပ်သုံးခြင်း',
    refId: 'bansal2022',
    aliases: ['recall', 'x0 recall'],
  },
  {
    id: 'layerscale',
    term: 'LayerScale',
    symbol: '\\gamma',
    definition:
      'A learned per-channel vector multiplying the residual branch before addition: hₜ = hₜ₋₁ + γ ⊙ Δₜ. Initializing γ small restricts each pass to a small residual update.',
    definitionMy:
      'residual branch ကို မပေါင်းထည့်ခင် channel တစ်ခုချင်းစီအတွက် သင်ယူထားတဲ့ vector နဲ့ မြှောက်ပေးတဲ့ နည်းလမ်း (hₜ = hₜ₋₁ + γ ⊙ Δₜ) ဖြစ်ပါတယ်။ γ ကို အစမှာ သေးသေးလေး ထားပေးထားတဲ့အတွက် pass တစ်ခုစီရဲ့ residual update ကို အနည်းငယ်စီပဲ ပြောင်းလဲအောင် ထိန်းပေးပါတယ်။',
    sectionId: 'sec-kernel',
    sectionLabel: '03 · Repeated Filters',
    sectionLabelMy: '03 · Filter ထပ်သုံးခြင်း',
    refId: 'touvron2021',
    aliases: ['gamma'],
  },
  {
    id: 'spatial-logit-lens',
    term: 'Spatial logit lens',
    definition:
      'Applying the final normalization and linear classifier head at each spatial location (y, x) before global average pooling. Because the head is linear, averaging these per-location scores recovers the image-level logits.',
    definitionMy:
      'global average pooling မလုပ်ခင် spatial နေရာ (y, x) တစ်ခုချင်းစီအပေါ် နောက်ဆုံး normalization နဲ့ linear classifier head ကို တိုက်ရိုက် အသုံးပြုကြည့်တဲ့ နည်းလမ်း ဖြစ်ပါတယ်။ classifier head က linear ဖြစ်တဲ့အတွက် နေရာတစ်ခုချင်းစီရဲ့ score တွေကို ပျမ်းမျှပြန်ယူရင် တစ်ပုံလုံးရဲ့ logit ကို အတိအကျ ပြန်ရပါတယ်။',
    sectionId: 'sec-microscope',
    sectionLabel: '04 · CNN vs. ViT',
    sectionLabelMy: '04 · CNN နဲ့ ViT',
    refId: 'nostalgebraist2020',
    aliases: ['logit lens'],
  },
  {
    id: 'self-attention',
    term: 'Self-attention',
    symbol: '\\mathrm{softmax}(QK^\\top / \\sqrt{d}) V',
    definition:
      'The Vision Transformer mixing operation in which each patch computes similarity weights over all other patches and takes a weighted sum of their values. Every patch can exchange information with any other patch in one pass.',
    definitionMy:
      'patch တစ်ခုစီက တခြား patch အားလုံးနဲ့ ဆက်စပ်မှုအလေးချိန် (similarity weight) တွေကို တွက်ပြီး သူတို့ရဲ့ value တွေကို အလေးချိန်ပေး ပေါင်းယူတဲ့ ViT ရဲ့ အချက်အလက် ရောနှောနည်း ဖြစ်ပါတယ်။ pass တစ်ခုတည်းမှာပဲ ဘယ် patch မဆို တခြား patch တွေနဲ့ အချက်အလက် ဖလှယ်နိုင်ပါတယ်။',
    sectionId: 'sec-microscope',
    sectionLabel: '04 · CNN vs. ViT',
    sectionLabelMy: '04 · CNN နဲ့ ViT',
    refId: 'dosovitskiy2020',
  },
  {
    id: 'attention-rollout',
    term: 'Attention rollout',
    symbol: '\\tilde{A}_t = \\prod_{k=1}^t (0.5 A_k + 0.5 I)',
    definition:
      'A product of attention matrices across passes that incorporates the residual skip (0.5 I). Single-step attention Aₜ captures direct weights at pass t, while rollout approximates cumulative multi-hop flow from step 1 to step t.',
    definitionMy:
      'residual skip (0.5 I) ကိုပါ ထည့်သွင်းပြီး pass တွေတစ်လျှောက် attention matrix တွေကို ဆက်တိုက် မြှောက်ယူထားတဲ့ ရလဒ် ဖြစ်ပါတယ်။ pass တစ်ခုတည်းရဲ့ attention Aₜ က တိုက်ရိုက် အလေးချိန်ကိုပဲ ပြပေမဲ့ rollout ကတော့ step 1 ကနေ step t အထိ အဆင့်ဆင့် ဆက်ပေါင်းလာတဲ့ attention စီးဆင်းမှုကို ခန့်မှန်းပေးပါတယ်။',
    sectionId: 'sec-microscope',
    sectionLabel: '04 · CNN vs. ViT',
    sectionLabelMy: '04 · CNN နဲ့ ViT',
    refId: 'abnar2020',
    aliases: ['rollout'],
  },
  {
    id: 'entropy',
    term: 'Prediction entropy',
    symbol: 'H(p) = -\\sum_k p_k \\ln p_k',
    definition:
      'A measure of uncertainty over class probabilities in nats. Across 10 Imagenette classes, 0.00 nats corresponds to full probability on one class, and ln(10) ≈ 2.30 nats corresponds to a uniform distribution.',
    definitionMy:
      'class ဖြစ်နိုင်ခြေ (probability) တွေပေါ်မှာ မသေချာမှုကို nats ယူနစ်နဲ့ တိုင်းတာတဲ့ တန်ဖိုး ဖြစ်ပါတယ်။ Imagenette class 10 ခုမှာ 0.00 nats ဆိုရင် class တစ်ခုတည်းပေါ် လုံးဝ ယုံကြည်ချက်ရှိတာကို ပြပြီး ln(10) ≈ 2.30 nats ဆိုရင် class အားလုံးကို တူတူပဲ ခန့်မှန်းနေတာကို ပြပါတယ်။',
    sectionId: 'sec-extrapolation',
    sectionLabel: '06 · Depth Extrapolation',
    sectionLabelMy: '06 · Depth Extrapolation',
    aliases: ['nats', 'entropy'],
  },
  {
    id: 'progressive-supervision',
    term: 'Progressive supervision',
    definition:
      'Computing the classification loss at every intermediate pass t = 1..T during training. Supervising intermediate states calibrates the classifier head at early steps so inference can stop early.',
    definitionMy:
      'လေ့ကျင့်နေချိန်မှာ အလယ်အဆင့် pass တိုင်း (t = 1..T) မှာ classification loss ကို တွက်ပေးတဲ့ နည်းလမ်း ဖြစ်ပါတယ်။ အလယ်အဆင့် state တွေကိုပါ လေ့ကျင့်ပေးထားတဲ့အတွက် classifier head က စောစောပိုင်း pass တွေမှာပါ အဆင်သင့် ဖြစ်နေပြီး inference ကို စောစော ရပ်နိုင်ပါတယ်။',
    sectionId: 'sec-traps',
    sectionLabel: '07 · Efficiency & Ablations',
    sectionLabelMy: '07 · Efficiency နဲ့ Ablations',
  },
  {
    id: 'detached-warmup',
    term: 'Detached random warm-up',
    definition:
      'A training method from Bansal et al. (2022) that runs a random number of unrolled steps without gradients, detaches the state, and backpropagates only through the next k steps. Varying the starting step prevents step-count overfitting and trains a step-invariant update rule.',
    definitionMy:
      'Bansal et al. (2022) က မိတ်ဆက်ခဲ့တဲ့ လေ့ကျင့်နည်း ဖြစ်ပါတယ်။ gradient မတွက်ဘဲ ကျပန်း pass အရေအတွက်အတိုင်း အရင် loop ပတ်ပြီး state ကို detach လုပ်၊ နောက်ထပ် k steps ကိုပဲ backpropagate လုပ်ပါတယ်။ စတင်တဲ့ အဆင့်ကို အမြဲ ပြောင်းနေတာကြောင့် step အရေအတွက်ကို အလွတ်ကျက်မိတာမျိုး (overfitting) မဖြစ်ဘဲ ဘယ် step မှာမဆို သုံးနိုင်တဲ့ update စည်းမျဉ်းကို သင်ယူနိုင်ပါတယ်။',
    sectionId: 'sec-extrapolation',
    sectionLabel: '06 · Depth Extrapolation',
    sectionLabelMy: '06 · Depth Extrapolation',
    refId: 'bansal2022',
    aliases: ['progressive detached training'],
  },
  {
    id: 'fixed-point',
    term: 'Fixed point',
    symbol: 'h^* = f_\\theta(h^*, x_0)',
    definition:
      'A hidden state that remains unchanged under another pass of the shared block (‖hₜ − hₜ₋₁‖₂ → 0). Deep Equilibrium Models solve for this state explicitly, whereas unrolled looped networks need not converge to one.',
    definitionMy:
      'မျှဝေသုံးတဲ့ block ကို နောက်တစ်ကြိမ် ထပ်ဖြတ်သန်းလိုက်ရင်တောင် ပြောင်းလဲမှု မရှိတော့တဲ့ hidden state (‖hₜ − hₜ₋₁‖₂ → 0) ဖြစ်ပါတယ်။ Deep Equilibrium Model တွေက ဒီ state ကို တိုက်ရိုက် ရှာယူကြပေမဲ့ unrolled looped network တွေကတော့ fixed point ဆီ မဖြစ်မနေ ရောက်သွားဖို့ မလိုပါဘူး။',
    sectionId: 'sec-extrapolation',
    sectionLabel: '06 · Depth Extrapolation',
    sectionLabelMy: '06 · Depth Extrapolation',
    refId: 'bai2019',
  },
  {
    id: 'linear-ray-drift',
    term: 'Linear ray drift',
    definition:
      'A regime in which the residual update norm ‖Δhₜ‖₂ remains roughly constant across passes while the state norm ‖hₜ‖₂ grows linearly with t. The relative ratio ‖Δhₜ‖ / ‖hₜ‖ decays as 1/t even though updates never vanish, and unnormalized x₀ recall becomes diluted as ‖hₜ‖₂ grows.',
    definitionMy:
      'residual update norm ‖Δhₜ‖₂ က pass တွေတစ်လျှောက် ကိန်းသေနီးပါး ဖြစ်နေချိန်မှာ state norm ‖hₜ‖₂ ကတော့ t နဲ့အမျှ မျဉ်းဖြောင့်အတိုင်း ဆက်ကြီးနေတဲ့ အခြေအနေ ဖြစ်ပါတယ်။ update တွေ လုံးဝ မရပ်သွားပေမဲ့ အချိုး ‖Δhₜ‖ / ‖hₜ‖ က 1/t အတိုင်း ကျဆင်းသွားပြီး၊ normalize မလုပ်ထားတဲ့ x₀ recall ကလည်း ‖hₜ‖₂ ကြီးလာတာနဲ့အမျှ အားလျော့သွားပါတယ်။',
    sectionId: 'sec-extrapolation',
    sectionLabel: '06 · Depth Extrapolation',
    sectionLabelMy: '06 · Depth Extrapolation',
    aliases: ['fixed-point illusion'],
  },
  {
    id: 'linear-cka',
    term: 'Linear CKA',
    definition:
      'Centered Kernel Alignment measures how closely two feature representations preserve pairwise similarity across a batch of images. Scores range from 0 (unrelated) to 1 (identical up to orthogonal rotation and uniform scaling).',
    definitionMy:
      'Centered Kernel Alignment (CKA) က ပုံအစုတစ်ခုအပေါ် feature representation နှစ်ခုရဲ့ အချင်းချင်း တူညီမှုပုံစံ ဘယ်လောက် ကိုက်ညီလဲဆိုတာ တိုင်းတာပေးပါတယ်။ ရမှတ်က 0 (လုံးဝ မဆက်စပ်) ကနေ 1 (orthogonal rotation နဲ့ အချိုးတူ scaling ကလွဲရင် ထပ်တူညီ) အထိ ရှိပါတယ်။',
    sectionId: 'sec-extrapolation',
    sectionLabel: '06 · Depth Extrapolation',
    sectionLabelMy: '06 · Depth Extrapolation',
    refId: 'kornblith2019',
    aliases: ['CKA'],
  },
  {
    id: 'batchnorm-trap',
    term: 'Shared BatchNorm',
    definition:
      'Reusing one BatchNorm2d layer across every pass averages running means and variances across both early and late feature distributions. At evaluation time, those pooled statistics mismatch individual passes and degrade accuracy.',
    definitionMy:
      'BatchNorm2d layer တစ်ခုတည်းကို pass တိုင်းမှာ မျှဝေသုံးလိုက်ရင် စောစောပိုင်းနဲ့ နောက်ပိုင်း feature distribution တွေရဲ့ running mean နဲ့ variance တွေကို ရောနှောပျမ်းမျှ ယူမိသွားပါတယ်။ evaluation အချိန်မှာ အဲဒီ ရောနေတဲ့ mean နဲ့ variance တန်ဖိုးတွေက pass တစ်ခုချင်းစီနဲ့ မကိုက်ညီတော့တဲ့အတွက် accuracy ကျဆင်းသွားပါတယ်။',
    sectionId: 'sec-traps',
    sectionLabel: '07 · Efficiency & Ablations',
    sectionLabelMy: '07 · Efficiency နဲ့ Ablations',
    refId: 'ioffe2015',
    aliases: ['shared batchnorm trap'],
  },
  {
    id: 'flops',
    term: 'FLOPs',
    definition:
      'Floating-point operations executed in one forward pass. Running one block for 8 passes keeps parameter count near 1× while incurring roughly 8× the block compute.',
    definitionMy:
      'forward pass တစ်ကြိမ်မှာ တွက်ချက်ရတဲ့ floating-point လုပ်ဆောင်ချက် အရေအတွက် ဖြစ်ပါတယ်။ block တစ်ခုကို 8 passes လည်ပတ်ရင် parameter အရေအတွက်က 1× နီးပါးပဲ ရှိနေပေမဲ့ block ရဲ့ တွက်ချက်မှု စရိတ်ကတော့ 8× လောက် ကုန်ကျပါတယ်။',
    sectionId: 'sec-traps',
    sectionLabel: '07 · Efficiency & Ablations',
    sectionLabelMy: '07 · Efficiency နဲ့ Ablations',
  },
  {
    id: 'translation-equivariance',
    term: 'Translation equivariance',
    definition:
      'A property of convolutions in which shifting the input grid shifts the output feature map by the same offset under the same kernel weights. Because the weights do not depend on grid dimensions, the learned update runs unchanged on larger unseen mazes.',
    definitionMy:
      'input grid ကို နေရာရွှေ့လိုက်ရင် တူညီတဲ့ kernel weight တွေအောက်မှာ output feature map လည်း အဲဒီအကွာအဝေးအတိုင်း လိုက်ရွေ့သွားတဲ့ convolution ရဲ့ ဂုဏ်သတ္တိ ဖြစ်ပါတယ်။ weight တွေက grid အရွယ်အစားပေါ် မမှီခိုတဲ့အတွက် သင်ယူထားတဲ့ update ကို မမြင်ဖူးသေးတဲ့ ပိုကြီးတဲ့ maze တွေပေါ်မှာလည်း မပြောင်းလဲဘဲ တိုက်ရိုက် run နိုင်ပါတယ်။',
    sectionId: 'sec-mazes',
    sectionLabel: '08 · 2D Maze Solver',
    sectionLabelMy: '08 · 2D Maze ဖြေရှင်းခြင်း',
    refId: 'schwarzschild2021',
    aliases: ['translation-equivariant'],
  },
  {
    id: 'pre-norm-inject',
    term: 'Pre-normalized recall',
    symbol: '[\\mathrm{LN}(h_{t-1}),\\, \\mathrm{LN}(x_0)]',
    definition:
      'Normalizing the recycled hidden state hₜ₋₁ and the stem features x₀ separately with LayerNorm before concatenation. Separate normalization keeps x₀ at fixed relative scale even when ‖hₜ‖₂ grows over many passes.',
    definitionMy:
      'concatenate မလုပ်ခင် ပြန်သုံးတဲ့ hidden state hₜ₋₁ နဲ့ stem feature x₀ တို့ကို LayerNorm နဲ့ သီးခြားစီ normalize လုပ်ပေးတဲ့ နည်းလမ်း ဖြစ်ပါတယ်။ သီးခြားစီ normalize လုပ်ထားတဲ့အတွက် pass တွေများလာလို့ ‖hₜ‖₂ ကြီးလာရင်တောင် x₀ ရဲ့ နှိုင်းယှဉ်အချိုးအစားက တည်ငြိမ်နေပါတယ်။',
    sectionId: 'sec-extrapolation',
    sectionLabel: '06 · Depth Extrapolation',
    sectionLabelMy: '06 · Depth Extrapolation',
  },
  {
    id: 'vision-transformer',
    term: 'Vision Transformer (ViT)',
    definition:
      'An isotropic image architecture that splits an image into non-overlapping patches, projects each patch to a token vector, adds positional embeddings, and applies multi-head self-attention plus channel MLPs.',
    definitionMy:
      'ပုံကို မထပ်တဲ့ patch တွေအဖြစ် ပိုင်း၊ patch တစ်ခုစီကို token vector အဖြစ် ပြောင်း၊ positional embedding ပေါင်းပြီး multi-head self-attention နဲ့ channel MLP တွေကို ဆက်တိုက် အသုံးပြုတဲ့ isotropic image architecture တစ်ခု ဖြစ်ပါတယ်။',
    sectionId: 'sec-fold',
    sectionLabel: '01 · Shared Weights',
    sectionLabelMy: '01 · Weight မျှဝေသုံးခြင်း',
    refId: 'dosovitskiy2020',
    aliases: ['ViT', 'ViTs'],
  },
  {
    id: 'pyramidal-cnn',
    term: 'Pyramidal CNN',
    definition:
      'A multi-stage convolutional network (such as ResNet) that halves spatial resolution and doubles channel width between stages. Because feature shapes change between stages, weight sharing applies only inside each stage.',
    definitionMy:
      'stage တစ်ခုကနေ တစ်ခုကို ကူးတိုင်း spatial အရွယ်အစားကို တစ်ဝက်လျှော့ပြီး channel အကျယ်ကို နှစ်ဆတိုးသွားတဲ့ (ResNet လို) multi-stage convolutional network ဖြစ်ပါတယ်။ stage တွေကြားမှာ feature အရွယ်အစား ပြောင်းနေတဲ့အတွက် weight မျှဝေသုံးတာကို stage တစ်ခုချင်းစီ အတွင်းမှာပဲ လုပ်နိုင်ပါတယ်။',
    sectionId: 'sec-rf',
    sectionLabel: '02 · Receptive Field',
    sectionLabelMy: '02 · Receptive Field',
    refId: 'he2016',
    aliases: ['pyramidal CNNs', 'ResNet'],
  },
  {
    id: 'layernorm',
    term: 'LayerNorm',
    symbol: '\\frac{x - \\mu}{\\sqrt{\\sigma^2 + \\epsilon}}',
    definition:
      'Per-sample normalization across channels at each spatial position. Because it computes mean and variance on each forward call with no running batch buffers, one shared LayerNorm stays valid at every pass.',
    definitionMy:
      'spatial နေရာတစ်ခုချင်းစီမှာ နမူနာပုံ (sample) တစ်ခုချင်းစီအလိုက် channel တွေကို normalize လုပ်တဲ့ နည်းလမ်း ဖြစ်ပါတယ်။ running batch buffer တွေ မသိမ်းဘဲ forward call တိုင်းမှာ mean နဲ့ variance ကို ချက်ချင်း တွက်ယူတာကြောင့် မျှဝေသုံးတဲ့ LayerNorm တစ်ခုတည်းက pass တိုင်းမှာ မှန်ကန်စွာ အလုပ်လုပ်ပါတယ်။',
    sectionId: 'sec-traps',
    sectionLabel: '07 · Efficiency & Ablations',
    sectionLabelMy: '07 · Efficiency နဲ့ Ablations',
    refId: 'ba2016',
    aliases: ['Layer Normalization', 'LN'],
  },
  {
    id: 'skip-connection',
    term: 'Skip connection',
    symbol: 'h_t = h_{t-1} + \\Delta_t',
    definition:
      'An additive shortcut that carries the previous hidden state forward around a block. With the shortcut in place, each pass computes an incremental residual update.',
    definitionMy:
      'block တစ်ခုကို ကျော်ဖြတ်ပြီး ရှေ့ hidden state ကို တိုက်ရိုက် ဖြတ်သယ်ပြီး ပေါင်းထည့်ပေးတဲ့ shortcut (additive shortcut) ဖြစ်ပါတယ်။ ဒီ shortcut ပါဝင်တဲ့အတွက် pass တစ်ခုစီက တဖြည်းဖြည်း ထပ်ဖြည့်ပေးတဲ့ residual update ကိုပဲ တွက်ရပါတယ်။',
    sectionId: 'sec-fold',
    sectionLabel: '01 · Shared Weights',
    sectionLabelMy: '01 · Weight မျှဝေသုံးခြင်း',
    refId: 'he2016',
    aliases: ['residual connection', 'residual update'],
  },
  {
    id: 'channel-mlp',
    term: 'Channel MLP',
    definition:
      'A two-layer pointwise feed-forward network (1×1 expansion, GELU activation, 1×1 projection) applied independently at every spatial location to mix features across channels.',
    definitionMy:
      'spatial နေရာတစ်ခုချင်းစီမှာ သီးခြားစီ အသုံးပြုပြီး channel တွေကြားက feature တွေကို ရောနှောပေးတဲ့ နှစ်လွှာပါ pointwise feed-forward network (1×1 ချဲ့၊ GELU activation၊ 1×1 ပြန်ချုံ့) ဖြစ်ပါတယ်။',
    sectionId: 'sec-kernel',
    sectionLabel: '03 · Repeated Filters',
    sectionLabelMy: '03 · Filter ထပ်သုံးခြင်း',
    refId: 'liu2022',
    aliases: ['MLP', 'pointwise MLP'],
  },
  {
    id: 'global-avg-pool',
    term: 'Global average pooling',
    symbol: '\\frac{1}{HW}\\sum_{y,x} h_T[y,x]',
    definition:
      'Averaging the final feature map across all spatial coordinates (y, x) into one channel vector before the linear classification head.',
    definitionMy:
      'linear classification head ဆီ မပို့ခင် နောက်ဆုံး feature map ရဲ့ spatial coordinate (y, x) အားလုံးကို ပျမ်းမျှပြန်ယူပြီး channel vector တစ်ခုတည်းအဖြစ် စုစည်းပေးတဲ့ လုပ်ဆောင်ချက် ဖြစ်ပါတယ်။',
    sectionId: 'sec-microscope',
    sectionLabel: '04 · CNN vs. ViT',
    sectionLabelMy: '04 · CNN နဲ့ ViT',
    aliases: ['global pooling'],
  },
  {
    id: 'inductive-bias',
    term: 'Inductive bias',
    definition:
      'Structural constraints built into an architecture that favor specific functions before training begins. Local convolutions assume spatial locality and translation equivariance, whereas self-attention starts with all-to-all patch connectivity.',
    definitionMy:
      'လေ့ကျင့်မှု မစခင်ကတည်းက architecture ထဲမှာ တည်ဆောက်ထားပြီးသား ကန့်သတ်ချက်တွေ ဖြစ်ပါတယ်။ local convolution တွေက အနီးနား ဆက်စပ်မှုနဲ့ translation equivariance ကို အခြေခံထားပြီး self-attention ကတော့ စကတည်းက patch အားလုံး အချင်းချင်း ချိတ်ဆက်ထားတဲ့ ပုံစံနဲ့ စပါတယ်။',
    sectionId: 'sec-microscope',
    sectionLabel: '04 · CNN vs. ViT',
    sectionLabelMy: '04 · CNN နဲ့ ViT',
    aliases: ['inductive biases'],
  },
  {
    id: 'imagenette',
    term: 'Imagenette',
    definition:
      'A 10-class subset of ImageNet curated by fast.ai (9,469 training images and 3,925 validation images) resized here to 128×128 for the Act 1 classification benchmarks.',
    definitionMy:
      'fast.ai က ရွေးထုတ်ထားတဲ့ ImageNet ရဲ့ class 10 ခုပါ အစုငယ် (training ပုံ 9,469 နဲ့ validation ပုံ 3,925) ဖြစ်ပါတယ်။ Act 1 classification benchmark တွေအတွက် ဒီနေရာမှာ 128×128 အရွယ်အစား ပြောင်းပြီး သုံးထားပါတယ်။',
    sectionId: 'sec-fold',
    sectionLabel: '01 · Shared Weights',
    sectionLabelMy: '01 · Weight မျှဝေသုံးခြင်း',
    refId: 'imagenette',
  },
  {
    id: 'onnx-wasm',
    term: 'ONNX Runtime WebAssembly',
    definition:
      'A browser execution engine that runs exported ONNX computation graphs locally on the CPU via WebAssembly. In Sections 05 and 08, split stem, step, and head graphs execute live edits per pass.',
    definitionMy:
      'ထုတ်ယူထားတဲ့ ONNX computation graph တွေကို WebAssembly ကတစ်ဆင့် browser ရဲ့ CPU ပေါ်မှာ တိုက်ရိုက် run ပေးတဲ့ execution engine ဖြစ်ပါတယ်။ အခန်း 05 နဲ့ 08 မှာ ခွဲထားတဲ့ stem၊ step နဲ့ head graph တွေက pass တိုင်းရဲ့ လက်တွေ့ ပြုပြင်မှုတွေကို တိုက်ရိုက် တွက်ပြပါတယ်။',
    sectionId: 'sec-surgery',
    sectionLabel: '05 · Live Interventions',
    sectionLabelMy: '05 · လက်တွေ့ ဝင်ရောက်စမ်းခြင်း',
    refId: 'onnxruntime',
    aliases: ['ONNX', 'WebAssembly'],
  },
  {
    id: 'chebyshev-distance',
    term: 'Chebyshev distance',
    symbol: '\\max(|\\Delta y|, |\\Delta x|)',
    definition:
      'The maximum coordinate offset between two grid cells along either axis. A 5×5 convolution widens a feature cell by 2 units in Chebyshev distance on every pass.',
    definitionMy:
      'grid cell နှစ်ခုကြားက ဝင်ရိုးတစ်ခုချင်းစီအလိုက် အများဆုံး coordinate ကွာဟချက် ဖြစ်ပါတယ်။ 5×5 convolution တစ်ကြိမ်ဖြတ်တိုင်း feature cell တစ်ခုရဲ့ ဧရိယာက Chebyshev distance အရ 2 ယူနစ်စီ ကျယ်သွားပါတယ်။',
    sectionId: 'sec-rf',
    sectionLabel: '02 · Receptive Field',
    sectionLabelMy: '02 · Receptive Field',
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
