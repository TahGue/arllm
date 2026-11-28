# Efficient non-transformer / hybrid sequence models, low-bit training, distillation, adaptive compute, and memory layers for a small (25M) Arabic LM on one RTX 4090 (Windows)

Note on sourcing: claims marked [verified this session] came from search results or pages fetched during this research (Nov 2026). Claims marked [prior knowledge, not re-fetched] cite well-known arXiv IDs from the researcher's background knowledge. Their links are given, but the specific numbers were not re-checked this session, and the report writer should treat them as lower confidence.

Project context, so the notes make sense: arllm is a 25M-parameter transformer over word slots (256 words of context) with a char-level baseline (1536 chars). It trains on 20M words of diacritized classical Arabic, on one RTX 4090 with 24 GB, under Windows and PyTorch.

---

## Q1. RWKV (Bo Peng / BlinkDL, community group): versions, small-model performance vs transformers, and pure-PyTorch code

### Takeaway
RWKV-7 "Goose" (arXiv March 2025) is a generalized delta-rule RNN. It gets 3B-scale SoTA multilingual results with fewer tokens, and it ships small checkpoints from 0.19B upward. RWKV-8 adds "ROSA", a suffix-automaton exact-match retrieval mechanism. For Windows plus one 4090, the practical routes are nanoRWKV, the simplified RWKV-7 trainer, or the fla-org RWKV7 layer (which needs Triton).

### Cited Findings
- RWKV-7 "Goose" is arXiv:2503.14456. It was submitted 18 Mar 2025 (v2 30 Mar 2025), and Bo Peng plus 17 co-authors wrote it. Mechanism: "a newly generalized formulation of the delta rule with vector-valued gating and in-context learning rates, as well as a relaxed value replacement rule." It decouples the keys used for removing from and adding to the state. [verified this session] — [arXiv](https://arxiv.org/abs/2503.14456); [EleutherAI blog](https://www.eleuther.ai/papers-blog/rwkv-7-goose-with-expressive-dynamic-state-evolution)
- The paper claims RWKV-7 can do state tracking and recognize all regular languages while keeping parallel training. It argues this exceeds Transformers under standard complexity conjectures (TC0). [verified this session] — [arXiv](https://arxiv.org/abs/2503.14456)
- The 2.9B model reaches a new 3B SoTA on multilingual tasks and matches 3B SoTA on English, despite training on far fewer tokens than Qwen2.5, Llama-3.2, and SmolLM2. Released checkpoints: four RWKV-7 World v3 models from 0.19B to 2.9B, plus three RWKV-7 Pile models. [verified this session] — [arXiv PDF](https://arxiv.org/pdf/2503.14456)
- A community commenter (not the authors) says RWKV-7 models trained at 4k context retain memory well only up to about 8k–16k and then forget sharply. [verified this session] — [HF papers page](https://huggingface.co/papers/2503.14456)
- RWKV-8 "ROSA" (Rapid Online Suffix Automaton) was described by Bo Peng on rwkv.com in 2025. It gives lossless, infinite-range exact sequence matching that complements RWKV-7's learned recurrence. Hidden states are 1-bit binarized (positive maps to 1). A suggested layout is about 4 RWKV-7 blocks to 1 ROSA block. These details come from secondary sources, and the original BlinkDL post was not retrieved. [verified this session, secondary] — [aabbdev/rosa](https://github.com/aabbdev/rosa); [aegir docs](https://zndx.github.io/aegir/architecture/rosa.html)
- A 56M-parameter community model, FWKV-ROSA, combines an RWKV-style leaky integrator with the ROSA copy signal. This is a tiny-scale data point but not a benchmark. [verified this session] — [HF FWKV-ROSA](https://huggingface.co/FWKV/FWKV-ROSA)
- ROSA-Tuning (arXiv:2602.02499, Feb 2026) applies suffix-matching retrieval to pretrained models for long context. [verified this session] — [arXiv](https://arxiv.org/html/2602.02499)
- On pure-PyTorch code: the RWKV-LM README points to nanoRWKV, which "does not require custom CUDA kernel to train, works for any GPU/CPU". The repo also has RWKV-v7/train_temp/rwkv7_train_simplified.py, a slower simplified demo. The README stresses that correct initialization and PreLN LayerNorm matter. [verified this session] — [BlinkDL/RWKV-LM](https://github.com/BlinkDL/RWKV-LM)
- The PyPI rwkv-trainer package has an RWKV-7 pure-PyTorch fallback, enabled by an environment variable, for systems where CUDA extensions won't compile. Community HF conversions of RWKV-7 (0.1B to 2.9B) have a portable PyTorch inference path, and their optional Triton kernels engage only on CUDA. [verified this session] — [rwkv-trainer](https://pypi.org/project/rwkv-trainer/); [rwkv7-0.1b-hf](https://huggingface.co/Hakureirm/rwkv7-0.1b-hf)
- The original RWKV paper (arXiv:2305.13048, May 2023) has an enwik8 appendix with bits-per-character for small RWKV variants. This makes RWKV one of the few linear-RNN families with published char-level numbers. [verified this session that the appendix exists; numbers not extracted] — [arXiv PDF](https://arxiv.org/pdf/2305.13048)
- fla-org/flash-linear-attention includes RWKV6 (2024) and RWKV7 (2025) layers in Triton. [verified this session] — [fla repo](https://github.com/fla-org/flash-linear-attention)

### Inferences
- For a 25M char-level model at 1536 to several thousand characters, RWKV-7 is a strong candidate. Its O(1)-per-step state removes the quadratic cost that hurts char-level transformers, and its delta-rule state handles in-context recall better than RWKV-4/5.
- Windows path: start with nanoRWKV or a hand-written chunked/recurrent WKV-7 in PyTorch (slow but correct). Move to fla's RWKV7 under triton-windows only if speed matters.
- ROSA's exact suffix matching fits diacritized classical Arabic well, since the text has many repeated formulaic phrases (isnad chains, Qur'anic quotations). A cheap experiment is to add one ROSA-style block to a char-level RWKV-7.

### Gaps
- No published head-to-head of RWKV-7 vs. a transformer at 10–50M parameters was found. The smallest official checkpoint is 0.19B.
- The enwik8 BPC numbers in the RWKV-4 appendix were not extracted.
- Whether there is an "RWKV-8 paper" or a later version beyond ROSA (for example any 2026 "RWKV-8/9") was not confirmed. The ROSA details come from secondary sources.

---

## Q2. Mamba / Mamba-2 / Mamba-3, Gated DeltaNet, xLSTM, RetNet, GLA, Based, Hyena, and hybrids: which fit 10–100M parameters, especially at char level? Is there evidence from the fla-org library?

### Takeaway
The 2025–2026 consensus at the frontier is a delta-rule linear layer (Gated DeltaNet, or its channel-gated variant KDA) interleaved about 3:1 with full attention. Qwen3-Next and Kimi Linear both use this pattern, and Mamba-3 (ICLR 2026) is now competitive with or slightly ahead of Gated DeltaNet at 1.5B. At char level, MambaByte shows SSMs reach byte-level Transformer loss with less than 1/3 of the compute. No source gives a clean 10–100M char-level comparison of all families, so arllm would have to run that sweep itself, which fla makes cheap if Triton works.

### Cited Findings
**Gated DeltaNet**
- "Gated Delta Networks: Improving Mamba2 with Delta Rule" by Songlin Yang, Jan Kautz, and Ali Hatamizadeh (NVIDIA/MIT) is arXiv:2412.06464, from 9 Dec 2024, published at ICLR 2025. It combines gating (fast forgetting) with the delta rule (targeted overwrite). It also proposes hybrids with sliding-window attention or Mamba2 layers. [verified this session] — [arXiv](https://arxiv.org/abs/2412.06464); [ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/4904fad153f6434a7bcf04465d4be2cc-Abstract-Conference.html)

**Mamba-3**
- "Mamba-3: Improved Sequence Modeling using State Space Principles" is arXiv:2603.15569, from 16 Mar 2026, and an ICLR 2026 oral. It has three main changes. First, "exponential-trapezoidal" discretization, which with B/C bias terms can replace the short causal conv. Second, a complex-valued state that works like data-dependent RoPE and solves state-tracking/arithmetic tasks that Mamba-2 cannot. Third, a MIMO variant. [verified this session] — [arXiv](https://arxiv.org/abs/2603.15569); [ICLR 2026 oral](https://iclr.cc/virtual/2026/oral/10010353); [Tri Dao blog part 2](https://tridao.me/blog/2026/mamba3-part2/)
- At 1.5B, the abstract reports +0.6 points average downstream accuracy over the next best model (Gated DeltaNet), and MIMO adds another +1.2 (total +1.8). The OpenReview text and news coverage give different margins, so the figures conflict and should be checked in the paper. Mamba-3 MIMO with state size 64 matches Mamba-2 perplexity at state size 128. [verified this session; sources conflict on margins] — [arXiv](https://arxiv.org/abs/2603.15569); [OpenReview PDF](https://openreview.net/pdf/09c67b76b7d1ad254ea30eeba839b8592de9bd78.pdf); [36kr](https://eu.36kr.com/en/p/3729245598514561)
- fla-org lists Mamba3 among its 2026 additions. [verified this session] — [fla repo](https://github.com/fla-org/flash-linear-attention)

**Char/byte level evidence**
- MambaByte (Wang et al., Cornell; arXiv:2401.13660, Jan 2024; COLM 2024) is a token-free Mamba on raw bytes. On PG19 with 8,192-byte contexts it "reaches Transformer loss in less than one-third of the compute budget", and it is competitive with subword Transformers. Speculative decoding with subword drafting gives a 2.6x inference speedup. [verified this session] — [arXiv](https://arxiv.org/abs/2401.13660)
- No 2024–2025 head-to-head of xLSTM, Mamba, RWKV, and GLA on char-level enwik8 at matched small scale was found. [verified this session, as absence] — search results as above; [xLSTM](https://arxiv.org/pdf/2405.04517)

**xLSTM**
- xLSTM (Beck, Hochreiter et al., NXAI/JKU; arXiv:2405.04517, May 2024) has sLSTM (scalar memory, exponential gating) and mLSTM (matrix memory, parallelizable). Its comparisons to Llama, Mamba, and RWKV-4 use perplexity at up to 1.3B parameters and 300B tokens, not char level. xLSTM 7B (arXiv:2503.13427, Mar 2025) reports competitive downstream results with faster inference than Llama/Mamba. [verified this session] — [xLSTM](https://arxiv.org/pdf/2405.04517); [xLSTM 7B](https://arxiv.org/html/2503.13427v1)

**Hybrids (Chinese labs)**
- Qwen3-Next 80B-A3B (Alibaba, 2025) has 48 layers as 12 repeats of [3 Gated DeltaNet + 1 Gated Attention], that is 36 linear and 12 softmax layers. [verified this session, secondary analysis] — [Raschka hybrid attention gallery](https://sebastianraschka.com/llm-architecture-gallery/hybrid-attention/)
- Kimi Linear (Moonshot AI; arXiv:2510.26692, Oct/Nov 2025) introduces Kimi Delta Attention (KDA). KDA is Gated DeltaNet with a channel-wise forget gate, where each feature dimension has its own decay, instead of a head-wise gate. KDA is interleaved with gated MLA in a uniform 3:1 ratio, and Raschka counts 20 KDA and 7 MLA layers. The authors claim it beats full MLA under an identical recipe, with up to 75% less KV cache and up to 6x decode throughput at 1M context. These are the authors' figures without independent replication. [verified this session] — [arXiv](https://arxiv.org/abs/2510.26692); [Raschka](https://sebastianraschka.com/llm-architecture-gallery/hybrid-attention/)
- fla integrated Gated DeltaNet for Qwen3-Next and includes KDA (Kimi Linear) among its 2025 models. [verified this session] — [fla repo](https://github.com/fla-org/flash-linear-attention)
- MiniMax-01 (MiniMax, Shanghai; arXiv:2501.08313, Jan 2025) uses "lightning attention", a linear attention, with one softmax layer per 8 layers (7:1). [prior knowledge, not re-fetched] — [arXiv](https://arxiv.org/abs/2501.08313)
- Samba (Microsoft; arXiv:2406.07522, Jun 2024) interleaves Mamba, sliding-window attention, and MLP layers. Hymba (NVIDIA; arXiv:2411.13676, Nov 2024) puts attention heads and SSM heads in parallel within a layer, plus meta tokens, with small checkpoints (125M/350M/1.5B). Jamba (AI21; arXiv:2403.19887) and Zamba (Zyphra; arXiv:2405.16712) are Mamba+attention hybrids at multi-billion scale. [prior knowledge, not re-fetched] — [Samba](https://arxiv.org/abs/2406.07522); [Hymba](https://arxiv.org/abs/2411.13676); [Jamba](https://arxiv.org/abs/2403.19887); [Zamba](https://arxiv.org/abs/2405.16712)

**Older linear families (2023–2024)**
- RetNet (MSRA; arXiv:2307.08621, Jul 2023), GLA (Yang et al.; arXiv:2312.06635, Dec 2023), Based (Arora et al., Hazy Research; arXiv:2402.18668, Feb 2024; Taylor-feature linear attention plus sliding window, aimed at the recall-throughput tradeoff), and Hyena (arXiv:2302.10866, Feb 2023; long convolutions) are all superseded at frontier labs by delta-rule and gated-SSM layers. [prior knowledge, not re-fetched] — [RetNet](https://arxiv.org/abs/2307.08621); [GLA](https://arxiv.org/abs/2312.06635); [Based](https://arxiv.org/abs/2402.18668); [Hyena](https://arxiv.org/abs/2302.10866)

**fla-org library evidence**
- fla supports RetNet, HGRN/HGRN2, GLA, Based, Rebased, DeltaNet, RWKV6/7, Mamba2, GSA, Gated DeltaNet, KDA, Samba, MesaNet, FoX, PaTH, DeltaProduct, Log-Linear Attention, Comba, and the 2026 additions (Mamba3, Gated DeltaNet 2, and others). [verified this session] — [fla repo](https://github.com/fla-org/flash-linear-attention)
- The README's benchmarks are kernel timings only (on GB200) and include no perplexity tables. At B=1, T=8192, H=96, D=128, forward+backward takes retention 2.6 ms, GDN 4.7 ms, GLA 7.7 ms, and FlashAttention2 15.4 ms. Perplexity evaluation is via `python -m evals.ppl`. [verified this session] — [fla repo](https://github.com/fla-org/flash-linear-attention)
- Install: `pip install flash-linear-attention[cuda]`. A bare install pulls in neither torch nor triton. Benchmarks used PyTorch 2.9.0 with CUDA 12.9. The README has no Windows notes, and no pure-PyTorch fallback was documented on the page. [verified this session] — [fla repo](https://github.com/fla-org/flash-linear-attention)

**Windows compatibility**
- triton-windows (now under the triton-lang organization) is pip-installable as `triton-windows`. Guides advise pinning it (for example `<3.8` for Triton 3.7) to avoid breaking PyTorch. [verified this session] — [triton-windows](https://github.com/woct0rdho/triton-windows); [triton-lang releases](https://github.com/triton-lang/triton-windows/releases)
- mamba-ssm has community prebuilt Windows wheels (for example 2.2.4 for Python 3.10). Source builds work by switching the Triton dependency to triton-windows, setting MAMBA_FORCE_BUILD, and using `--no-build-isolation`. Older triton-windows versions break Mamba2. [verified this session] — [AI-windows-whl](https://github.com/wildminder/AI-windows-whl); [CSDN guide (Chinese)](https://gitcode.csdn.net/6aa0dd2e1a35784c842081e4.html)
- No confirmation was found that fla installs cleanly on Windows. [verified this session, as absence]

### Inferences
- Best bets at 10–100M parameters for arllm, in priority order: (1) Gated DeltaNet or KDA, with optional 3:1 SWA/full-attention hybrid layers. (2) RWKV-7, which is closely related (a generalized delta rule). (3) Mamba-2/3. The delta-rule families have the strongest associative-recall story, which matters at char level, where the model must copy words seen hundreds of characters earlier.
- At char level with 1536+ characters, a hybrid of linear layers plus 1-in-4 sliding-window or full attention is the most defensible design. It keeps exact local recall and cheap long-range state.
- Practical Windows plan: try `pip install triton-windows` plus `flash-linear-attention`. If it works, fla turns architecture comparison into a config change. If not, fla's ops typically have naive recurrent PyTorch references, but this was not verified here.

### Gaps
- No small-scale (10–100M) char-level benchmark comparing these families was found. The fla README has no perplexity tables.
- Small-scale numbers for Hymba-125M, Samba, Zamba, and Based were not re-verified this session.
- fla's Windows status and the existence of pure-PyTorch fallbacks were not confirmed.

---

## Q3. BitNet b1.58 and ternary training at small scale: does it hurt at 25M?

### Takeaway
At 25M parameters, ternary training is feasible but not free. "BitNet b1.58 Reloaded" (100K–48M parameters) finds 1.58-bit can match 16-bit on small networks, often with a larger hidden size. The original paper and the 2B4T model show parity only at larger scales. For arllm it is a memory/inference curiosity, not a quality win.

### Cited Findings
- BitNet b1.58 (Ma et al., MSRA; arXiv:2402.17764, Feb 2024) uses ternary {-1,0,1} weights with absmean scaling. It claims to match FP16/BF16 at the same size and tokens and to follow a similar scaling law. Its smallest models are well above 100M. [verified this session] — [HF papers](https://huggingface.co/papers/2402.17764)
- "BitNet b1.58 Reloaded" (Nielsen and Schneider-Kamp; arXiv:2407.09527, Jul 2024) studies small language and vision models from 100K to 48M parameters. It introduces a median-based (instead of mean) quantization variant and reports that 1.58-bit can reach performance similar to 16-bit even on these small networks, with scaling relations between 16-bit and 1.58-bit. [verified this session] — [arXiv](https://arxiv.org/abs/2407.09527v1)
- A follow-up, "When are 1.58 bits enough?" (arXiv:2411.05882), studies BitNet quantization bottom-up at small scale. [verified this session, title only] — [arXiv](https://arxiv.org/html/2411.05882v1)
- Spectra trains ternary transformers from 99M to 3.9B. A 2025 paper notes these studies do not go below ~100M or vary architecture. [verified this session, secondary] — [search summary citing JMLR/arXiv](https://jmlr.org/papers/volume26/24-2050/24-2050.pdf)
- "Baseline Shape Decides the Verdict" (arXiv:2609.29397, 2026) re-examines ternary LMs down to 60K parameters. It finds that the verdict depends on baseline shape and that the best shape at one budget can be the worst at another. The researcher could not verify this ID independently. [verified this session, low confidence] — [arXiv PDF](https://arxiv.org/pdf/2609.29397)
- BitNet b1.58 2B4T (MSRA, 2025) is an open-weights 2B model trained on 4T tokens and is competitive with full-precision models of similar size. Inference code is in microsoft/BitNet (bitnet.cpp). [verified this session] — [Wikipedia summary](https://en.wikipedia.org/wiki/1.58-bit_large_language_model); [Azure Labs](https://labs.ai.azure.com/?p=280)
- A community parameter-golf entry used BitNet b1.58 ternary weights to fit 64.5M parameters into a 15.1 MB artifact. This is not peer-reviewed. [verified this session] — [learn-parameter-golf](https://sameersegal.github.io/learn-parameter-golf/pr/139)
- BitSkip (arXiv:2510.23766, Oct 2025) studies quantization combined with early exit at about 85M parameters. [verified this session] — [arXiv](https://arxiv.org/pdf/2510.23766)

### Inferences
- Ternary training needs only a BitLinear module (fake-quant forward with a straight-through estimator) in pure PyTorch, so it runs fine on Windows. On a 4090 it gives no training speedup, because the FP master weights remain.
- At 25M parameters the training cost is low, so the main use is testing whether a wider ternary model beats a narrower FP16 model at equal memory. The "Reloaded" and "Baseline Shape" findings suggest the answer depends on shape, so it should be run as a sweep.
- The embedding/output table, which is large for the word-slot model, is usually kept in high precision in BitNet. Quantizing it would likely hurt the most.

### Gaps
- No direct 25M-parameter perplexity-gap number between BF16 and b1.58 was retrieved. The "Reloaded" paper's tables were not fetched.

---

## Q4. Knowledge distillation for small LMs, especially cross-tokenizer (char teacher to word-slot student)

### Takeaway
Four main families exist. ULD uses optimal transport over sorted logits. DSKD uses dual-space projection. MultiLevelOT uses token- and sequence-level OT. ALM matches approximate likelihoods over aligned chunks. MiniPLM avoids tokenizer matching entirely through teacher-guided data reweighting. For char-to-slot distillation, the cleanest framing is likelihood matching at word boundaries: the student's word probability should equal the product of the teacher's character probabilities for that word.

### Cited Findings
- ULD, "Towards Cross-Tokenizer Distillation: the Universal Logit Distillation Loss for LLMs" (Boizard et al.; arXiv:2402.12030, Feb 2024; TMLR Jan 2025), is an optimal-transport-based logit loss that works across different vocabularies. [verified this session] — [arXiv](https://arxiv.org/abs/2402.12030v3)
- DSKD, "A Dual-Space Framework for General Knowledge Distillation of LLMs" (Zhang et al.; arXiv:2504.11426, Apr 2025; extends the 2024 DSKD), unifies teacher and student prediction heads through projectors. It supports KL, reverse KL, and on-policy KD. A critique says its projected distributions often have low accuracy. [verified this session] — [arXiv](https://arxiv.org/abs/2504.11426v1); [MultiLevelOT paper critique](https://arxiv.org/pdf/2412.14528)
- MultiLevelOT (Cui et al.; arXiv:2412.14528, AAAI 2025) aligns teacher and student logits with OT at token and sequence level. It does not assume a rigid token-to-token correspondence and beats prior cross-tokenizer KD on QA and summarization. [verified this session] — [AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/34543)
- "Universal Cross-Tokenizer Distillation via Approximate Likelihood Matching" (ALM; Minixhofer et al.; arXiv:2503.20083, Mar 2025; NeurIPS 2025) frames tokenizer transfer as self-distillation by matching likelihoods of aligned text chunks. It distils a math-specialized LLM into a small model with a different tokenizer. [verified this session] — [arXiv](https://arxiv.org/abs/2503.20083v3); [NeurIPS 2025](https://nips.cc/virtual/2025/poster/119176)
- MiniPLM (Gu et al., Tsinghua and WeChat AI; arXiv:2410.17215, Oct 2024; ICLR 2025) is KD for pre-training via offline "Difference Sampling". It up-weights corpus examples where the teacher's probability greatly exceeds a small reference model's, and drops easy or noisy ones. The teacher runs once offline, it needs no tokenizer matching, and it works across model families. Students of 200M, 500M, and 1.2B were trained from a 1.8B teacher, with a reported 2.4x reduction in data demand. Code is at thu-coai/MiniPLM. [verified this session] — [arXiv](https://arxiv.org/abs/2410.17215); [ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/ea05e4fc0299c27648c9985266abad47-Abstract-Conference.html)

### Inferences
- Char-teacher to slot-student is a special, easy case of cross-tokenizer KD, because word boundaries align exactly. The teacher's word log-probability is the sum of its char log-probabilities over the word. An exact ALM-style loss can compare that to the student's slot log-probability. A top-k "teacher distribution over candidate words" can be built by scoring the student's top-k word candidates under the char teacher. This avoids ULD's approximate OT.
- With 20M words, data is the binding constraint, so MiniPLM-style teacher-guided reweighting (Difference Sampling) is especially attractive. It is also tokenizer-agnostic, cheap, and Windows-safe.
- Expect the teacher to be data-limited too. A big char model trained on the same 20M words mostly adds smoothing ("dark knowledge"), not new facts. Multiple epochs plus KD is the standard recipe in data-limited regimes, but no source here quantifies the gain for this setup.

### Gaps
- No source specifically on char-to-word distillation, or on Arabic/morphologically rich languages, was found.
- The "2025 cross-tokenizer distillation work" beyond ALM and DSKD-v2 (for example later 2025–2026 papers) was not surveyed.

---

## Q5. Early exit, layer skip, mixture-of-depths, and adaptive computation per word

### Takeaway
At small scale, the evidence is cautionary. Early exit with a shared LM head is not advisable at about 85M parameters without per-layer heads or distillation-based exits. MoD and LayerSkip need from-scratch or extended training. For arllm, a per-word compute budget is most realistic as MoD-style token routing (top-k words per block) trained from scratch, which is cheap at 25M.

### Cited Findings
- Router-Tuning (arXiv:2410.13184, Oct 2024) notes that LayerSkip (Elhoushi et al., 2024) and MoD (Raposo et al., 2024) need from-scratch or extensive continual training. Its alternative, fine-tuning only routers on a small dataset, reports a 21% speedup with a 0.2% performance drop. [verified this session] — [arXiv](https://arxiv.org/html/2410.13184v2)
- "Tuning LMs by Mixture-of-Depths Ensemble" (Luo and Specia; arXiv:2410.13077) treats late layers as an ensemble with learned routing weights and uses the final layer as a distillation teacher. [verified this session] — [arXiv](https://arxiv.org/html/2410.13077v1)
- Balcony (EMNLP 2025) adds a single layer at each exit point on a frozen base and reports beating LayerSkip and Flextron. [verified this session] — [ACL Anthology](https://aclanthology.org/anthology-files/pdf/emnlp/2025.emnlp-main.1263.pdf)
- BitSkip (arXiv:2510.23766, Oct 2025, about 85M parameters) advises against early exit with a shared LM head at small scale and suggests per-layer heads or distillation-based exits. [verified this session] — [arXiv](https://arxiv.org/pdf/2510.23766)
- The original MoD (Raposo et al., Google DeepMind; arXiv:2404.02258, Apr 2024) routes a top-k fraction of tokens through each block and lets the rest skip via the residual. LayerSkip (Meta; arXiv:2404.16710, Apr 2024) uses layer dropout plus an early-exit loss and self-speculative decoding. [prior knowledge, not re-fetched] — [MoD](https://arxiv.org/abs/2404.02258); [LayerSkip](https://arxiv.org/abs/2404.16710)

### Inferences
- In the slot model, "hard words" (rare forms, ambiguous diacritization) could get more compute through MoD routing with a learned router, or through an ACT-style halting per slot. Both are pure PyTorch and Windows-safe. Top-k routing is non-causal at inference, so MoD needs the auxiliary causal predictor described in the paper.
- Early exit mainly speeds inference, which matters little at 25M parameters. Its training-time value is as a regularizer (LayerSkip-style).

### Gaps
- No small-scale evidence specific to per-word adaptive computation in word-level LMs was found.

---

## Q6. Test-time training / TTT layers, Titans, ATLAS, and memory layers (Meta, ByteDance UltraMem)

### Takeaway
Titans (Dec 2024) and ATLAS (May 2025) from Google make the recurrent state a small MLP updated by gradient steps at test time ("surprise"). They are conceptually close to delta-rule layers (DeltaNet is TTT with a linear model and one SGD step). Sparse memory layers (Meta 2024, ByteDance UltraMem, ICLR 2025) add huge key-value tables at almost no FLOPs and help factual recall. The slot model's word memory is a natural place to try product-key memory.

### Cited Findings
- Titans, "Learning to Memorize at Test Time" (Behrouz, Zhong, Mirrokni, Google Research), is arXiv:2501.00663, posted 31 Dec 2024 and later accepted to NeurIPS 2025. It adds a long-term neural memory module that learns what to store at test time, driven by "surprise" (the gradient of the loss). Google's Dec 2025 "Titans + MIRAS" blog generalizes the framework. [verified this session] — [arXiv](https://arxiv.org/abs/2501.00663); [Google Research blog](https://www.research.google/blog/titans-miras-helping-ai-have-long-term-memory/)
- ATLAS, "Learning to Optimally Memorize the Context at Test Time" (Behrouz et al.; arXiv:2505.23735, 29 May 2025), optimizes memory over a window of past tokens instead of only the current one. It reports about +80% accuracy at 10M-token context on BABILong over Titans. [verified this session] — [arXiv](https://arxiv.org/abs/2505.23735)
- TTT layers (Sun et al.; arXiv:2407.04620, Jul 2024) have TTT-Linear and TTT-MLP variants, where the hidden state is a model trained by self-supervised steps during the forward pass. [prior knowledge, not re-fetched] — [arXiv](https://arxiv.org/abs/2407.04620)
- "Memory Layers at Scale" (Berges et al., Meta FAIR; arXiv:2412.09764, Dec 2024) uses trainable sparse key-value lookup (product keys) that adds parameters without FLOPs. It was tested up to 128B memory parameters and 1T tokens against base models up to 8B. It reports >100% factual-QA gains and beats dense models with 2x the compute. Code is at facebookresearch/memory. [verified this session] — [arXiv](https://arxiv.org/abs/2412.09764)
- UltraMem, "Ultra-Sparse Memory Network" (ByteDance Seed; arXiv:2411.12364, Nov 2024; ICLR 2025), builds on PKM, scales to 20M memory slots, and claims to beat MoE at the same scale. ByteDance says it gives 2–6x faster inference and up to 83% lower inference cost than MoE. [verified this session] — [arXiv](https://arxiv.org/pdf/2411.12364); [ByteDance Seed blog](https://seed.bytedance.com/en/blog/seed-research-new-ultra-sparse-architecture-reduces-inference-costs-by-up-to-83-compared-to-moe)
- fla also lists MesaNet and other test-time-regression-style layers (DeltaProduct, Gated DeltaNet 2, "MemoryAttention"), which put TTT-like updates into fused kernels. [verified this session] — [fla repo](https://github.com/fla-org/flash-linear-attention)

### Inferences
- A cheap, Windows-safe experiment is a PKM/UltraMem-style memory layer (sqrt(N) product keys, top-k lookup) in one middle layer of the 25M slot model. With 20M words of training data, a 1M-slot memory could store frequent n-gram and diacritization patterns. Pure PyTorch EmbeddingBag is enough at this scale.
- Titans/ATLAS-style memories are most useful for very long context. At 256 word slots or 1536 chars they offer little over a Gated DeltaNet or RWKV-7 layer, which already implement a one-step version of test-time regression.
- Dynamic evaluation (test-time gradient steps on the whole model) is an old char-level trick, and Transformer-XL plus dynamic eval was a strong enwik8 baseline. It is a cheap eval-time experiment. [verified this session] — [Krause et al. 2019](https://arxiv.org/pdf/1904.08378)

### Gaps
- No small-scale (<100M) results for Titans, ATLAS, or memory layers were retrieved. Official Titans code availability was not confirmed, and community ports exist but were not verified.
