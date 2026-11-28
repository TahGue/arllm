# Architecture and efficiency techniques from Chinese AI labs (2023–2026), judged for a 10–100M-parameter Arabic slot LM on one RTX 4090

Context for the report writer: arllm is a 25M-param RoPE/SwiGLU/RMSNorm transformer. Each backbone position is one word (a "slot"). Inside a slot a chain of heads predicts route → pattern → root → prefix → suffix. It is trained on 20M words of Tashkeela. It reaches 1.299 val bpc, against 1.216 for a char-level LM with the same backbone. Sequences are short in positions, because one word is one position. The regime is data-limited (20M words, so under about 1 word per parameter per epoch) and well below 100M params. Most frontier attention tricks target long-context inference cost, which matters little here.

Labeling convention used below:
- **[FRONTIER]**: the evidence is from models of about 1B parameters or more.
- **[SMALL]**: there is evidence at about 300M parameters or fewer.
- **[RECALLED]**: the claim comes from my prior knowledge of a primary source. I did not re-verify its numbers in this session, so the writer should treat them as needing a check.

## Q1. DeepSeek: MLA, fine-grained and shared-expert MoE, aux-loss-free balancing, MTP, FP8, NSA, DSA, and newer work up to 2026. Which help at small scale?

### Takeaway
Almost all of DeepSeek's headline techniques save inference memory, long-context compute, or cluster communication at frontier scale. None has a published ablation below about 1B parameters that shows a quality gain. MTP is the only one that touches the training objective, and plain MTP tends to hurt models below 1B. For arllm, the most transferable DeepSeek idea is a design principle rather than a module: chain the prediction causally, with each module conditioned on the previous one's output. Sparse and compressed attention (NSA, DSA, CSA/HCA) and MLA are irrelevant at a context of a few hundred word slots.

### Cited Findings
**MLA (Multi-head Latent Attention), DeepSeek-V2, May 2024** [FRONTIER][RECALLED]
- K and V are compressed into a low-rank latent that is cached. A decoupled RoPE key carries the positional information. V2 reported a 93.3% smaller KV cache than DeepSeek 67B and claimed quality equal to or better than MHA. — [DeepSeek-V2, arXiv 2405.04434](https://arxiv.org/abs/2405.04434)
- MLA blocks QK-Norm, because the keys are never fully materialized at inference. This is why Kimi needed QK-Clip instead (see Q2). — [Kimi K2 report, arXiv 2507.20534, Jul 2025](https://arxiv.org/html/2507.20534v2)
- GLM-5 (Feb 2026) later adopted DSA and MLA. — [SGLang/vLLM DSA coverage](https://lmsys.org/blog/2025-09-29-deepseek-V32); [GLM-5 report, arXiv 2602.15763](https://arxiv.org/html/2602.15763v2)

**DeepSeekMoE: fine-grained experts plus shared experts, Jan 2024** [FRONTIER, with some sub-billion runs][RECALLED]
- Experts are split into many smaller ones, with more of them activated per token. One or more always-on shared experts absorb common knowledge. Validation began at about 2B total params; the paper reports that DeepSeekMoE 2B approaches GShard 2.9B. — [DeepSeekMoE, arXiv 2401.06066](https://arxiv.org/abs/2401.06066)

**Auxiliary-loss-free load balancing, Aug 2024** [about 1B and 3B MoE]
- A per-expert bias is added to the routing scores, but only for top-K selection. The bias is nudged up or down from each expert's recent load, so no auxiliary-loss gradient interferes with training. It was validated on MoE models of up to 3B params. The abstract says up to 200B tokens, while the conclusion mentions 1B/100B-token and 3B/300B-token runs; the paper is inconsistent here. — [arXiv 2408.15664](https://arxiv.org/pdf/2408.15664)
- A Dec 2025 theory paper recasts the method as primal-dual optimization and runs experiments on 1B-param DeepSeekMoE models. — [arXiv 2512.03915](https://arxiv.org/html/2512.03915v2)
- DeepSeek-V3 adopted it, together with a tiny sequence-wise balance loss. — [DeepSeek-V3 report, arXiv 2412.19437, Dec 2024](https://arxiv.org/pdf/2412.19437)

**Multi-token prediction (MTP), DeepSeek-V3, Dec 2024** [FRONTIER]
- V3 uses sequential MTP modules. Each module combines the previous depth's hidden state with the embedding of the next token, then runs a transformer block, so the full causal chain is kept. This differs from Meta's parallel heads. The modules share the embedding and the output head, and they can be dropped at inference or reused for speculative decoding. — [DeepSeek-V3, arXiv 2412.19437](https://arxiv.org/pdf/2412.19437)
- Small-scale evidence on MTP in general:
  - Meta (Gloeckle et al., Apr 2024): MTP models are worse than baseline for small model sizes and better at scale, with the crossover in roughly the 1B–3B range on code. — [arXiv 2404.19737](https://arxiv.org/pdf/2404.19737)
  - The same paper's toy induction experiments found that 2-token prediction greatly improved induction formation at 30M non-embedding params or below. The advantage disappeared at 100M or more. — [arXiv 2404.19737](https://arxiv.org/pdf/2404.19737)
  - KORMo (Oct 2025), 1B-scale ablation: MTP averaged 41.35 against 43.38 for NTP, about 2 points worse. — [arXiv 2510.09426](https://arxiv.org/pdf/2510.09426)
  - Aynetdinov & Akbik (BabyLM 2025): curriculum MTP, which ramps the number of future tokens, helps even 130M models under data constraints. — [ACL Anthology 2025.babylm-main.41](https://aclanthology.org/2025.babylm-main.41); [curriculum MTP, arXiv 2505.22757](https://arxiv.org/pdf/2505.22757)
  - "Predicting the Order of Upcoming Tokens" (Aug 2025): loss gets much worse for each token further ahead, which is why exact MTP is too hard for small models. It proposes a relaxed ranking objective (TOP) instead. — [arXiv 2508.19228](https://arxiv.org/pdf/2508.19228)

**FP8 mixed-precision training, DeepSeek-V3** [FRONTIER][RECALLED]
- Tile-wise (1×128) and block-wise (128×128) scaling, with FP32 accumulation promoted at intervals. The relative loss error against BF16 was reported as under 0.25%. — [DeepSeek-V3, arXiv 2412.19437](https://arxiv.org/pdf/2412.19437)

**NSA (Native Sparse Attention), Feb 2025, ACL 2025 best paper** [FRONTIER][RECALLED]
- Three branches run in parallel: compressed coarse tokens, selected fine-grained blocks, and a sliding window. A learned gate mixes them, and the design is hardware-aligned and trainable end to end. It was shown on a 27B-total MoE pretrained on 260B tokens. — [arXiv 2502.11089](https://arxiv.org/abs/2502.11089)

**DSA (DeepSeek Sparse Attention), V3.2-Exp Sep 2025 and V3.2 Dec 2025** [FRONTIER]
- A cheap "lightning indexer" (few heads, ReLU, runs in FP8) scores past tokens, and attention runs only on the top-k = 2048. It was added through continued training of V3.1-Terminus. — [DeepSeek-V3.2, arXiv 2512.02556](https://arxiv.org/pdf/2512.02556); [vLLM blog, 29 Sep 2025](https://vllm.ai/blog/2025-09-29-deepseek-v3-2)
- Reported long-context inference was 6–7× cheaper than V3.1-Terminus, and API prices were cut by about half. — [DeepLearning.AI The Batch](https://www.deeplearning.ai/the-batch/deepseek-v3-2-exp-streamlines-processing-using-a-lightning-indexer-boosting-efficiency); [TechCrunch, 29 Sep 2025](https://techcrunch.com/2025/09/29/deepseek-releases-sparse-attention-model-that-cuts-api-costs-in-half/)

**mHC (Manifold-Constrained Hyper-Connections), DeepSeek, Dec 2025 to Jan 2026, ICML 2026** [FRONTIER]
- The residual-mixing matrices of ByteDance's Hyper-Connections are projected onto doubly stochastic matrices (the Birkhoff polytope) with Sinkhorn-Knopp. This restores identity-mapping stability; unconstrained HC can amplify signals by about 3000×. — [arXiv 2512.24880](https://arxiv.org/html/2512.24880v2); [ICML 2026 / PMLR v306](https://proceedings.mlr.press/v306/xie26aa.html)
- DeepSeek V4-Pro and V4-Flash adopted mHC with 4 residual streams. — [Raschka LLM architecture gallery: mHC](https://www.sebastianraschka.com/llm-architecture-gallery/mhc/)

**DeepSeek-V4 (2026): CSA/HCA hybrid attention** [FRONTIER]
- Compressed Sparse Attention (CSA) compresses KV 4× along the sequence with softmax-gated pooling, then applies DSA top-k selection. Heavily Compressed Attention (HCA) compresses KV 128× and attends densely over the compressed blocks. Layers alternate CSA and HCA. — [HF blog "DeepSeek-V4"](https://huggingface.co/blog/deepseekv4); [DeepSeek-V4 report, arXiv 2606.19348](https://arxiv.org/pdf/2606.19348); [Raschka gallery: CSA/HCA](https://sebastianraschka.com/llm-architecture-gallery/csa-hca/)
- V4 also uses hash-routed MoE layers in the first few decoder blocks. — [NVIDIA Megatron-Bridge docs](https://docs.nvidia.com/nemo/megatron-bridge/latest/models/deepseek/deepseek-v4.html)
- Reported efficiency at 1M context is about 10% of V3.2's KV cache and about 27% of its FLOPs. These figures come from aggregators and were not confirmed from the primary text.
- "Engram", a hash-based O(1) memory, appears linked to arXiv 2601.07372. Only an unofficial aggregator connects it to V4. — [aggregator, weak](https://1011-a.github.io/reports/deepseek-v4/technical/)

### Inferences
- **MLA, NSA, DSA, CSA/HCA: skip.** arllm's sequences are short because each slot is a word, so the KV cache and attention FLOPs are already small. These methods trade a little quality for long-context speed, and the extra complexity buys nothing at 25M params.
- **MoE (fine-grained, shared expert, aux-free bias): low priority.** MoE buys more parameters per FLOP, but arllm is limited by data (20M words), not compute. More parameters with the same data mostly means overfitting. If it is tried anyway, the aux-free bias update is about 10 lines and cheap: for example 8 FFN experts of width d/2, top-2, one shared expert. A more natural place for MoE in arllm is routing FFNs by morphological route (rooted / function / spelled). That is essentially conditional computation that the model already does by hand.
- **MTP: worth a reformulated try, not the plain version.** The literature suggests plain next-k MTP hurts at 25M. But arllm's in-slot chain already is a sequential "multi-token" chain of the V3 kind (each sub-head conditioned on earlier sub-predictions). V3's design shows that the order of the chain and conditioning on the previous prediction's embedding matter. The cheapest MTP-flavored experiment is an auxiliary loss with a small weight (0.1–0.3), predicting the next word's route or root from slot t: a coarse, easy target. This is close to the curriculum and "relaxed" MTP findings that do help at 130M.
- **The intra-slot ordering problem (pattern predicted before root) is the main deficit.** Nothing in the Chinese-lab literature addresses it directly. The V3 MTP design argues for conditioning each sub-head on the embedding of the previous sub-target with teacher forcing, which arllm presumably already does. Reordering to root → pattern is the obvious test.
- **FP8: skip.** The RTX 4090 (Ada) has FP8 tensor cores, but at 25M params kernel-launch overhead and the GRU dominate. BF16 is simpler and the gain would be negligible.

### Gaps
- I found no published ablation of MLA, NSA, DSA or DeepSeekMoE below about 1B params.
- I could not verify the exact token budgets of the aux-loss-free paper's 1B runs (the abstract and conclusion conflict).
- I could not confirm Engram as part of the official V4 report.

## Q2. Kimi/Moonshot (Muon, MuonClip/QK-Clip, MoBA, Kimi Linear/KDA), MiniMax (lightning attention, hybrids), and Qwen (Qwen3-Next Gated DeltaNet hybrid, gated attention, QK-norm, tokenizer and data)

### Takeaway
The cluster most likely to pay off at small scale is **Muon**, which was born on a 124M speedrun, plus **attention output gating** and **QK-norm**. All three are cheap, architecture-light, and backed by evidence from small and medium models. Linear and hybrid attention (lightning, Gated DeltaNet, KDA) is mainly a long-context efficiency play. MiniMax's own post-mortem says small-scale hybrid wins did not survive scale, and gains at short context are unclear. MoBA targets long context and is not relevant here.

### Cited Findings
**Muon at scale ("Muon is Scalable for LLM Training"), Moonshot, Feb 2025**
- Muon orthogonalizes the momentum update with Newton-Schulz iterations. For scale, Moonshot added two fixes: weight decay, and per-parameter update-RMS matching so Muon updates match AdamW's RMS. With those, Muon reached AdamW quality with about 52% of the training FLOPs in compute-optimal scaling-law runs, roughly 2× efficiency. — [arXiv 2502.16982](https://arxiv.org/abs/2502.16982v1)
- Moonlight (3B active / 16B total MoE, 5.7T tokens) was trained with Muon. — [HF Moonlight-16B-A3B](https://huggingface.co/moonshotai/Moonlight-16B-A3B)
- Caveat: the 2× is per FLOP, not wall-clock. The Dion paper argues that distributed Muon wastes work at 405B scale. — [Dion, arXiv 2504.05295](https://arxiv.org/pdf/2504.05295)
- **[SMALL] evidence:** Muon came from the modded-nanoGPT speedrun (124M GPT, FineWeb, target val loss 3.28). There it is used on the hidden 2D weight matrices, while embeddings, output head and scalars use AdamW. The record fell from 45 minutes to about 2–3 minutes, with Muon a major contributor. — [KellerJordan/modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt)

**MuonClip / QK-Clip, Kimi K2, Jul 2025** [FRONTIER]
- Muon produced exploding attention logits more often than AdamW. QK-Clip rescales W_q and W_k after each step, per head, whenever that head's max logit exceeds a threshold τ (100 for K2). Kimi K2 (1T total / 32B active) was pretrained on 15.5T tokens with zero loss spikes. QK-Clip was needed because QK-Norm does not work with MLA. — [Kimi K2, arXiv 2507.20534](https://arxiv.org/html/2507.20534v2); [Su Jianlin's QK-Clip derivation, English translation](https://rohin-garg.github.io/kexue-en/translations/translation_11126.html)

**MoBA (Mixture of Block Attention), Moonshot, Feb 2025, NeurIPS 2025** [FRONTIER, long context]
- The context is split into blocks. A parameter-free top-k gate, using mean-pooled keys, routes each query to some blocks, and the model can switch between full and sparse attention. It is used in production for Kimi's long-context serving. — [arXiv 2502.13189](https://ar5iv.labs.arxiv.org/html/2502.13189); [NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/hash/19eae75beed66321d62272e794a9c2ac-Abstract-Conference.html); [code](https://github.com/MoonshotAI/MoBA)

**Kimi Linear / KDA (Kimi Delta Attention), 30 Oct 2025** [FRONTIER]
- KDA extends Gated DeltaNet with channel-wise (fine-grained) forget gating. The state is updated with a delta rule, which can be read as online gradient descent on an associative memory. KDA layers are interleaved with full MLA layers at a 3:1 ratio. On a 48B-total / 3B-active model trained on 1.4T tokens, the paper claims it beats full MLA under an identical recipe, with up to 75% less KV cache. — [arXiv 2510.26692](https://arxiv.org/abs/2510.26692)
- Critics say the MLA baselines are weak. — [The Kaitchup](https://kaitchup.substack.com/p/minimax-m2-and-kimi-linear-why-full)

**MiniMax-01 lightning attention hybrid, Jan 2025** [FRONTIER][RECALLED]
- Lightning attention is an I/O-aware linear attention. In MiniMax-Text-01 (456B total / 45.9B active), one softmax layer follows every 7 lightning layers. It claims contexts of up to 4M tokens at inference. — [MiniMax-01, arXiv 2501.08313](https://arxiv.org/abs/2501.08313)

**MiniMax-M2 reverted to full attention, Oct–Nov 2025**
- The M2 pretraining lead explained the reasons. Infrastructure for linear and sparse attention is immature. Linear attention is memory-bound and sensitive to numerical precision. Small-scale hybrid models "looked just as good" on leaderboards, but deficits (for example in complex multi-hop reasoning and retrieval) appeared at scale. — [MiniMax blog](https://www.minimax.io/news/why-did-m2-end-up-as-a-full-attention-model); [HF mirror](https://huggingface.co/blog/MiniMax-AI/why-did-m2-end-up-as-a-full-attention-model); [Raschka notes on the M2 report, 2026](https://sebastianraschka.com/blog/2026/minimax-m2-technical-report.html)

**Qwen3-Next, Sep 2025** [FRONTIER]
- Gated DeltaNet and gated softmax attention are mixed 3:1, with a high-sparsity MoE (80B total / 3B active). Qwen says the 3:1 hybrid consistently beat any single-type architecture. Training cost was 9.3% of Qwen3-32B's compute. Prefill throughput was about 7× at 4K context and over 10× beyond 32K. — [Alibaba Cloud blog](https://www.alibabacloud.com/blog/qwen3-next-towards-ultimate-training-%26-inference-efficiency_602580); [DeepLearning.AI](https://www.deeplearning.ai/the-batch/alibabas-new-model-uses-hybrid-attention-layers-and-a-sparse-moe-architecture-for-speed-and-performance)
- Gated DeltaNet itself comes from NVIDIA/MIT (Dec 2024, ICLR 2025). Its comparisons ran at about 400M and 1.3B params. — [arXiv 2412.06464](https://arxiv.org/abs/2412.06464) [RECALLED for sizes]

**Gated attention (Qwen), arXiv May 2025, NeurIPS 2025 Best Paper**
- A head-specific, elementwise sigmoid gate is applied to the SDPA output: Y' = Y ⊙ σ(X W_g), placed before the output projection. Of 30 variants (5 positions, granularity, sharing, multiplicative vs additive, activation), this placement was best. The paper credits two mechanisms: it adds a non-linearity between the low-rank W_v·W_o product, and it gives query-dependent sparsity. — [NeurIPS 2025 proceedings](https://proceedings.neurips.cc/paper_files/paper/2025/hash/904e89bb4e632e75fb47f093b620b257-Abstract-Conference.html); [code](https://github.com/qiuzh20/gated_attention); [TDS review](https://towardsdatascience.com/neurips-2025-best-paper-review-qwens-systematic-exploration-of-attention-gating/)
- Reported effects: attention on the BOS token dropped from 46.7% to 4.8% (the attention sink is largely removed). It also reduces massive activations, improves training stability (larger learning rates are tolerated), and improves long-context extrapolation. — [arxiviq summary](https://arxiviq.substack.com/p/neurips-2025-gated-attention-for-llms); [finisky summary](https://finisky.github.io/en/gated-attention/)
- It ships in Qwen3-Next. — [Alibaba Cloud blog on the award](https://www.alibabacloud.com/blog/602708)
- Scale of the ablations: the experiments were on 15B-A2.5B MoE and 1.7B dense models trained on up to 3.5T tokens [RECALLED]. One summary mentions a 48-layer model and 400B→1T tokens. I found no sub-100M run.

**QK-norm and Qwen3 choices, May 2025** [FRONTIER][RECALLED]
- Qwen3 removed the QKV bias used in Qwen2/2.5 and added QK-Norm (RMSNorm on q and k per head) for training stability. It uses GQA, SwiGLU, RoPE, pre-RMSNorm, and a byte-level BPE tokenizer with a 151,669-token vocabulary. Pretraining used about 36T tokens in 119 languages and dialects. — [Qwen3 Technical Report, arXiv 2505.09388](https://arxiv.org/abs/2505.09388)
- GLM-4.5 also uses QK-Norm to stabilize attention logits. — [GLM-4.5, arXiv 2508.06471](https://arxiv.org/pdf/2508.06471)

### Inferences
- **Muon is the top candidate.** It is proven at 124M, the regime closest to arllm, and gives about 1.3–2× sample efficiency. That matters most when data is limited, as here. Apply it to every 2D hidden matrix of the backbone, and probably to the GRU's weight matrices and the slot-chain head MLPs. Keep AdamW for embeddings, output projections or classifiers, norms and biases. Use Moonshot's RMS-matching (scale ≈ 0.2·sqrt(max(m,n))) and weight decay so AdamW learning rates transfer. Expected cost is a few percent of wall-clock time.
- **QK-Clip is unnecessary at 25M if QK-norm is used.** QK-norm is cheap and compatible, since arllm uses standard MHA rather than MLA.
- **Gated attention is a near-free experiment.** Add one d×d (or d×heads) projection plus a sigmoid. Benefits that should transfer to small models are better stability at higher learning rates and the removal of attention sinks. Attention sinks may be prominent in a word-slot model, where the first slot or a punctuation slot could become a sink. Size of the perplexity gain at 25M: unknown.
- **Linear and hybrid attention: optional, low priority.** At short sequence lengths softmax attention is cheap anyway. The best-case outcome is "same quality", and the MiniMax post-mortem warns that small-scale parity does not predict large-scale behavior. One positive angle: Gated DeltaNet and KDA layers are strong at local, recurrent-style state tracking. That might help model the morphology of the previous word, but it is speculative.
- **Qwen's tokenizer and data choices do not transfer directly.** arllm is not BPE-based. Qwen's lesson that multilingual and high-quality data matter more than architecture is the relevant part.

### Gaps
- I found no published gated-attention ablation below about 1B params.
- I found no MoBA or KDA result below about 1B.
- I did not confirm the exact layer counts and token budgets of the gated-attention paper.

## Q3. MiniCPM: model wind tunnel (μP plus small-model hyperparameter search), the WSD schedule, and data-quality tricks in the decay phase

### Takeaway
MiniCPM is the most directly relevant lab, because its whole method is "do science on tiny models". WSD and decay-phase data upgrades are cheap and proven at sub-billion scale. μP lets arllm's 25M runs transfer hyperparameters to a 100M model.

### Cited Findings
- **Model Wind Tunnel Experiments (MWTE).** Hyperparameters are searched on very small proxy models and transferred via μP-style parametrization (Tensor Programs). The paper covers scaling hidden width, depth, and batch size and LR. — [MiniCPM, arXiv 2404.06395, Apr 2024](https://arxiv.org/abs/2404.06395)
- **μP details** [RECALLED]:
  - Scaled embedding output (scale_emb, 12 in MiniCPM).
  - Residual-branch scaling of about 1.4/sqrt(num_layers) (scale_depth).
  - Width-scaled learning rate for hidden matrices.
  - Logits divided by a width multiplier (dim_model_base 256).
  - Optimal LR of about 0.01 stayed stable from 0.04B to 0.5B params.
  — [MiniCPM paper](https://arxiv.org/abs/2404.06395); [MiniCPM HF config files](https://huggingface.co/openbmb/MiniCPM-2B-sft-bf16)
- **WSD (Warmup-Stable-Decay) schedule.** Warmup, then a long constant-LR phase, then a short (about 10%) decay. A continuation can branch a decay from any stable checkpoint, which allows data-scaling-law studies without retraining. Using WSD, MiniCPM derived a compute-optimal data:model ratio much higher than Chinchilla's (about 192 tokens per parameter [RECALLED]). — [arXiv 2404.06395](https://arxiv.org/html/2404.06395v1)
- A follow-up paper re-derives WSD with μP-tuned LR from a small proxy. — [arXiv 2408.13359](https://arxiv.org/pdf/2408.13359v1)
- **Decay-phase data trick** [RECALLED]. High-quality data (SFT-style instruction data and curated knowledge) is mixed in only during the decay phase. This gave large benchmark jumps that the paper calls a "second-stage pretraining" effect. The loss also drops sharply during the decay itself, by about 10% within a few percent of steps. — [MiniCPM paper, §4–§5](https://arxiv.org/abs/2404.06395)
- **MiniCPM4 (Jun 2025)** [RECALLED]:
  - InfLLM v2, a trainable sparse attention with block selection and no extra parameters.
  - UltraClean data filtering.
  - ModelTunnel v2, a better predictive-metric wind tunnel.
  - BitCPM ternary quantization.
  — [MiniCPM4, arXiv 2506.07900](https://arxiv.org/abs/2506.07900)

### Inferences
- **WSD: adopt.** It turns each arllm ablation into "stable run + cheap decay branch". The stable checkpoint can be shared across decay variants, for example different decay-phase data mixes or chain orderings fine-tuned in the decay.
- **Decay-phase quality data.** For Tashkeela, the analogue is upweighting the most reliably diacritized subset, or clean Quranic, hadith and modern-standard text, in the final 10–20%. It could also mean switching the slot chain to the target ordering only in the decay. These are cheap experiments with known payoff.
- **μP / wind tunnel.** arllm at 25M is the proxy. If a 100M version is planned, adopt μP now (embedding scale, residual scale, width-scaled LR, logit scaling). Then sweep LR and init at 5–10M widths, which takes minutes on a 4090, and transfer. Muon and μP interact: Muon's RMS-matched updates already give partial width transfer. See "Muon is Scalable" and recent work on "spectral μP" [RECALLED, not verified here].

### Gaps
- In this session I did not verify the exact μP constants and the 192:1 ratio against the paper text.
- No MiniCPM ablation exists at about 25M specifically, though the wind tunnel runs started at about 9–36M [RECALLED].

## Q4. Other notable techniques: GLM, InternLM, StepFun Step-3 (MFA/AFD), ByteDance (hyper-connections, UltraMem, over-tokenized embeddings), Seed, Tencent Hunyuan, Baichuan, Yi, Xiaomi MiMo MTP

### Takeaway
Two ByteDance Seed ideas fit arllm's word-slot design unusually well. **Over-Encoding** (huge hashed n-gram input embeddings) is nearly free in compute and maps naturally onto morphological sub-ids. **UltraMem and PKM memory layers** are sparse lexical memories. Hyper-connections (or mHC) are cheap to test, though only frontier evidence exists. Most of the rest (MFA, AFD, CLA, MiMo MTP) are inference-cost techniques.

### Cited Findings
**ByteDance Seed: Over-Tokenized Transformer, Jan 2025, ICML 2025**
- Input and output vocabularies are decoupled. Over-Encoding (OE) adds large hierarchical n-gram input embeddings, hashed and summed into the token embedding. Over-Decoding (OD) uses larger output vocabularies for finer supervision. Training loss falls log-linearly with input vocabulary size: a 128× larger input vocabulary let a 400M model match a 1B baseline's loss, at negligible extra compute, because the embeddings are sparse lookups. Larger output vocabularies hurt small models. — [arXiv 2501.16975](https://arxiv.org/html/2501.16975v2); [PMLR v267](https://proceedings.mlr.press/v267/huang25bb.html); [Seed page](https://seed.bytedance.com/en/public_papers/over-tokenized-transformer-vocabulary-is-generally-worth-scaling)

**ByteDance Seed: UltraMem, Nov 2024, ICLR 2025**
- A large-scale, ultra-sparse memory layer (improved Product Key Memory) replaces or augments FFNs. At common batch sizes it is up to 6× faster than MoE at equal parameters and compute, and it scales to 20M memory slots. — [arXiv 2411.12364](https://arxiv.org/pdf/2411.12364); [ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/d78d68cae595fabadd187b583ee8708e-Abstract-Conference.html)
- The Seed blog claims 2–6× faster inference and up to 83% lower inference cost than MoE (a company claim). — [Seed blog](https://seed.bytedance.com/en/blog/seed-research-new-ultra-sparse-architecture-reduces-inference-costs-by-up-to-83-compared-to-moe)
- UltraMemV2 (Aug 2025) matches 8-expert MoE; the original matched only about 2-expert MoE. — [arXiv 2508.18756](https://arxiv.org/html/2508.18756v1)

**ByteDance Seed: Hyper-Connections, Sep 2024, ICLR 2025** [RECALLED for venue and numbers]
- The single residual stream is replaced by n parallel streams (expansion rate 2–4). Learnable static and dynamic weights mix depth-wise and width-wise connections. Reported on OLMo-style 1B dense and 7B MoE models: faster convergence (about 1.8× for MoE) and better downstream scores. — [arXiv 2409.19606](https://arxiv.org/abs/2409.19606)
- DeepSeek's mHC (Q1) fixes HC's instability, and V4 uses it. — [arXiv 2512.24880](https://arxiv.org/html/2512.24880v2)

**StepFun Step-3, Jul 2025** [FRONTIER]
- Multi-Matrix Factorization Attention (MFA) factorizes the QK circuit at low rank. The MFA paper (Dec 2024) reports that it beats MLA, roughly matches MHA, and cuts KV cache by up to 56% versus MLA and 93.7% versus MHA. — [MFA, arXiv 2412.19255](https://www.arxiv.org/pdf/2412.19255)
- Attention-FFN Disaggregation (AFD) serves attention and FFN on separate GPU pools.
- Step-3 is 321B total / 38B active, with 48 experts, top-3, and 1 shared expert. At 8K context it claims a decode cost of $0.055 per 1M tokens, against $0.068 for DeepSeek-V3. — [Step-3, arXiv 2507.19427](https://arxiv.org/html/2507.19427v1); [HF model card](https://huggingface.co/stepfun-ai/step3)

**Zhipu GLM-4.5, Aug 2025**
- 96 attention heads at hidden size 5120 (about 2.5× the usual count). More heads did not lower training loss but improved MMLU and BBH.
- GQA with partial RoPE and QK-Norm. The report states that deeper models reasoned better, and the design is described as "deeper, narrower" MoE with 3 leading dense layers. — [GLM-4.5, arXiv 2508.06471](https://arxiv.org/pdf/2508.06471); [LMSYS](https://lmsys.org/blog/2025-07-31-glm4-5); [Raschka gallery](https://sebastianraschka.com/llm-architecture-gallery/models/glm-4-5-355b/)
- GLM-5 (Feb 2026) adopted MLA and DSA. — [arXiv 2602.15763](https://arxiv.org/html/2602.15763v2)

**Xiaomi MiMo-7B, May 2025**
- MTP is used as an extra pretraining objective over 25T tokens, "for enhanced performance and accelerated inference". The MTP layer is tuned in pretraining and SFT and frozen during RL. One MTP layer gives about 90% speculative-decoding acceptance; this figure comes from a repo mirror. — [MiMo, arXiv 2505.07608](https://arxiv.org/html/2505.07608v2); [repo README mirror](https://github.com/digger-yu/MiMo)
- MiMo-V2-Flash: 3 MTP layers give a 2.6× decode speedup. — [arXiv 2601.02780](https://www.arxiv.org/pdf/2601.02780)

**Tencent Hunyuan-Large, Nov 2024** [RECALLED]
- Cross-Layer Attention (CLA) shares KV between adjacent layers, cutting KV cache by about 50% on top of GQA. It also uses expert-specific learning-rate scaling and 1 shared expert plus 16 routed experts. — [arXiv 2411.02265](https://arxiv.org/abs/2411.02265)

**Baichuan 2, Sep 2023** [RECALLED]
- NormHead: the output embedding rows are normalized, to stabilize training with a large vocabulary.
- Max-z loss: a penalty on the largest logit, similar to PaLM's z-loss, to prevent logit blow-up. — [arXiv 2309.10305](https://arxiv.org/abs/2309.10305)

**InternLM2, Mar 2024** [RECALLED]
- Packed Wqkv for tensor-parallel efficiency, GQA, and a long-context curriculum with RoPE base increases. — [arXiv 2403.17297](https://arxiv.org/abs/2403.17297)

**01.AI Yi, Mar 2024** [RECALLED]
- A standard LLaMA-style design. The paper's main claim is that data quality (cascaded filtering and dedup) drives results more than architecture. It also reports depth up-scaling for Yi-9B. — [arXiv 2403.04652](https://arxiv.org/abs/2403.04652)

### Inferences
- **Over-Encoding: a high-fit experiment for arllm.** The slot already has structured sub-ids (route, pattern, root, affixes). Add hashed embedding tables for the previous-word id, (prev word, current word) bigram ids, (root, pattern) pairs and affix combinations, summed into the slot's input embedding. A few million cheap embedding parameters add almost no FLOPs. Any gain should appear in the backbone's context modeling. Caveat: with 20M training words, very large tables will be sparsely trained. Cap them at about 1–4M rows and use a lower learning rate or weight decay on them.
- **Over-Decoding (bigger output vocab) is reported to hurt small models.** Consistent with that, arllm's factored output (chain heads) is the right direction. Do not merge sub-targets into one big softmax.
- **UltraMem / PKM: medium-fit.** A product-key memory layer (for example 256² keys, top-32) in place of one mid-layer FFN acts as a sparse lexical memory for roots and lexemes. It is cheap at 25M and plausibly helpful on a lexicon-heavy language. There is no small-scale evidence from Seed, but the original PKM paper (Lample et al., 2019, not a Chinese lab) showed gains at small scale.
- **Hyper-connections / mHC: cheap and low-risk to try** (expansion n=2 or 4, about 0.1% params). The evidence is only at 1B or more. Use the mHC (Sinkhorn) form or static HC for stability.
- **From GLM-4.5:** more heads and a "deeper, narrower" shape. Meta's MobileLLM (not a Chinese lab) independently found deep-thin is better below 1B. A cheap sweep is 12–16 layers at d=384 against 6–8 layers at d=512. Partial RoPE (rotating only part of each head dimension) is also cheap and may help: word-slot positions are coarse, so not all dimensions need positional rotation.
- **Baichuan's max-z / z-loss on chain-head logits** is a near-free stability item.
- **MFA, AFD, CLA, MiMo MTP:** inference-cost techniques, irrelevant at 25M on one GPU.

### Gaps
- I did not verify the Hyper-Connections numbers, the Hunyuan, InternLM, Yi and Baichuan details, or the OE small-model points (whether OE was run at about 150M) against the primary text in this session.
- I found nothing on ByteDance Seed-OSS or Seed1.5 architecture specifics.
- I did not cover Baichuan-M1 or InternLM3 specifics.

## Q5. For each technique, does it help or hurt below 100M params? Is there any small-scale ablation? (Ranked list for arllm)

### Takeaway
Ranked by expected value per hour on a 4090 for arllm:
1. Muon (plus QK-norm)
2. WSD with decay-phase data upgrades
3. Gated attention output
4. Over-Encoding hashed n-gram and morpheme embeddings
5. μP wind-tunnel sweeps
6. Deep-thin and head-count sweeps
7. PKM/UltraMem memory layer
8. Hyper-connections (mHC)
9. Next-word coarse MTP auxiliary loss
10. Gated DeltaNet hybrid

Skip MLA, NSA, DSA, CSA/HCA, MoBA, MFA, CLA, AFD, FP8 and large MoE. None of these addresses arllm's main deficit, the order of the intra-slot chain, which needs its own experiment (root before pattern).

### Cited Findings
- Muon helps at 124M. This is the most direct small-scale evidence of any technique on the list. — [modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt); about 2× FLOP efficiency at scale — [arXiv 2502.16982](https://arxiv.org/abs/2502.16982v1)
- Plain MTP hurts below about 1B (crossover at 1–3B; KORMo 1B was −2 points). Curriculum MTP helps at 130M. 2-token MTP aids induction formation at 30M or below. — [arXiv 2404.19737](https://arxiv.org/pdf/2404.19737); [arXiv 2510.09426](https://arxiv.org/pdf/2510.09426); [BabyLM 2025](https://aclanthology.org/2025.babylm-main.41)
- WSD and μP proxy tuning were validated from tens of millions of params up to 2.4B. — [MiniCPM, arXiv 2404.06395](https://arxiv.org/abs/2404.06395)
- Over-Encoding: the gain is log-linear in input vocabulary size, and 400M with OE matched a 1B baseline. Over-Decoding hurts smaller models. — [arXiv 2501.16975](https://arxiv.org/html/2501.16975v2)
- Small-scale hybrid linear attention matched full attention, but this failed to predict large-scale results. — [MiniMax M2 post](https://www.minimax.io/news/why-did-m2-end-up-as-a-full-attention-model)
- Gated attention: the ablations are at 1B or more. The stability and anti-sink effects are mechanism-level and plausibly scale-independent. — [NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/hash/904e89bb4e632e75fb47f093b620b257-Abstract-Conference.html)
- MoE aux-loss-free balancing: smallest evidence is 1B. — [arXiv 2408.15664](https://arxiv.org/pdf/2408.15664)

### Inferences (concrete 10–100M, one-GPU recipes)
1. **Muon.** Use Muon (lr ≈ 0.02, momentum 0.95, Nesterov, 5 Newton-Schulz steps) for every backbone 2D weight and the GRU and chain-head hidden matrices. Use AdamW for embeddings, memory-id tables, output layers and gains. Add weight decay of about 0.1 and Moonshot RMS-matching. A/B against the current AdamW run at an equal number of steps. Expect the largest effect in this data-limited regime.
2. **WSD.** One long stable run, then 3–4 decay branches (10–20% of steps each). Each branch varies the decay data: clean diacritization subset, upweighted rare roots, or the changed chain order.
3. **Gated attention.** g = sigmoid(x·W_g), head-wise elementwise, multiplied onto the SDPA output before W_o; about +d² params per layer. Log the first-slot attention mass to check for sink removal, then test a higher LR.
4. **QK-norm and z-loss on logits.** About two lines of code; enables a higher LR, especially with Muon.
5. **Over-Encoding for slots.** Hash (prev_word_id, word_id), (root, pattern) and (prefix, suffix) combinations into 2^20-row tables of width d (or d/4 with a projection), summed into the slot input. Measure bpc at a fixed FLOP budget.
6. **μP wind tunnel.** Sweep LR, init scale and depth at d=128 and d=256 for a few hundred steps each. Pick the settings, then scale to d=512 or d=768 (about 100M) with μP rules.
7. **Shape.** Sweep deep-thin (for example 16×384) against 8×512, and more heads (head_dim 32). Try partial RoPE on 25–50% of the head dimensions.
8. **PKM/UltraMem.** Swap one middle FFN for a product-key memory (two 512-key halves, top-k 32, value dim d).
9. **mHC with n=2–4 residual streams.** Expect little change at 25M. Only worth trying after 1–5.
10. **MTP-style auxiliary loss.** From slot t, predict the route and root of word t+2 with a 1-block V3-style MTP module, at loss weight 0.1. Use a curriculum that ramps from 0. Kill it if bpc worsens.
11. **Gated DeltaNet 3:1 hybrid** via the flash-linear-attention library. Run only for curiosity; expect parity at best.

### Gaps
- None of these techniques has a published ablation specifically at 10–50M params on a morphologically rich language. Every arllm result would be new evidence.
- No source evaluates any of these techniques on Arabic or on word-level and morphological slot factorization.
