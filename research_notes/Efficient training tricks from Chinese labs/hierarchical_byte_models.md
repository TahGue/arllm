# Hierarchical, dynamic-chunking and byte-level LMs, multi-token / structured prediction, and fit to the arllm word-slot model

Scope: 2023–2026 work. Researched 2026-11-28. Every fact in "Cited Findings" was read this session from the linked page. Facts recalled from memory but not re-read are marked "(unverified, recalled)" and are listed under Inferences or Gaps only.

arllm recap (from the assignment): 25M backbone, one position per word ("slot"). Per-slot chain of heads: route → pattern → root → prefix → suffix, or memory id, or a GRU letter speller. 1.299 BPC vs 1.216 BPC for a char LM with the same 25M backbone. Biggest losses: the vowel pattern (predicted before the root) and rare rooted words. The backbone never sees the letters of rooted or memory words. 5× cheaper to train and run than the char model.

---

## 1. Hierarchical byte/char models: how they encode a patch, how they decode it, and their FLOP-matched results vs BPE

### Takeaway
Every 2024–2026 hierarchical model that matches or beats BPE at matched compute (SpaceByte, HAT, BLT, H-Net, AU-Net) builds the patch vector from its letters with a small learned encoder, and decodes letters with a small causal transformer (or Mamba) stack that sees the global state. Word-boundary patching, which is what arllm's slots are, already matches BPE at 1B–7B scale (HAT, SpaceByte). Learned dynamic chunking (H-Net 2-stage) is the only design that clearly beats BPE, and its gains are largest on languages with weak tokenizers.

### Cited Findings

**SpaceByte (Kevin Slagle, arXiv 2404.14408, Apr 2024, rev. Oct 2024)**
- Patch rule: a byte is "spacelike" if it is not a letter, number or UTF-8 continuation byte. Global blocks run after each spacelike byte not preceded by another spacelike byte. Continuation bytes count as non-spacelike, so multi-byte characters stay in one patch — [SpaceByte HTML](https://arxiv.org/html/2404.14408v3)
- Architecture: local byte-level transformer blocks (sliding window = D_local), then larger global blocks that run only at boundary positions, then more local blocks. Local activations are zero-padded up to the global width before the global blocks and truncated after. Global outputs are **added back into the local activations** at the matching positions. Local layers are split evenly before and after — [SpaceByte HTML](https://arxiv.org/html/2404.14408v3)
- Average patch is about 6 bytes (PG-19, arXiv) and about 8 bytes (GitHub) — [SpaceByte HTML](https://arxiv.org/html/2404.14408v3)
- At 10^19 training FLOPs, compute-controlled, bits per byte on PG-19 / arXiv / GitHub: SpaceByte 1.009 / 0.748 / 0.500; SentencePiece subword transformer 0.989 / 0.768 / 0.508; GPT-2 BPE transformer 1.013 / 0.796 / 0.554; MegaByte 1.083 / 0.822 / 0.570; byte transformer 1.138 / 0.909 / 0.655; SpaceByte with fixed patches 1.112 / 0.804 / 0.552 — [SpaceByte HTML](https://arxiv.org/html/2404.14408v3)
- Larger run: SpaceByte 793M+184M params, 728M inference FLOPs/byte, 30B bytes (about 6.5×10^19 FLOPs). PG-19 0.918 vs subword transformer-1B 0.908 and MegaByte-758M+262M 1.000 — [SpaceByte HTML](https://arxiv.org/html/2404.14408v3)
- In preliminary experiments the author found SpaceByte worse than subword transformers on Chinese, which has no spaces — [SpaceByte HTML](https://arxiv.org/html/2404.14408v3)

**HAT, Hierarchical Autoregressive Transformers (Neitemeier, Deiseroth, Eichenberg, Balles, arXiv 2501.10322, Jan 2025). This is the closest published design to arllm.**
- Split at Unicode whitespace, with the whitespace attached to the preceding word. Byte alphabet of 256, with unused byte values used as special tokens. The splitter is the only non-trained part — [HAT HTML](https://arxiv.org/html/2501.10322v2)
- Encoder: a small **bidirectional** transformer over the word's bytes with a prepended [W] token. The word embedding is the encoder output at [W] (not mean pooling). 3 layers / 6 heads at 1B and 3B, 4 layers / 8 heads at 7B — [HAT HTML](https://arxiv.org/html/2501.10322v2)
- Decoder: a small **causal** transformer with a next-byte head. It is conditioned by **concatenating** the backbone's projected output for word i in front of the byte embeddings of word i+1: a prefix, not addition or cross-attention. It is the same size as the encoder — [HAT HTML](https://arxiv.org/html/2501.10322v2)
- Sizes: the encoder plus decoder total is 23M (1B), 24M (3B) and 55M (7B) beside a 1.1B / 3.1B / 7.0B word backbone. Baseline: a 64k BPE transformer. Trained on DCLM-Baseline, 72k steps, about 1.2T bytes, compute-matched — [HAT HTML](https://arxiv.org/html/2501.10322v2)
- Results (hierarchical vs BPE): word accuracy 35.5 vs 35.3 (1B), 37.8 vs 37.7 (3B), 39.0 vs 39.2 (7B). MMLU at 7B 32.0 vs 32.6. LAMBADA much better for HAT. At 1B, byte accuracy 83.7 for HAT vs 80.0 for MegaByte, and HAT forced to fixed 8-byte splits gets 82.6, so whitespace boundaries help — [HAT HTML](https://arxiv.org/html/2501.10322v2)
- Words are coarser than BPE tokens: about 0.69 words per BPE token. The KV cache is estimated to be 6–13% smaller — [HAT HTML](https://arxiv.org/html/2501.10322v2)
- Continued pretraining on German: about 1.9× faster per document, better German scores, and more English retained — [HAT HTML](https://arxiv.org/html/2501.10322v2)
- Ablations: the encoder/decoder aspect ratio made little difference. With 8 char-level layers in total, an even encoder/decoder split was best. A larger decoder helps byte accuracy. The paper does not ablate concatenation against cross-attention — [HAT HTML](https://arxiv.org/html/2501.10322v2)

**BLT, Byte Latent Transformer (Meta FAIR, arXiv 2412.09871, Dec 2024; code facebookresearch/blt)**
- Patches come from a small byte LM (about 100M params, 14 layers, d=512, 512-byte window). A boundary is placed where next-byte entropy passes a global threshold, or where it rises relative to the previous byte. Main configs average about 4.5 bytes per patch, with variants at 6 and 8. Gains level off for entropy models above about 50M params — [BLT HTML](https://arxiv.org/html/2412.09871v1)
- Local encoder: a light transformer interleaved with **cross-attention where patch queries pool only their own bytes**. Byte embeddings get **hash n-gram embeddings** added (n = 3..8, 500K hash buckets). With hash embeddings, one encoder layer is enough. Hash n-grams gave large BPB gains, levelling off past about 300K hashes. Encoder cross-attention helped only slightly — [BLT HTML](https://arxiv.org/html/2412.09871v1)
- Local decoder: **byte states are queries and patch latents are keys/values** (the roles flip from the encoder). In ablations, decoder cross-attention was the most effective variant, and **a heavier decoder was best for a fixed cost** — [BLT HTML](https://arxiv.org/html/2412.09871v1)
- Scale: 400M–8B params. The 8B BLT-Entropy model saw about 4.5T bytes. It matches Llama 3 at matched FLOPs, averaging 61.1 vs 60.0 on BLT-1T. Whitespace patching (BLT-Space) averages 58.0. With patch size 8, inference FLOPs are up to about 50% lower — [BLT HTML](https://arxiv.org/html/2412.09871v1)
- Robustness and character skills: noisy HellaSwag 64.3 vs 56.9; CUTE 54.1 vs 27.5; FLORES-101 into English 14.0 vs 12.1 — [BLT HTML](https://arxiv.org/html/2412.09871v1)

**H-Net (Hwang, Wang, Gu, arXiv 2507.07955, Jul 2025; code goombalab/hnet)**
- Routing: q_t and k_t projections, with boundary probability p_t = ½(1 − cos(q_t, k_{t−1})) and a hard boundary when p_t ≥ 0.5. A ratio loss with α = 0.03 aims for a target compression N — [H-Net HTML](https://arxiv.org/html/2507.07955v2)
- Smoothing (EMA over chunk vectors, weighted by p_t). Upsampler: repeat the latest chunk vector and scale it by a straight-through confidence term. Decoder input = dechunked main-network output **+ Linear(encoder output)** (a residual skip) — [H-Net HTML](https://arxiv.org/html/2507.07955v2)
- Encoder and decoder are about 4 Mamba-2 layers each. The main network is a transformer — [H-Net HTML](https://arxiv.org/html/2507.07955v2)
- FineWeb-Edu 100B tokens. Matched to GPT-3 Large/XL FLOPs. Validation BPB at Large / XL: BPE transformer 0.756 / 0.730; SpaceByte++ 0.760 / 0.733; H-Net (space boundaries) 0.755 / 0.726; H-Net 1-stage 0.755 / 0.728; H-Net 2-stage 0.743 / 0.715. Downstream averages at XL: 55.5 (BPE) vs 58.2 (2-stage). The 2-stage Large matches the XL BPE model — [H-Net HTML](https://arxiv.org/html/2507.07955v2)
- Chunk sizes: about 4.6 bytes per BPE token vs 4.7–4.8 bytes per chunk (1-stage) and about 7.0 (2-stage) — [H-Net HTML](https://arxiv.org/html/2507.07955v2)
- Chinese at XL: BPB 0.7404 (Llama-3 BPE) vs 0.7478 (H-Net space) vs 0.7032 (2-stage). Code: 0.3376 vs 0.3163 vs 0.3161. DNA: about 3.6× better data efficiency — [H-Net HTML](https://arxiv.org/html/2507.07955v2)
- Robustness score on perturbed HellaSwag: 22.2 (BPE XL) vs 42.8 (2-stage XL). The table layout was ambiguous in extraction — [H-Net HTML](https://arxiv.org/html/2507.07955v2)

**MrT5 (Kallini et al., arXiv 2410.20771, Oct 2024, ICLR 2025)**
- A learned delete gate (about 2d+1 params) sits after a fixed early encoder layer of ByT5. Training uses soft masking and inference removes states for real. It cuts sequence length by up to about 75% (v2/v3; v1 said 80%) at accuracy comparable to ByT5. It gets lower BPB than random, fixed or pooling deletion at the same compression. English-trained deletion transfers zero-shot to other languages — [MrT5](https://arxiv.org/html/2410.20771v3); [ICLR 2025](https://iclr.cc/virtual/2025/poster/29408)

**AU-Net, "From Bytes to Ideas" (Videau, Youbi Idrissi et al., FAIR, arXiv 2506.14761, Jun 2025, NeurIPS 2025)**
- A byte stage, then a word-boundary stage (keeps the vector at each word boundary), then a 2-word and a 4-word stage. Upsampling merges coarse vectors back through residuals. The paper presents the hierarchy as implicit multi-token prediction. Shallow hierarchies tie BPE at controlled compute, and deeper ones show a promising trend. AU-Net-2 gains about +4 BLEU on FLORES-200 from low-resource languages to English (per the HF summary) — [arXiv](https://arxiv.org/abs/2506.14761); [NeurIPS 2025](https://neurips.cc/virtual/2025/poster/119013); [HF papers](https://huggingface.co/papers/2506.14761)

**2025–2026 follow-ups**
- H-Net++ (Zakershahrak & Ghodratnama, arXiv 2508.05628, Aug 2025): dynamic chunking for morphologically rich languages, on Persian (1.4B tokens). It adds a 1.9M-param transformer context mixer across chunks, a two-level latent hyper-prior for document-level consistency, and ZWNJ handling. Results: −0.159 BPB vs BPE GPT-2-fa, about 12% better compression, +5.4 pp on ParsGLUE, 73.8% F1 against gold morpheme boundaries without supervision — [H-Net++](https://arxiv.org/abs/2508.05628)
- Adaptive Targeted Dynamic Chunking (arXiv 2605.30080, May 2026): regulates chunking during training, compared against H-Net 680M / 1.3B, with competitive BPB (search snippet only) — [ATDC](https://arxiv.org/pdf/2605.30080)
- "When Tokenizers Fail" (arXiv 2608.27658, Aug 2026): uses H-Net byte modules to adapt frozen subword models to low-resource languages, with about 18× backbone sequence reduction (snippet only) — [paper](https://arxiv.org/html/2608.27658)
- Cartesia blog "From Tokens to Bytes I" (dated Oct 2026 in search results): converts BPE model rungs into byte-level H-Nets, changing only the tokenizer (snippet only) — [Cartesia](https://www.cartesia.ai/blog/from-tokens-to-bytes-part-1)

### Inferences (design ideas for arllm)
- **arllm is SpaceByte/HAT with a structured output head instead of a letter decoder.** HAT shows a whitespace-word backbone with a 23M char encoder/decoder matches BPE at 1–7B. So the slot granularity itself is not the cause of the 0.083 BPC gap. The likely causes are the two differences from HAT: (a) the backbone input for rooted/memory words is part embeddings, not a letter encoding; (b) the output is a chain of categorical heads.
- **Idea A: letter-aware slot input (fixes "backbone never sees letters").** Build every slot's input from its letters with a HAT-style 2–3 layer bidirectional char transformer and a [W] token, whatever the route. Then add (or concatenate) the existing route/pattern/root/affix embeddings. Cheaper option: BLT-style hashed char n-gram embeddings (n=2..5, about 100K–300K buckets) summed over the word. BLT found these give large BPB gains and allow a 1-layer encoder. At the input this costs O(word length) per slot, small next to the backbone.
- **Idea B: replace or augment the GRU speller with a small causal transformer decoder.** Use HAT's design (prefix the slot's backbone output before the letters), or BLT's (letters cross-attend to a few slot latents, e.g. the last 2–4 backbone states). BLT found decoder cross-attention the best variant and that a heavier decoder wins at fixed cost. HAT puts about 1/40 of params in enc+dec at 1B; at 25M, a 2–4M decoder is in proportion. Neither paper compares against a GRU, so whether it beats the GRU is an empirical question. The likely edge is attention to several slot states plus parallel teacher-forced training.
- **Idea C: a "spell-everything" char decoder as a shared fallback and teacher.** HAT and BLT reach BPE parity with only a letter decoder. Give every word a letter-decoder probability, then (i) mix it with the structured chain (see section 3) or (ii) use it only where the chain is weak (rare roots).
- **Idea D: H-Net / AU-Net upper stage for cost, not accuracy.** A second stage over 2–4 slots (AU-Net) or learned chunks over slots (H-Net 2-stage) could cut backbone cost further. H-Net 2-stage gains (−0.013 to −0.015 BPB) were the clearest win over BPE. For Arabic, a learned chunker could fuse clitic+word or split long clitic chains.
- **Idea E: MrT5-style deletion is a poor fit.** arllm already compresses about 5× by design. MrT5's 75% cut targets byte-level encoders.
- **Arabic-specific:** SpaceByte's spacelike rule treats UTF-8 continuation bytes as non-boundaries, so Arabic letters stay intact, but clitics attached with no space (و، ب، ل، ال) stay inside the slot. H-Net++ shows learned chunks align with Persian morphemes (73.8% F1), which supports using arllm's explicit prefix/suffix analysis as a strong prior.

### Gaps
- MEGABYTE (Yu et al., arXiv 2305.07185, May 2023: fixed-size patches, global model over patch embeddings, a local per-patch byte model) and the Hourglass transformer (Nawrot et al. 2021/2022) plus "Efficient Transformers with Dynamic Token Pooling" (Nawrot et al., ACL 2023) were not re-read. Their numbers here come only from the SpaceByte and HAT comparison tables.
- No paper found that compares a transformer local decoder against a GRU/LSTM speller head to head.
- No per-language BPB was found for Arabic in BLT/H-Net/HAT.
- ATDC, "When Tokenizers Fail" and the Cartesia blog were seen only as search snippets.

---

## 2. Local decoders: do they beat a GRU speller, and how is cross-attention to the global state done?

### Takeaway
Three conditioning schemes are in use: prefix concatenation (HAT), cross-attention from letters to patch latents (BLT), and additive or residual injection of the upsampled global state (SpaceByte, H-Net, AU-Net). BLT is the only one with an ablation, and it favours decoder cross-attention and a heavier decoder. No paper compares any of them with a GRU.

### Cited Findings
- HAT: the backbone output for word i is projected and concatenated as the first position of a causal char transformer that predicts word i+1's bytes. The paper does not compare this with addition or cross-attention — [HAT HTML](https://arxiv.org/html/2501.10322v2)
- BLT: in the decoder, byte representations are queries over patch-representation keys/values. Decoder cross-attention was the most effective, and a heavier decoder performed best at fixed cost — [BLT HTML](https://arxiv.org/html/2412.09871v1)
- H-Net: decoder input = Dechunk(main output) + Linear(encoder output). Each byte gets the latest chunk vector (EMA-smoothed, confidence-scaled) plus its own encoder skip — [H-Net HTML](https://arxiv.org/html/2507.07955v2)
- SpaceByte: global outputs are added to local activations at boundary positions, then the local blocks carry them forward — [SpaceByte HTML](https://arxiv.org/html/2404.14408v3)
- AU-Net: coarse vectors are upsampled and merged into finer ones through residual connections — [AU-Net](https://arxiv.org/abs/2506.14761)

### Inferences
- With one global vector per slot, prefix concatenation (HAT) and initial-state conditioning (a GRU h0) carry the same information. A transformer decoder's main edge is attention to more context: several past slot states (BLT-style cross-attention) and the letters of previous words (H-Net/SpaceByte keep the byte stream continuous across patches).
- **Concrete test:** keep the GRU, but feed every speller step [slot state; cross-attention over the last k slot states; embedding of the previous letter]. Then compare against a 2–3 layer causal transformer at equal params, measuring BPC on spelled words only.
- An H-Net-style encoder skip (letters → decoder residual) matters for arllm only if the decoder sees letters from previous words. Today the speller restarts every slot.

### Gaps
- No public GRU-vs-transformer local-decoder ablation was found. BLT's ablation tables were summarized, not read in full (the page was truncated at 100K chars).

---

## 3. Multi-token, next-patch and next-concept prediction (MTP, DeepSeek-V3, LCM, CALM, next-latent)

### Takeaway
MTP helps mostly at large scale and on code. DeepSeek-V3's sequential MTP module (previous hidden state + embedding of the known next token → one block → shared head) is the same pattern as arllm's within-slot chain, and is a template for a cheap next-slot auxiliary. CALM shows K tokens can be packed into one vector and rebuilt at 99.9% accuracy, which suggests a "slot = continuous latent" route. At 25M it is speculative.

### Cited Findings
- Gloeckle et al. (arXiv 2404.19737, Apr 2024): n independent output heads on a shared trunk, used as an auxiliary loss. A 13B model solves 12% more HumanEval and 17% more MBPP problems. Up to 3× faster inference with 4-token heads. Benefit grows with model size — [Gloeckle et al.](https://arxiv.org/abs/2404.19737)
- DeepSeek-V3 (arXiv 2412.19437, Dec 2024): D sequential MTP modules, each keeping the full causal chain. Module k RMS-norms and concatenates the previous depth's hidden state with the embedding of token i+k, projects it with M_k ∈ R^{d×2d}, and runs one transformer block. Embedding and output head are shared. D = 1. λ = 0.3 for the first 10T tokens, then 0.1 — [DeepSeek-V3 HTML](https://arxiv.org/html/2412.19437v1)
- DeepSeek-V3 MTP ablation: small MoE (2.4B active, 1.33T tokens): Pile BPB unchanged at 0.729, HumanEval 20.7 → 26.8, GSM8K 25.4 → 31.4, MMLU 50.0 → 53.3. Large MoE (20.9B active, 540B tokens): BPB 0.658 → 0.657, HumanEval 44.5 → 53.7, MMLU 67.5 → 66.6 — [DeepSeek-V3 HTML](https://arxiv.org/html/2412.19437v1)
- CALM (Shao, Li, Meng, Zhou, arXiv 2510.27688, Oct 2025; WeChat AI per the assignment, affiliation not on the abstract page): an autoencoder compresses K tokens into one continuous vector with >99.9% reconstruction. The LM predicts the next vector with a likelihood-free framework, cutting generation steps by K at "significantly lower" compute for matched quality — [CALM](https://arxiv.org/abs/2510.27688)
- AU-Net presents its multi-scale hierarchy as implicit multi-token prediction, with no extra heads or losses — [AU-Net](https://arxiv.org/abs/2506.14761)
- HiLP, Hierarchical Latent Prediction (Shi, Pearce, Tomar, Sen, Langford, arXiv 2608.05806, Aug 2026): adds a higher-level abstract latent to cut compounding error in next-latent rollouts (it names "NextLat" as a baseline that suffers from this). It claims gains on coding and reasoning and better speculative decoding. No numbers on the abstract page — [HiLP](https://arxiv.org/abs/2608.05806)

### Inferences
- **DeepSeek-V3's MTP is structurally arllm's chain.** Each sub-head takes (state, embedding of the already-decided part) → block → head. The DeepSeek ablation shows BPB barely moves while downstream tasks improve, so MTP should not be expected to fix arllm's BPC gap.
- **Idea F (cheap, low risk): one-slot-ahead auxiliary.** Add a D=1 DeepSeek-style module that predicts slot t+2's route and root from [h_t; emb(slot t+1)], with λ about 0.1–0.3. It may sharpen the backbone's semantic state, which helps root prediction. Gloeckle's claim that MTP gains grow with size implies gains at 25M are uncertain or negative. Treat it as an ablation, not a default.
- **Idea G: CALM-style slot latent.** Train an autoencoder from word letters to a vector (it doubles as Idea A's encoder) and let the backbone predict that vector for rare rooted words, decoded by the letter decoder. This trades exact likelihood for a likelihood-free objective, so arllm would lose clean BPC. Not recommended while BPC is the headline metric.
- Large Concept Models (Meta, Dec 2024: sentence-level SONAR embeddings) work at sentence granularity, far coarser than a word slot. Little direct fit.

### Gaps
- Large Concept Models and the "Next-Latent prediction (NextLat)" paper were not fetched. DeepSeek-V3's speculative-decoding acceptance-rate figures were cut off in the fetch. (Recalled, unverified: about 85–90% acceptance for the 2nd token and about 1.8× TPS.)
- Gloeckle et al.'s byte-level and small-scale (where MTP hurts) results were not on the abstract page. (Recalled, unverified: MTP hurt small models on code, and byte-level 8-byte prediction helped a lot.)

---

## 4. Structured / factored output heads: chain order, joint vs chained, marginalizing over segmentations or derivations

### Takeaway
No source found this session studies sub-prediction order for root-and-pattern morphology. The strongest lever, from first principles, is that arllm's score for a word is exact only if it **sums over all derivations** that produce that word (route × analysis). Scoring a single canonical path gives an upper bound on −log p(word), which inflates BPC. Latent-segmentation LMs (DPE and similar) make the same point.

### Cited Findings
- The 2026 position paper (arXiv 2601.13260) argues that tokenizers are core design decisions and that byte-level models shift the work of finding morphological structure onto the model (search snippet only) — [arXiv 2601.13260](https://arxiv.org/pdf/2601.13260)
- H-Net++ adds a document-level latent hyper-prior and gets unsupervised morpheme-aligned chunks (73.8% boundary F1) — [H-Net++](https://arxiv.org/abs/2508.05628)
- DeepSeek-V3's MTP is a chained factorization: each depth conditions on the embedding of the token fixed at the previous depth — [DeepSeek-V3 HTML](https://arxiv.org/html/2412.19437v1)

### Inferences (most actionable for arllm)
- **Idea H, route marginalization (exactness and BPC).** If a word w can be produced by the rooted route, the memory route or the speller, the true probability is p(w) = Σ_r p(r) · p(w | r). If training and evaluation score only the canonical route, the reported 1.299 BPC is an upper bound. The other routes can always spell w (the speller can spell anything), so their mass is wasted. With 2–3 routes the sum is cheap: run the speller's teacher-forced likelihood on every word (or only on rare-root words) and logsumexp it with the rooted and memory paths. Train with −log Σ (a marginal likelihood, like EM). This alone could close part of the 0.083 gap, especially on rare rooted words, where the speller may beat a rare root id. Similarly, if several (pattern, root, affix) analyses join to the same surface word, sum over them.
- **Idea I, chain order: root before pattern.** The pattern (vowel template) depends heavily on syntax and on the root's identity (verb form, weak radicals, broken-plural class). The root depends mostly on topic and semantics, which the backbone holds well. Predicting the pattern first makes the model commit to vocalization blind. Try route → root → pattern | root → prefix → suffix. Also try a joint (root, pattern) head factored as a low-rank bilinear score s(root) · W · s(pattern), so neither waits on the other. Measure the per-head bits and the total. The total is order-invariant only for exact models; with limited heads, order matters empirically.
- **Idea J, back off rare roots to letters.** Instead of a single softmax over all roots, factor the root as three radicals predicted in sequence (a factored softmax over 28 letters × 3), conditioned on the slot state. Mix this with the root-id softmax (or marginalize per Idea H). This shares strength across rare roots that have common radicals.
- **Idea K, give the speller the parts.** For words on the speller route, condition the speller on predicted pattern/affix embeddings when they exist, a soft hybrid route.

### Gaps
- Not fetched this session: Dynamic Programming Encoding (He et al., ACL 2020, outside the date range), latent-tokenization marginalization papers (e.g. "Learning to tokenize / marginalize over segmentations", 2023–2025), and factored-softmax / class-based softmax papers. There are no cited numbers for them here. I found no published study of root-vs-pattern ordering for Semitic LMs.

---

## 5. Tokenizer-free Arabic / Semitic work and morphology-aware patching

### Takeaway
I found no byte-level or hierarchical *Arabic LM* paper. Related evidence: ByT5 finetuning for Arabic diacritization, H-Net++ on Persian (morphologically rich, Arabic script), a 2026 BabyLM study of morphology-aware vs BPE tokenization for Arabic, and Arabic LLM teams (Fanar) noting that byte-level BPE is inefficient for Arabic script. arllm's explicit root/pattern slot appears to be novel next to this literature.

### Cited Findings
- Fine-Tashkeel (arXiv 2303.14588, Mar 2023): finetunes token-free ByT5 to predict and insert Arabic diacritics — [Fine-Tashkeel](https://arxiv.org/abs/2303.14588)
- H-Net++ (Aug 2025): Persian, 1.4B tokens; −0.159 BPB vs BPE GPT-2-fa; 53% better robustness to ZWNJ corruption; 73.8% morpheme-boundary F1 — [H-Net++](https://arxiv.org/abs/2508.05628)
- Fanar (arXiv 2501.13944, Jan 2025) notes that Arabic characters usually take more than one UTF-8 byte, which makes byte-level BPE inefficient (search snippet) — [Fanar](https://arxiv.org/pdf/2501.13944)
- "BPE vs. Morphology-Aware Tokenization: A Case Study on Arabic Language Modeling at BabyLM Scale" (BabyLM 2026, ACL Anthology) proposes Morfessor+MorphBPE for Arabic (snippet only) — [ACL Anthology](https://aclanthology.org/2026.babylm-main.16/)
- SpaceByte found its space-based rule worse than subword on Chinese, which has no spaces — [SpaceByte HTML](https://arxiv.org/html/2404.14408v3)
- H-Net's gains over BPE are largest where tokenizers are weak (Chinese BPB 0.7404 → 0.7032) — [H-Net HTML](https://arxiv.org/html/2507.07955v2)

### Inferences
- Arabic has spaces, so word slots (SpaceByte/HAT-style) are a sound base. The open issue is clitics inside the slot. arllm's prefix/suffix heads handle them structurally, which H-Net would have to learn.
- Arabic letters are 2 UTF-8 bytes, so a byte-level model spends about twice the local compute per letter. That favours char-level (codepoint) locals for arllm over bytes.

### Gaps
- The full text of the 2026 BabyLM Arabic morphology paper was not read, so there are no numbers.
- No Arabic BPB/BPC results were found for BLT, H-Net, HAT or MEGABYTE.

---

## 6. Exact-match and fair BPC/BPB comparisons across tokenizers

### Takeaway
The field reports bits per byte on the same raw text, with **compute matched (training FLOPs, and often inference FLOPs per byte) and data matched in bytes**. arllm's 1.299 vs 1.216 BPC comparison holds the backbone size fixed, not compute. Under the field's convention, the slot model would get about 5× more backbone FLOPs (more params or more data) before the comparison counts as fair.

### Cited Findings
- SpaceByte compares models at fixed training FLOPs (10^18, 10^19) and reports inference FLOPs per byte, scaling global width per budget — [SpaceByte HTML](https://arxiv.org/html/2404.14408v3)
- H-Net matches bytes per sequence (8192 bytes vs 1792 GPT-2 tokens) and FLOPs to GPT-3 Large/XL, and reports validation BPB — [H-Net HTML](https://arxiv.org/html/2507.07955v2)
- BLT runs a FLOP-controlled scaling study and reports inference-FLOP savings from larger patches — [BLT HTML](https://arxiv.org/html/2412.09871v1)
- HAT compares at matched compute with a smaller backbone than the BPE baseline (e.g. 3.1B vs 4.3B), using byte and word accuracy — [HAT HTML](https://arxiv.org/html/2501.10322v2)

### Inferences
- **For arllm:** (1) Report BPC over every character of the original text, including spaces and punctuation, with the exact join check (decoded string == source). (2) Add a FLOP-matched comparison: spend the 5× saving on a larger backbone (about 5× params, or the same params at 5× tokens). HAT and H-Net show word-level hierarchies stay at BPE parity at matched compute, so arllm may already win at matched FLOPs even if it loses at matched params. (3) Score with the route-marginal likelihood (Idea H); a single-path score overstates bits. (4) Convert BPC to BPB (Arabic letter ≈ 2 bytes) only when comparing with published byte-level numbers, and say so.

### Gaps
- I found no standard published protocol for comparing structured-head morphological LMs with char LMs, beyond the matched-FLOP/BPB convention above.

---

## Ranked shortlist for arllm (my judgment, from the inferences above)
1. **Route/derivation marginalization (Idea H).** Exact likelihood, little compute, aimed at rare rooted words.
2. **Letter-aware slot input (Idea A)** with hashed char n-grams or a 2–3 layer [W]-token char encoder (BLT/HAT).
3. **Root-before-pattern, or a joint bilinear root×pattern head (Idea I)**, plus radical-factored root backoff (Idea J).
4. **A transformer local decoder that cross-attends to the last k slot states (Idea B)**, ablated against the GRU at equal params.
5. **FLOP-matched evaluation (section 6)** before drawing conclusions vs the char LM.
6. Later or speculative: a DeepSeek-style one-slot-ahead MTP auxiliary (Idea F), an H-Net/AU-Net upper stage over slots (Idea D), CALM-style continuous slot latents (Idea G).
