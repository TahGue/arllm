# Byte/character-level, hybrid word/character LMs, and factored output heads (2021–2026), for a slot-per-word Arabic LM

Context: the target design gives each word one "slot". The slot first predicts a route (morphological / memorized word / spelled-out), then factors (pattern, root, affixes), with a character fallback. The constraint is one consumer GPU and about 100M words of data. Facts confirmed by fetching the source in this session carry a link. Items marked "(not re-verified this session)" come from well-known papers whose abstract or repo I did not re-fetch. Confirm their numbers before quoting them.

## Q1. Hierarchical word-then-character models: which are closest to "one slot per word"?

### Takeaway
The closest published match is the **Hierarchical Autoregressive Transformer (HAT, Neitemeier et al., 2025)**. It splits on whitespace, uses a char encoder to make one word embedding, a word-level backbone, and a char decoder that spells the next word until an end-of-word token. That is exactly a slot with a pure "spell-out" route. **SpaceByte** is the best-documented model that is feasible on one GPU and patches on word boundaries. **Matthews et al. 2018** and **Mielke & Eisner 2019** (both pre-2021) are the closest prior art for the *route* idea: a word slot generated either as a whole word, as morphemes, or char by char. BLT, H-Net, MrT5, CANINE, Charformer and ByT5 are less direct fits, since they learn or fix boundaries that are not words.

### Cited Findings

**HAT: Hierarchical Autoregressive Transformers (Neitemeier et al., Aleph Alpha, arXiv 2501.10322)**
- Mechanism: UTF-8 bytes are split at Unicode whitespace, which stays attached to the preceding word. The splitter is the only non-trainable step, and the method is "agnostic to the type of splitting rule" (fixed 8-byte splits were also tested). — [arXiv HTML](https://arxiv.org/html/2501.10322v2)
- The encoder is a small bidirectional transformer over a word's bytes, and the output at a prepended [W] token is the word embedding. A causal word-level backbone produces a "predictive word embedding". A small causal char decoder receives that embedding concatenated with the next word's characters. It is trained with char cross-entropy, and the word ends on a [W] target. At inference the decoder loops until it emits [W], then the finished word is re-encoded. — [arXiv HTML](https://arxiv.org/html/2501.10322v2)
- Sizes: encoder/decoder have 3 layers and 6 heads at the 1B/3B scales, and 4 layers and 8 heads at 7B, about 23M–55M params. Backbones are 16 layers (1.1B), 24 (3.1B) and 32 (7.0B), with head dim 128. — [arXiv HTML](https://arxiv.org/html/2501.10322v2)
- Results (zero-shot, hierarchical vs BPE): at 1B, LAMBADA 56.5 vs 53.7, MMLU 26.0 vs 27.6, TriviaQA 9.6 vs 15.3. At 7B, LAMBADA 67.4 vs 66.0, word accuracy 39.0 vs 39.2. The two are broadly on par, and HAT is much more robust to input perturbations. Trained on DCLM-Baseline, about 1.2T bytes. — [arXiv HTML](https://arxiv.org/html/2501.10322v2); [abstract](https://arxiv.org/abs/2501.10322)
- Compute: step time on 256 H100s was 0.9s vs 0.9s (1B) and 4.5s vs 4.7s (7B). Continued pretraining on German ran about 1.9× faster than with BPE, because BPE fragments German. KV cache is estimated 6–13% smaller. — [arXiv HTML](https://arxiv.org/html/2501.10322v2)
- Code: none linked in the parts of the paper I read. — [arXiv HTML](https://arxiv.org/html/2501.10322v2)

**SpaceByte (Slagle, NeurIPS 2024, arXiv 2404.14408)**
- Mechanism: a byte-level transformer with larger "global" blocks inserted in the middle layers. The global blocks run only after a "spacelike" byte, meaning one that "does not encode a letter, number, or UTF-8 continuation byte", when that byte is not preceded by another spacelike byte. In effect the global model gets one position per word. — [arXiv HTML](https://arxiv.org/html/2404.14408)
- Compute-controlled BPB at 10^19 FLOPs (PG-19 / arXiv / Github): SpaceByte 1.009 / 0.748 / 0.500. SentencePiece Transformer 0.989 / 0.768 / 0.508. MegaByte 1.083 / 0.822 / 0.570. Byte Transformer 1.138 / 0.909 / 0.655. SpaceByte with fixed patches 1.112 / 0.804 / 0.552, so word-boundary patching is what makes the difference. — [arXiv HTML](https://arxiv.org/html/2404.14408)
- Larger run: SpaceByte-793M+184M on about 30B bytes reached 0.918 / 0.663 / 0.411, vs a subword Transformer-1B at 0.908 / 0.666 / 0.400 and MambaByte-353M at 0.930 / 0.663 / 0.396. — [arXiv HTML](https://arxiv.org/html/2404.14408)
- Feasibility: all models were trained on a single 40GB A40 or A100. The largest took about 10 days on one A100. The 10^19-FLOP models are 201M+50M params. Code: [github.com/kjslag/spacebyte](https://github.com/kjslag/spacebyte). — [arXiv HTML](https://arxiv.org/html/2404.14408)

**Learn Your Tokens: word-pooled tokenization (Thawani et al., EMNLP Findings 2023, arXiv 2310.11628)**
- Characters or bytes are pooled at word boundaries into word representations. A main LM runs over the words, and each word's characters are then decoded *in parallel*. Reported to beat subword and byte models by "over 300%" on next-word prediction, and by about 30× on rare words. No official code link on the abstract page. — [arXiv](https://arxiv.org/abs/2310.11628)

**BLT: Byte Latent Transformer (Pagnoni et al., Meta, arXiv 2412.09871)**
- Bytes are grouped into dynamically sized patches whose boundaries come from the entropy of the next byte, according to a small byte LM. Predictable spans get long patches. — [arXiv](https://arxiv.org/abs/2412.09871)
- It has a FLOP-controlled scaling study up to 8B params and 4T bytes, and scales better than token models at fixed inference cost. The repo README says 8T bytes. — [arXiv](https://arxiv.org/abs/2412.09871); [GitHub](https://github.com/facebookresearch/blt)
- The "up to 50% fewer inference FLOPs" figure and the local-encoder/decoder plus hash n-gram embedding details come from the paper body (not re-verified this session).
- Code: [facebookresearch/blt](https://github.com/facebookresearch/blt), licensed CC-BY-NC-4.0. It includes training code (built on Meta Lingua), a `debug.yaml` small config, the entropy model `facebook/blt-entropy`, and gated 1B/7B checkpoints. It was tested on H100, needs PyTorch nightly and a pinned xformers, and the README calls the data prep "not well tested". — [GitHub](https://github.com/facebookresearch/blt)

**H-Net: dynamic chunking (Hwang, Wang, Gu, arXiv 2507.07955)**
- Learned, content-dependent chunking is trained end to end. A 1-stage byte H-Net beats a compute- and data-matched BPE Transformer. A 2-stage H-Net matches a token Transformer twice its size. Gains are larger for languages with weak tokenization heuristics (Chinese, code), and data efficiency on DNA improves about 4×. — [arXiv](https://arxiv.org/abs/2507.07955)
- Code: goombalab/hnet on GitHub (not re-verified this session).

**AU-Net: Autoregressive U-Net, "From Bytes to Ideas" (Videau et al., arXiv 2506.14761)**
- Bytes are pooled into words, then word pairs, then groups of up to 4 words, so deeper stages predict several words ahead. Shallow hierarchies "tie strong BPE baselines". The paper also claims transfer to low-resource languages and good char-level task handling. — [arXiv](https://arxiv.org/abs/2506.14761)

**MEGABYTE (Yu et al., NeurIPS 2023, arXiv 2305.07185)**
- A global model runs over fixed-size byte patches and a local model within each patch, giving sub-quadratic attention and competitive long-context LM. — [arXiv](https://arxiv.org/abs/2305.07185)
- SpaceByte's controlled comparison shows MEGABYTE's fixed patches lose to word-boundary patches: 1.083 vs 1.009 BPB on PG-19. — [SpaceByte](https://arxiv.org/html/2404.14408)

**Hourglass / Dynamic Token Pooling (Nawrot et al.)**
- Dynamic Token Pooling (ACL 2023, arXiv 2211.09761) learns segment boundaries in a shortened-middle (hourglass) Transformer. Boundary predictors include Gumbel end-to-end, supervised from unigram tokenizer segmentation, entropy spikes, and linguistic units. It is evaluated char-level across morphologically diverse languages and is "faster and more accurate" than vanilla and fixed pooling at equal compute. — [arXiv](https://arxiv.org/abs/2211.09761)
- The original Hourglass paper (Nawrot et al., 2021) is arXiv [2110.13711](https://arxiv.org/abs/2110.13711), and code is at github.com/PiotrNawrot/dynamic-pooling (not re-verified this session).

**MrT5 (Kallini et al., arXiv 2410.20771)**
- A ByT5 variant whose learned delete gate drops tokens after a few encoder layers. It cuts sequence length "by up to 75%" with minimal change in BPB, learns language-specific compression rates, and matches ByT5 on XNLI and TyDi QA. It is encoder-side only, so it does not structure the output. — [arXiv](https://arxiv.org/abs/2410.20771)

**ByT5, CANINE, Charformer (2021)** (not re-verified this session)
- ByT5 ([2105.13626](https://arxiv.org/abs/2105.13626)) is a plain byte T5 with a heavy encoder.
- CANINE ([2103.06874](https://arxiv.org/abs/2103.06874)) is a char encoder with hash embeddings and strided downsampling (4×). It is encoder-only.
- Charformer ([2106.12672](https://arxiv.org/abs/2106.12672)) uses GBST, a soft learned block-score subword tokenization. It is mostly encoder-side.
- None of the three produces a word-slot output structure.

**Prior art for route-based word slots (pre-2021, but most directly relevant)**
- Matthews, Neubig & Dyer (NAACL 2018), "Using Morphological Knowledge in Open-Vocabulary Neural LMs". Each word is generated by a mixture of three routes: character by character, as a full word form, or as a morpheme sequence from a hand-written morphological analyzer. It beats char models and strong baselines on Finnish, Turkish and Russian, and learns unsupervised morphological disambiguation. Arabic was not tested. — [ACL Anthology](https://aclanthology.org/N18-1130/)
- Mielke & Eisner (AAAI 2019), "Spell Once, Summon Anywhere". A word-level RNN LM is paired with a speller RNN that generates spellings of word types, which makes the model open-vocabulary for novel words. Known-word embeddings combine spelling and context evidence. — [arXiv](https://arxiv.org/abs/1804.08205)

### Inferences
- **Closeness ranking to "one slot per word":**
  1. HAT, which is exactly one slot per whitespace word with a char decoder;
  2. Learn-Your-Tokens, the same but with a parallel char decoder;
  3. SpaceByte, one global position per word, but output stays byte-by-byte from the local model;
  4. AU-Net, word-level first stage;
  5. Dynamic pooling with whitespace or linguistic boundaries;
  6. BLT and H-Net, learned non-word boundaries;
  7. MEGABYTE, fixed patches;
  8. MrT5, CANINE, Charformer and ByT5, which are encoder-side compression only.
- **Plug-in for the slot design:**
  - Take the HAT skeleton: char encoder → word backbone → per-slot head.
  - Replace HAT's single char decoder with a route classifier on the predictive word embedding. Route A (morph) is a small factor head for pattern, then root, then affixes. Route B (memorized word) is a softmax or pointer over a word table. Route C (spell-out) is HAT's char decoder, which doubles as the fallback.
  - This is Matthews et al. 2018 rebuilt on a HAT or SpaceByte backbone. The training loss is the marginal over routes when the analyzer is ambiguous. Alternatively, supervise the route with analyzer output (for example CAMeL Tools) and add char-level loss.
- **Arabic caveat:** Arabic clitics (و, ف, ب, ل, ال, pronoun suffixes) attach without whitespace. A whitespace slot therefore holds a clitic-bearing "word", which helps the morph route because affixes become factors.
- **Feasibility:** SpaceByte models of 200M+50M at 10^19 FLOPs trained on one A100. 100M Arabic words is about 1–1.2GB of UTF-8 text (roughly 2 bytes per Arabic letter). That fits this regime, and a ~100–250M-param word-slot model is realistic on a 24GB consumer GPU, though slower than an A100.
- **Code to start from:** the SpaceByte repo is the simplest single-GPU codebase. BLT's code is heavy (H100, xformers nightly, SLURM) and non-commercial.

### Gaps
- No official HAT code was found. HAT, BLT, H-Net and AU-Net numbers are all at 1B+ scale, and no 100M-word results were found.
- No published byte/char hierarchical model was found that is evaluated on Arabic specifically.
- MEGABYTE's exact patch sizes and BPB numbers, and BLT's FLOP-savings figure, were not re-verified this session.

## Q2. Structured / factored / hierarchical output heads

### Takeaway
The pieces of the slot head all exist separately:
- the route mixture (Matthews 2018);
- class-based or hierarchical factorization (route → factor);
- adaptive softmax for a large memorized-word table;
- a char decoder for open vocabulary (HAT, Spell-Once);
- copy, cache or kNN memory for rare or memorized words.

Mixture of Softmaxes is mostly about the softmax bottleneck and matters less at this scale.

### Cited Findings
- **Route mixture over generation modes** (char / word / morph), trained as a latent mixture with a morphological analyzer. — [Matthews et al. 2018](https://aclanthology.org/N18-1130/)
- **Word softmax plus speller for OOV** ("spell once, summon anywhere"). — [Mielke & Eisner 2019](https://arxiv.org/abs/1804.08205)
- **Char decoder conditioned on a word-level predictive embedding**, ending on an end-of-word token, which serves as a fully open-vocab "head". — [HAT](https://arxiv.org/html/2501.10322v2)
- Older output-head methods (not re-verified this session):
  - **Adaptive softmax** (Grave et al. 2016, [arXiv 1609.04309](https://arxiv.org/abs/1609.04309)): frequency-clustered vocabulary with a short head and smaller tail clusters. It reported large GPU speedups (about 2–10×) over full softmax.
  - **Mixture of Softmaxes** (Yang et al. 2017, [arXiv 1711.03953](https://arxiv.org/abs/1711.03953)): breaks the softmax low-rank bottleneck. It was SOTA PTB/WT2 perplexity at the time, but costs K softmaxes.
  - **kNN-LM** (Khandelwal et al. 2019, [arXiv 1911.00172](https://arxiv.org/abs/1911.00172)): interpolates the LM with nearest-neighbor retrieval over a datastore of (context vector, next token). WikiText-103 perplexity went to 15.79, with gains concentrated on rare tokens.
  - **Copy-Generator / "Copy is All You Need"** (Lan et al., ICLR 2023, [arXiv 2307.06962](https://arxiv.org/abs/2307.06962)): copies phrases from an indexed corpus.
  - **Kawakami et al. 2017** (["Learning to Create and Reuse Words"](https://arxiv.org/abs/1704.06986)): char LM plus a cache that copies previously generated words, an early form of the "memorized word" route.

### Inferences
- **Concrete factored slot head (per slot, given word state h):**
  - p(word) = Σ_route p(route|h) · p(word|route,h)
  - morph route: p(pattern|h) · p(root|h,pattern) · p(affix-bundle|h,pattern,root), deterministically realized to a surface form;
  - memo route: adaptive softmax over the top 50–100k surface forms;
  - spell route: HAT-style char decoder.
  - Because several routes can yield the same surface string, exact likelihood (needed for BPC) requires marginalizing over routes and analyses for the gold word. This is feasible because an analyzer returns a small analysis set per word, as in Matthews et al.
- **Root vocabulary:** roughly 5–10k triliteral/quadriliteral roots (a common estimate; not sourced here) is a small softmax. Patterns (wazn) number in the hundreds, and affix bundles are combinatorial but sparse. The head is therefore cheap, unlike a 500k surface-form softmax.
- **Word memory:** a kNN or cache memory can serve as the memo route at inference with no retraining. It is cheap at 100M words, a datastore of about 100M vectors, or a subset.

### Gaps
- No 2021–2026 paper was found that does root/pattern-factored output prediction for Arabic LM. The search was limited, so this is not definitive.
- Adaptive softmax, MoS, kNN-LM and CoG numbers were not re-fetched this session.

## Q3. Multi-token prediction and auxiliary objectives that could predict word factors

### Takeaway
Meta's multi-token prediction (n independent heads on a shared trunk) is a proven auxiliary-head pattern. Its gains are documented at large scale. The same "extra heads on a shared trunk" pattern maps directly to factor heads (pattern, root, affix) as auxiliary losses on each word slot.

### Cited Findings
- MTP (Gloeckle et al. 2024, arXiv 2404.19737): n independent output heads on a shared trunk predict the next n tokens. With no training-time overhead, 13B models solve 12% more HumanEval and 17% more MBPP problems, and 4-token models run up to 3× faster at inference. Benefits grow with model size. — [arXiv](https://arxiv.org/abs/2404.19737)
- Small-scale caveat: the abstract does not report LM gains for small models. It only says MTP aids induction heads on small algorithmic tasks. — [arXiv](https://arxiv.org/abs/2404.19737)
- AU-Net's deeper stages implicitly predict several words ahead, a hierarchical form of multi-unit prediction. — [arXiv](https://arxiv.org/abs/2506.14761)

### Inferences
- **Factor heads as auxiliary losses:** the factor heads can be added as auxiliary losses even when the main prediction is char-level, as in HAT. Each predicts pattern, root and affix of the *next* word from the backbone state, using analyzer labels as silver supervision. Ambiguous analyses can use soft targets or a marginalized loss.
- **Next-next-word head:** an MTP-style head can predict the root of word t+2, which may encourage longer-range planning.
- **Scale caution:** since the MTP paper says benefits grow with size, MTP proper may give little at about 100M params. Factor heads are a different bet because they inject external morphological knowledge.

### Gaps
- No source was found that tests MTP or factor-auxiliary heads on small (<300M) char/word hierarchical LMs or on Arabic.

## Q4. Measuring fairly across tokenizers

### Takeaway
Report **bits per character** over a fixed Arabic normalization (or bits per UTF-8 byte) on identical raw test text, summing the *full* log-probability of the text. That includes the route marginal and the end-of-word/space cost. BPB is the field standard (Pile, SpaceByte, MrT5, SuperBPE), but a Nov 2026 paper shows it is not truly tokenizer-neutral. Pair it with downstream or held-out word-level checks.

### Cited Findings
- BPB normalizes total log-loss by the UTF-8 byte count of the target text. Gao et al. (2020) favored it over BPC and perplexity for tokenization invariance, and SuperBPE and FLEXITOKENS use it for the same reason. — [search summary of SuperBPE](https://arxiv.org/pdf/2503.13423); [FLEXITOKENS](https://arxiv.org/pdf/2507.12720)
- SpaceByte reports all comparisons (subword, byte, MegaByte, MambaByte) in bits per byte at matched FLOPs. — [SpaceByte](https://arxiv.org/html/2404.14408)
- MrT5 reports BPB vs ByT5. — [arXiv](https://arxiv.org/abs/2410.20771)
- Schaeffer & Koyejo, "Tokenizer Myths and Where To Find Them" (arXiv 2611.04215, Nov 2026):
  - BPB = tokens/byte × bits/token, and the two factors do not cancel. Even untrained models show BPB preferring some tokenizers.
  - BPB correlates only weakly with downstream performance.
  - The unigram-normalized loss's 0.989 correlation with BPB drops to 0.057 once a confounder is fixed.
  - They state a "tokenizer trilemma": "choosing a metric is choosing a research question". — [arXiv](https://arxiv.org/abs/2611.04215)
- Cross-lingual BPB comparison: the language with the higher byte premium gets a lower BPB, which is why Arabic, at 2 bytes per letter, looks "better" per byte than English. — [Apples to Apples? (arXiv 2608.25089)](https://arxiv.org/pdf/2608.25089)
- Tokenizer differences can shift perplexity by up to 21.6% on WikiText-2. — [LessWrong, weighted perplexity benchmark](https://www.lesswrong.com/posts/csNk8ECk9SiKHkw35/the-weighted-perplexity-benchmark-tokenizer-normalized)

### Inferences
- **For an Arabic-only comparison** (slot model vs BPE vs byte baseline), use bits per *character*, not bits per byte. Arabic letters are 2 bytes in UTF-8, so BPB roughly halves the numbers and confuses comparisons with English literature. Fix a normalization first (alef/ya/ta-marbuta handling, diacritics stripped or kept, tatweel removed) and apply the same one to all systems.
- **The slot model must score text exactly.** log p(text) = Σ_slots log Σ_routes,analyses p(...), plus the whitespace/end-of-word decision. Otherwise it gets an unfair advantage by not paying for spelling or boundaries. Any lossy normalization the morph route applies when realizing a surface form must be reflected in the scoring.
- **Recommended report:**
  - BPC at matched training FLOPs and matched data, as in SpaceByte's 10^18/10^19 FLOP setup;
  - BPC split by word frequency bucket (rare/OOV vs frequent), where kNN-LM and Learn-Your-Tokens report their largest gains;
  - at least one downstream or diagnostic metric, given the Schaeffer & Koyejo finding.

### Gaps
- No standard Arabic BPC benchmark split for small LMs was identified in this search.
- "Apples to Apples?" was only seen as a search snippet, not read in full.
