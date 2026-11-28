# Chinese Sub-Character and Phonetic Modeling, and How It Carries Over to Arabic Root-and-Pattern Morphology (arllm slot model)

Scope note: 15 tool calls. Numbers below were checked against the paper text (arXiv HTML) where marked. Claims I could only confirm at abstract level say so. Items from background knowledge that I did not re-verify this session are in the Gaps sections, not in Cited Findings.

## Q1. Sub-character tokenization and embeddings (SubChar, radicals and components, Glyce, ChineseBERT glyph, cw2vec): what gained the most, and when does sub-character info help?

### Takeaway
The cleanest, best-ablated result is SubChar (Si et al., TACL 2023). Encoding each character as a short glyph or pronunciation code and then running BPE over those codes gives about +0.6 average accuracy over a character tokenizer and up to about 40% shorter sequences. The main payoffs are efficiency and robustness, not raw accuracy, and a random non-linguistic encoding works about as well on accuracy. Glyph and radical embeddings (Glyce, ChineseBERT, JWE, cw2vec) give gains of 1–2 points, mostly on character- and word-level tasks. The gains are small in the lowest-data regime.

### Cited Findings
- **SubChar (Si, Zhang, Chen, Qi, Wang, Liu, Wang, Liu, Sun; arXiv 2021, TACL 2023).** It tests pronunciation encodings (pinyin, zhuyin) and glyph encodings (stroke, Wubi, Zhengma, Cangjie), plus non-linguistic controls (byte, random index). Each character is turned into a code string, a "#" separator closes the code, and a sub-word vocabulary is then trained on the encoded corpus — [arXiv HTML v3](https://arxiv.org/html/2106.00400v3)
- SubChar sequence length on iFLYTEK (average tokens): char 289.0, sub-word 255.2, Wubi 183.2, Pinyin 185.2, Pinyin-NoIndex 175.4. That is about 37–39% shorter than char. The paper says "as much as 40%". Fine-tuning time is 68.9% of the char baseline on iFLYTEK, and the tokenized pretraining corpus is 74.7% of the char baseline's size — [arXiv HTML v3](https://arxiv.org/html/2106.00400v3)
- SubChar average downstream accuracy: 6-layer model on a 2.3G corpus, char 70.75, sub-word 70.83, SubChar-Wubi 71.36, SubChar-Pinyin 71.42. 12-layer on 22.1G, char 72.81 vs Pinyin 73.42. The biggest per-task gains are iFLYTEK (55.83→58.81) and CLUEWSC (63.39→65.90). TNEWS drops slightly (64.19→63.68) — [arXiv HTML v3](https://arxiv.org/html/2106.00400v3)
- On character-level tasks, results are mixed. CMRC span extraction drops (char 56.58 vs Pinyin 55.18), and CLUENER improves (69.61→70.77). Merging across character boundaries hurts tasks that need exact character spans — [arXiv HTML v3](https://arxiv.org/html/2106.00400v3)
- **Key ablation:** byte and random-index encodings "perform competitively". The accuracy gain comes from shorter, merged sequences, not from linguistic content. Linguistic encodings add robustness and efficiency. Adding Chinese word segmentation changed averages by only −0.3 to +0.2 — [arXiv HTML v3](https://arxiv.org/html/2106.00400v3)
- SubChar uses a 22,675-entry vocabulary, matching Chinese BERT. At 40K and 60K, NoIndex is still shorter than sub-word (iFLYTEK 166.1 vs 188.9 at 40K, 164.0 vs 176.2 at 60K), but the gap narrows as vocabulary grows. The paper argues that sub-character units compose rare characters cheaply and free vocabulary slots for multi-character units. It does not test low-resource settings directly — [arXiv HTML v3](https://arxiv.org/html/2106.00400v3)
- **ChineseBERT (Sun et al., ACL 2021), glyph part.** Each character is rendered in three fonts (FangSong, XingKai, LiShu) as 24×24 images. The images are stacked, flattened to 2,352 dimensions, and passed through an FC layer rather than a CNN — [arXiv HTML](https://arxiv.org/html/2106.16038v3)
- **Glyce (Meng et al., NeurIPS 2019).** It runs a CNN over character images using historical scripts (bronzeware, seal script), with a "Tianzige" 2×2 CNN that mirrors radical layout and an auxiliary image-classification objective. It reports consistent gains over ID-based embeddings across many Chinese tasks. I did not retrieve per-component ablation numbers — [arXiv 1901.10125](https://arxiv.org/abs/1901.10125v2); [code](https://github.com/ShannonAI/glyce)
- **cw2vec (Cao et al., AAAI 2018).** It uses stroke n-grams, in the style of fastText, for word embeddings and reports beating word2vec, GloVe, CWE (character), JWE (component) and GWE (pixel glyph) on similarity, analogy, classification and NER — [AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/12029). In a third-party table, one word-similarity column shows JWE 0.4734 vs cw2vec 0.5529 — [arXiv 1906.04287](https://arxiv.org/pdf/1906.04287)
- JWE (Yu et al., EMNLP 2017) jointly learns word, character and component (radical) embeddings — [W18-3011 background](https://aclanthology.org/W18-3011.pdf). Sun et al. (2014) add a softmax that predicts each character's radical as an auxiliary target in a character-embedding model, and a 2018 IJCAI paper builds a radical→character→word hierarchy — [search summary: arXiv 1404.4714](https://arxiv.org/pdf/1404.4714v1.pdf); [IJCAI 2018](https://ijcai.org/proceedings/2018/608.md)
- **2026 follow-up on glyphs.** An MRL 2026 workshop paper on glyph-based Chinese language modeling finds that the glyph advantage needs both spatially coherent input and a ViT with 2D positional encodings — [ACL Anthology 2026.mrl-1.3](https://aclanthology.org/2026.mrl-1.3.pdf) (seen only in a search summary; not read in full)

### Inferences
- The SubChar result and its random-encoding control point the same way. Most of the gain from sub-character tokenization comes from sharing statistics between units and from shorter sequences, not from the "meaning" of radicals. In arllm, every word already sits in one slot, so length is fixed. Expect less efficiency benefit and more benefit from parameter sharing for rare words.
- **Arabic mapping 1 (SubChar ≈ root/pattern code strings).** arllm already does what SubChar does, but in a structured way. The spelled-out fallback for open-class words is like SubChar's encoded stream. A cheap ablation in SubChar's style: replace real roots with random 3-consonant IDs while keeping the same partition of words. If loss barely changes, the root factor is acting as a hashing or sharing device rather than as morphology. This mirrors SubChar's random-index control.
- **Arabic mapping 2 (cw2vec ≈ root-consonant n-grams).** For the spelled-out fallback words, add fastText/cw2vec-style bag-of-n-gram embeddings over consonant skeletons, for example the bigrams ك-ت and ت-ب of كتب. These would be summed into the slot embedding so that words without a parse still share signal with parsed words.
- **Arabic mapping 3 (Glyce/ChineseBERT fusion ≈ slot embedding).** ChineseBERT concatenates [char; glyph; pinyin] and projects with FC. The direct analogue is concat[root_emb; pattern_emb; prefix_emb; suffix_emb; (optional) surface-spelling-CNN] followed by a linear projection, instead of plain summation. It is cheap to test against a summed embedding.
- **Character-span caution.** SubChar's CMRC drop is a warning for arllm. Factored slots can hurt tasks that need exact surface forms, such as diacritized output and orthographic variants. Keep a surface or spelling channel available to the output head.

### Gaps
- I found no rigorous study isolating *rare-character* gains for radical or glyph embeddings with frequency-bucketed results. Glyce, JWE and cw2vec report aggregate scores only (as far as retrieved).
- I did not retrieve Glyce's per-component ablation numbers (Tianzige, multitask image loss) or cw2vec's original tables.
- ChineseBERT's data-size curve exists only as a figure (see Q2). There are no numbers.

## Q2. Phonetic fusion (pinyin input, tones, multi-channel char+pinyin+glyph): is joint better than factored prediction of character and pronunciation?

### Takeaway
On input, fusing pronunciation helps a little: about +1.2 F1 from pinyin and +1.5 from glyph on OntoNotes NER in ChineseBERT, not additive. On output, *auxiliary* pronunciation prediction with fine-grained heads (initial, final, tone) beats coarse whole-syllable prediction in Chinese spell correction (SCOPE, EMNLP 2022). This favors factored multi-head pronunciation targets on a shared encoder. Probing also shows that Chinese PLMs learn little phonetics on their own (Zhang et al. 2022), so phonetics has to be supplied explicitly.

### Cited Findings
- **ChineseBERT pinyin channel.** pypinyin gives the letter sequence, with the tone appended as a special token and padding to 8. A width-2 CNN with max-pool produces the pinyin vector. Char, glyph and pinyin vectors are concatenated and an FC layer gives the "fusion embedding", which is added to the position embedding — [arXiv HTML](https://arxiv.org/html/2106.16038v3)
- **ChineseBERT ablation (OntoNotes 4.0 NER test F1).** RoBERTa 80.37. ChineseBERT 81.65. Without glyph 80.13 (−1.52), without pinyin 80.48 (−1.17), without both 79.76 (−1.89). The two channels overlap a lot. The "without both" row falls below RoBERTa, which the authors put down to less pretraining data and fewer steps — [arXiv HTML](https://arxiv.org/html/2106.16038v3)
- ChineseBERT on training-set size (10–90% of OntoNotes). It beats BERT and RoBERTa at every size, but "the gain is slight below 30%" and larger above. Fusion helps more once there is enough supervised data. Results are shown only in a figure, and the paper's training-step counts are inconsistent (500K/280K in the text vs 1M in Table 1) — [arXiv HTML](https://arxiv.org/html/2106.16038v3)
- **SubChar pinyin "NoIndex".** Making homophones map to identical codes makes the model invariant to homophone typos. TNEWS accuracy at 37.5% homophone noise is char 25.20 vs NoIndex 63.28 (unchanged from clean). The clean-data cost is small: 63.28 vs char 64.10 — [arXiv HTML v3](https://arxiv.org/html/2106.00400v3)
- **SCOPE (Li et al., EMNLP 2022).** A shared encoder feeds two parallel heads, one for spelling correction and one for fine-grained Chinese Pronunciation Prediction (CPP). Training uses adaptive task weighting and inference uses iterative correction. It reached SOTA on three SIGHAN benchmarks, and ablations support both adaptivity and fine granularity — [arXiv 2210.10996](https://arxiv.org/abs/2210.10996). (In background knowledge, "fine-grained" means separate initial, final and tone predictions. The abstract does not spell this out, so see Gaps.)
- **Probing (Zhang, Zheng, Yan, Qiu; arXiv Dec 2022, "Investigating Glyph-Phonetic Information for Chinese Spell Checking").** Chinese PLMs encode glyph information well above a random control but carry "little phonetic information". Fine-tuning on CSC barely changes the probes, so this information comes from pretraining — [ar5iv 2212.04068](https://ar5iv.labs.arxiv.org/html/2212.04068)
- Disentangled phonetic representation for CSC (DORM, ACL 2023) is a further line on separating phonetic from character channels — [arXiv 2305.14783](https://arxiv.org/pdf/2305.14783) (title only; not read)

### Inferences
- The evidence favors **factored, auxiliary pronunciation heads on a shared trunk** over one joint softmax over (character × pronunciation). The analogue for arllm: predict the slot's undiacritized identity (root, pattern skeleton, affixes) and the diacritic layer as separate heads. Also split the diacritic layer itself SCOPE-style: case ending (إعراب) vs internal stem vowels vs shadda/sukun, rather than one "full vocalized pattern" class.
- Arllm's patterns are already *vowelled* templates (مَفْعُول), so the pattern factor merges morphology and pronunciation. The SCOPE result suggests splitting it into a consonantal template (مفعول) plus a vowel-melody head. A cleaner split is template plus a separate case/mood ending head, since case endings depend on syntax while stem vowels are mostly lexical.
- **SubChar NoIndex ≈ an undiacritized-input channel.** Feed an undiacritized view of the slot as an extra input channel, or train with random diacritic dropout. This should make the model robust to the partly or fully undiacritized text it will see outside Tashkeela, much as NoIndex is robust to homophone typos.
- The probing result (PLMs learn little phonetics unaided) argues for keeping diacritics as an explicit factor or target, not hoping they emerge from the surface spelling.

### Gaps
- I found no head-to-head study of *joint* (one softmax over character+pinyin pairs) vs *factored* (separate heads) prediction in Chinese LMs. The evidence is indirect, from auxiliary-task ablations.
- I did not retrieve SCOPE's exact ablation deltas or confirm the initial/final/tone head design from the paper text.
- I found no explicit tone-modeling ablations (for example tone-as-separate-embedding vs tone inside the pinyin string) in this session.

## Q3. Chinese spelling correction and polyphone disambiguation (close to choosing Arabic diacritics): which methods work best?

### Takeaway
For polyphones, the best approach is a BERT encoder with a classifier restricted or weighted to the candidate pronunciations of the target character. g2pW's *conditional weighted softmax* (soft weights conditioned on the character and its POS) scored 99.08% on CPP and beat hard candidate masking. For spelling correction, multimodal models (PLOME, ReaLiSe, SCOPE) lead SIGHAN, but their reported gains shrink a lot under cleaned or deduplicated evaluation.

### Cited Findings
- **g2pW (Chen et al., INTERSPEECH 2022).** BERT plus a conditional weighted softmax over pronunciations, with learnable weights conditioned on the target polyphonic character and its POS tag. Soft weighting beat the hard masking of earlier work. Test accuracy on the public CPP dataset was 99.08%, +0.25 points over the previous SOTA (PDF with BERT), which needs an extra lattice dictionary. The POS tagger is trained jointly — [arXiv 2203.10430](https://arxiv.org/abs/2203.10430v4); [code](https://github.com/GitYCC/g2pW/blob/master/README.md). The figure is the authors' own report.
- **SIGHAN correction F1 as reported.** SIGHAN13: ReaLiSe ~84.1, SCOPE ~84.3, PLOME ~77.9. SIGHAN15: ReaLiSe ~77.8, PLOME ~77.2, SCOPE ~80.7. These are taken from SCOPE's tables, and the row labels in the snippet were garbled — [arXiv 2210.10996](https://arxiv.org/pdf/2210.10996)
- **Benchmark problems.** An ACL 2024 short paper manually fixed SIGHAN and retrained four models. SCOPE's SIGHAN13 correction F1 dropped to about 61.9 and PLOME's to about 73.9 — [ACL 2024 short 19](https://aclanthology.org/2024.acl-short.19.pdf). Separately, 799 of 824 SIGHAN test correction pairs also appear in training. Under an "isolation" split, PLOME scores F1 39.70 and ReaLiSe 28.11, with BERT, RoBERTa and ChineseBERT at about 28–33 — [ar5iv 2212.04068](https://ar5iv.labs.arxiv.org/html/2212.04068)
- On the newer CSCD-NS dataset, correction F1 is ReaLiSe 36.9 vs SCOPE 41.9 — [arXiv 2504.07661](https://arxiv.org/pdf/2504.07661)
- **Arabic parallels already published.** Zalmout & Habash (ACL 2020) jointly model diacritization, lemmatization, normalization and fine-grained morphological tagging, with about 20% relative error reduction on MSA and 11% on Egyptian (the metric is not confirmed from the snippet) — [ACL 2020.acl-main.736](https://aclanthology.org/2020.acl-main.736.pdf). Alqahtani, Mishra & Diab (ACL 2020) train diacritic restoration jointly with segmentation, POS and syntactic diacritization, and approach analyzer-based SOTA without an analyzer — [arXiv 2006.04016](https://arxiv.org/abs/2006.04016)

### Inferences
- **g2pW → arllm diacritic head.** For each slot, the set of valid vocalizations is limited by root and pattern, since a pattern fixes most stem vowels. Use a candidate-conditioned softmax. Logits cover only the diacritizations allowed for that (root, pattern), with *soft* learned weights conditioned on pattern ID and predicted POS/case, not a hard mask. g2pW's soft-over-hard result suggests a soft mask is more robust when the parse is wrong.
- Joint POS in g2pW, and joint tagging in Zalmout & Habash and in Alqahtani et al., all support adding an auxiliary syntactic-role or case head. That head would feed the إعراب (case-ending) diacritic in arllm.
- **Evaluation hygiene.** The SIGHAN leakage finding applies directly. Tashkeela and the Quran contain heavy verse and phrase repetition, so diacritization or LM evaluation should use a split deduplicated at the n-gram or verse level. Otherwise memorized vocalizations will inflate scores.

### Gaps
- I did not confirm the Zalmout & Habash metric (DER vs overall accuracy) from the paper text.
- I found no Arabic diacritization paper that directly adopts g2pW's conditional weighted softmax. This looks like an open niche (absence of evidence, not a confirmed fact).

## Q4. How do Chinese LLM tokenizers handle thousands of characters (byte-level BPE vs character vocab; Qwen, GLM, Baichuan; vocab-size studies; per-language efficiency)?

### Takeaway
Chinese LLM labs moved to large byte-level or byte-fallback BPE vocabularies (Baichuan 2: 125,696, up from 64K) that include common characters and multi-character words. Chinese-LLaMA added 20K Chinese tokens to LLaMA's 32K. Chinese token counts fall roughly by half relative to LLaMA-32K. Recent tokenizer studies warn that fertility alone misleads, and that large vocabularies do not by themselves give better models.

### Cited Findings
- Baichuan 2 uses BPE with a 125,696-token vocabulary (Baichuan 1: 64,000), with special handling for numbers and code — [DataLearner summary](https://www.datalearner.com/en/blog/baichuan-2nd-gen-open-source-llm-baichuan); [Liner summary](https://liner.com/ko/review/baichuan-2-open-largescale-language-models)
- Compression vs LLaMA-2 (32K), with different metrics per paper. Baichuan2-Sum lists LLaMA 2 at 1.037 vs Baichuan 2 at 0.498, about half — [arXiv 2401.15496](https://arxiv.org/pdf/2401.15496). Orion-14B reports Chinese 0.554 vs 1.377 and English 1.077 vs 1.153 — [arXiv 2401.12246](https://arxiv.org/pdf/2401.12246). Megrez-Omni reports bytes/token on Chinese of 3.64 for Baichuan2 vs 1.87 for Llama2 — [arXiv 2502.15803](https://arxiv.org/pdf/2502.15803). Index SLM reports tokens/char on Chinese of 0.6137 vs 1.4563 — [arXiv 2607.09885](https://arxiv.org/pdf/2607.09885)
- Chinese-LLaMA/Alpaca (Cui, Yang, Yao; arXiv 2023) adds 20,000 Chinese tokens to LLaMA's vocabulary to improve encoding efficiency — [arXiv 2304.08177](https://arxiv.org/abs/2304.08177)
- Chinese has the highest fertility among the studied languages because of its logographic script and lack of word boundaries. Qwen2.5-72B fertility is 2.40 on Chinese vs 1.89 for GPT-4o (formal domain). The paper proposes Single Token Retention Rate because fertility hides how vocabulary is allocated — [arXiv 2510.09947](https://arxiv.org/pdf/2510.09947)
- TokSuite finds that large-vocabulary tokenizers (Qwen-3, Gemma-2, >150K) are comparable to or worse than smaller ones on some metrics — [arXiv 2512.20757](https://arxiv.org/pdf/2512.20757). TokLens (ACL 2026 SRW) defines parity as tokens-per-character relative to English and warns that per-character metrics mislead across scripts — [ACL 2026.acl-srw.18](https://aclanthology.org/2026.acl-srw.18.pdf)
- From the SubChar vocab sweep (Q1): structured sub-character units keep a length advantage over plain sub-word BPE at 22K–60K, but the advantage narrows with size — [arXiv HTML v3](https://arxiv.org/html/2106.00400v3)

### Inferences
- The Chinese industrial answer to "thousands of characters" was simply a bigger BPE vocabulary, not sub-character modeling. Sub-character ideas survive mainly in research on robustness and efficiency. For a single-4090 budget, arllm's factored slot keeps embedding and softmax parameters small. That is the real advantage, which the big-vocab approach pays for in parameters.
- When reporting arllm efficiency, use bytes-per-slot or characters-per-slot and bits-per-character (or per byte) for loss, not per-token fertility. That makes the slot model comparable with BPE baselines, given the warnings in the STRR and TokLens papers.

### Gaps
- I did not retrieve Qwen's tokenizer details from a primary source (background knowledge says byte-level BPE with about 151K vocabulary, and GLM-4 about 150K). They are unverified here.
- I found no Chinese study that trains matched LMs at several vocabulary sizes and reports downstream effects specifically for Chinese.

## Q5. Factored output layers for large character vocabularies (radical then character, hierarchical softmax over components)

### Takeaway
I found no strong, well-ablated Chinese LM that uses a radical→character factored *output* softmax as its main head. Existing work uses radical prediction as an *auxiliary* softmax (Sun et al. 2014) or builds hierarchies on the input side. Hierarchical softmax (Morin & Bengio 2005; Mnih & Hinton 2008) is the generic tool. In practice it is a thinly populated area, so arllm's factored output is relatively novel.

### Cited Findings
- Sun et al. (2014, radical-enhanced character embeddings) predict each character's radical through a softmax layer as part of the training objective, with a hybrid loss — [arXiv 1404.4714](https://arxiv.org/pdf/1404.4714v1.pdf)
- That paper cites hierarchical LMs (Morin & Bengio 2005; Mnih & Hinton 2008) that encode the vocabulary softmax as a tree — [arXiv 1404.4714](https://arxiv.org/pdf/1404.4714v1.pdf)
- An IJCAI 2018 model learns radical (R) → character (C) → word (W) in a chained multi-level structure — [IJCAI 2018](https://ijcai.org/proceedings/2018/608.md)
- Character decomposition has also been used in NMT (Chinese ideograph decomposition with multi-word expressions) — [arXiv 2104.04497](https://arxiv.org/pdf/2104.04497)

### Inferences
- **Arllm output design (from the Chinese evidence plus g2pW):** factor P(slot) = P(type: function-word / parsed / spelled) × P(root | ctx) × P(pattern | root, ctx) × P(affixes | ...) × P(diacritic melody | root, pattern, ctx). This is a 2–3 level class-based softmax where root plays the radical/class role. Condition pattern on root and mask or soft-weight it to the patterns attested with that root (g2pW-style), so that probability mass is not spread over impossible combinations.
- Order: radical→character in Chinese corresponds to root→pattern in Arabic. Pattern→root is also worth an A/B test. Patterns are a small closed set (~hundreds) and are strongly predicted by syntax, so predicting the pattern first may lower perplexity at the first factor. Evaluate on total bits per slot, not per head.
- Keep a full-word "shortcut" logit for the top-K frequent words. Class-based softmaxes are known to lose to flat softmax on frequent items, and a mixture fixes that. This inference has no Chinese-specific source.

### Gaps
- I found no paper with ablations comparing a radical-factored output softmax against a flat character softmax in a Chinese LM. Treat as unstudied, or not found within the search budget.

## Q6. Arabic work that already borrows these ideas (root and pattern embeddings, morphology-aware sub-words, citations of Chinese work)

### Takeaway
Arabic work on morphology-aware tokenization and embeddings exists (Alkaoud & Syed 2020; MorphBPE 2025; Morphemes Without Borders, LREC 2026). Joint diacritization+morphology models exist too (Zalmout & Habash 2020; Alqahtani et al. 2020). I found no Arabic paper that explicitly ports SubChar, ChineseBERT-style multi-channel fusion or g2pW-style candidate softmax. A recent LREC 2026 result is a caution: aligning the tokenizer with morphology is "neither necessary nor sufficient" for root-pattern generation.

### Cited Findings
- Alkaoud & Syed (WANLP 2020) modify Word2Vec and BERT tokenization to match Arabic morphology. Their sub-word Word2Vec beats standard Word2Vec on several Arabic datasets while being about 60% smaller — [ACL 2020.wanlp-1.11](https://aclanthology.org/2020.wanlp-1.11)
- MorphBPE (arXiv 2025) extends BPE with morphological structure and notes that BPE handles non-concatenative root-and-pattern morphology (Arabic, Hebrew) poorly — [arXiv 2502.00894](https://arxiv.org/html/2502.00894v1)
- Morphemes Without Borders (Alakeel, Qwaider, Aldarmaki, Alqahtani; LREC 2026) evaluates the alignment of Arabic and multilingual tokenizers with gold morphological segmentation, and the productive root-pattern generation of 7 LLMs on a new test set. Its finding: "tokenizer morphological alignment is not necessary nor sufficient for morphological generation" — [arXiv 2603.15773](https://arxiv.org/abs/2603.15773)
- Fanar (2025) argues that BPE and byte-level tokenizers miss Arabic morphological structure — [arXiv 2501.13944](https://arxiv.org/pdf/2501.13944)
- Joint diacritization and morphology: Zalmout & Habash, ACL 2020 — [link](https://aclanthology.org/2020.acl-main.736.pdf). Alqahtani, Mishra & Diab, ACL 2020 — [link](https://arxiv.org/abs/2006.04016)

### Inferences
- The Morphemes Without Borders result together with SubChar's random-encoding control suggests one thing. Arllm should prove that its root/pattern factorization helps through generalization tests, not by token-alignment metrics. Concretely: held-out (root, pattern) combinations unseen in training, rare-root perplexity buckets, and nonce-root generation, which is the Arabic version of rare-character tests.
- Arllm's novelty claims would rest on the parts no Arabic paper seems to combine: (a) factored root/pattern output heads, (b) a candidate-conditioned diacritic softmax, (c) multi-channel fused slot embeddings. Each maps onto a specific Chinese paper (Sun 2014 radical softmax, g2pW, ChineseBERT).

### Gaps
- I could not check whether Morphemes Without Borders, MorphBPE or Alkaoud & Syed cite Chinese sub-character work, because the reference lists were not retrieved.
- I did not search Hebrew work (for example Hebrew root-aware LMs), which would be the closest Semitic transfer.
