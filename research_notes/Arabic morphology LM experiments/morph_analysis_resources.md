# Arabic morphological analysis, root extraction, disambiguation and resources (2020-2026): what an experimental LM project can use

Context: the project's current analyzer is AlKhalil Morpho Sys 2 candidates, plus CAMeL Tools in-context features, plus a logistic-regression chooser. It gets 95% exact-root accuracy on Quranic Arabic Corpus (QAC) words, and the oracle ceiling over AlKhalil candidates is 98%. The proposed experiments in each section are inferences. They are not reported results.

## Q1. Neural morphological disambiguation (CAMeLBERT taggers, BERT/seq2seq root extraction, LLM-based analysis): reported accuracies on PATB/QAC

### Takeaway
On MSA (PATB), supervised BERT taggers that rerank analyzer candidates are still the state of the art. CAMeL Tools gets 96.3% all-tags accuracy. The best LLMs (GPT-5.2, Gemini 3), even with 10-shot retrieval ICL, only reach about 86%, and zero-shot they reach 40-49%. No 2020-2026 neural root-extraction result on QAC turned up that beats the project's 95%. Published QAC root numbers are older and lower (73.8% to about 93%). The project's "candidates + reranker" design matches the field's best practice. The most likely gain is a stronger reranker, for example a CAMeLBERT-CA cross-encoder, rather than a different architecture.

### Cited Findings
- Inoue, Khalifa and Habash (Findings of ACL 2022), "Morphosyntactic Tagging with Pre-trained Language Models for Arabic and its Dialects". It fine-tunes CAMeLBERT with one classifier per feature, MADAMIRA-style. It reports +2.6% absolute full-tag accuracy over the previous SOTA on MSA (PATB, about 629k tokens), +2.8% on GLF, +1.6% on EGY and +8.3% on LEV — [arXiv 2110.06852](https://arxiv.org/pdf/2110.06852); [ACL Findings 2022.findings-acl.135](https://preview.aclanthology.org/naacl24-info/2022.findings-acl.135)
- The best MSA configuration is the factored model plus morphological analyzer, which beats Zalmout & Habash (2020). The analyzer added about 0.5% for the factored model at high data sizes (DEV). Code and models are at github.com/CAMeL-Lab/CAMeLBERT_morphosyntactic_tagger — [ar5iv 2110.06852](https://ar5iv.labs.arxiv.org/html/2110.06852)
- There are released HF checkpoints, including a Classical-Arabic-pretrained BERT fine-tuned for MSA POS (`CAMeL-Lab/bert-base-arabic-camelbert-ca-pos-msa`) — [HF model card](https://huggingface.co/CAMeL-Lab/bert-base-arabic-camelbert-ca-pos-msa)
- Adel, Alhafni and Habash (EMNLP 2026, arXiv 2603.16718), "Arabic Morphosyntactic Tagging and Dependency Parsing with LLMs" — [arXiv 2603.16718](https://arxiv.org/html/2603.16718):
  - PATB test set: 63,172 words. All-tags accuracy, zero-shot then best ICL (k=10): Llama4 7.7 then 57.4, Qwen3 13.9 then 76.5, GPT-5.2 39.7 then 86.2, Gemini3 48.8 then 86.6. CAMeL Tools gets 96.3. Tag F1 for CAMeL Tools is 99.6, against 98.5 for the best LLM.
  - Parsing is on CAMeLTB, which includes Classical genres (Quran, Odes, Hayy). With gold tokenization, LAS goes from 78.3 to 88.2 (Gemini3) and from 72.8 to 85.0 (GPT-5.2), against 87.5 / 89.3 for CamelParser2.0 / 2.1. On raw text, LLM Tok F1 reaches 96-98, against 98.0 for CamelParser.
  - Lemma accuracy is not evaluated. Code: [github.com/CAMeL-Lab/arabic-morphosyntax-llm](https://github.com/CAMeL-Lab/arabic-morphosyntax-llm)
- The abstract concludes that relevant ICL demonstrations help a lot. The strongest LLMs come close to supervised systems, but only with large annotated retrieval pools and considerable compute — [arXiv abs 2603.16718](https://arxiv.org/abs/2603.16718)
- El-Kishky et al. (WANLP 2019), "Constrained Sequence-to-sequence Semitic Root Extraction for Enriching Word Embeddings". A character seq2seq model decodes the root under constraints that force output letters to come from the word. It beats rule-based and unsupervised extractors, and root-enriched embeddings improve analogy, similarity and language modeling. The exact numbers could not be extracted from the abstract — [ACL W19-4610](https://aclanthology.org/W19-4610/)
- QAC root-identification reference points:
  - Khaliq and Carroll (2013): 73.8%, against a 63.1% baseline — [review citing it](https://iqs.sbu.ac.ir/article_107215_37f1be7a4199df2ed4c04317ce8c817a.pdf)
  - Khaliq's thesis: about 93% on a version of QAC after enhancements — [Sussex SRO](https://sro.sussex.ac.uk/id/eprint/53865/)
  - A rule-based infix procedure on the Quran: 71.3% raised to 87.7% — [beei.org](https://www.beei.org/index.php/EEI/article/download/12127/4962)
- A char BiLSTM/LSTM "Char Stemmer" gets 93.88% stemming accuracy (stemming, not roots) on 260k Quranic plus classical words — [IQS article](https://iqs.sbu.ac.ir/article_107215_37f1be7a4199df2ed4c04317ce8c817a.pdf)
- A non-peer-reviewed 2025 course project reports 86.7% exact-match triliteral root accuracy (736/849) for a neural extractor. Treat it as weak evidence — [course blog](https://uazhlt-ms-program.github.io/ling-582-fall-2025-course-blog/mgatto/course-project)

### Inferences (proposed experiments)
- **E1. Cross-encoder reranker.** Replace the logistic regression with a CAMeLBERT-CA (or CAMeLBERT-MSA) cross-encoder. Its input is the sentence with the target word marked, plus a linearized AlKhalil candidate (root | pattern | POS | lemma). Train it with listwise softmax over each word's candidates on QAC. Pass the LR features as extra inputs so it cannot underperform the LR. Target: close part of the 95% to 98% gap. Metric: exact root accuracy on a held-out set of suras, split by sura to avoid verse leakage.
- **E2. Constrained-seq2seq fallback for the 2% of words with no correct AlKhalil candidate.** Train a small char transformer (El-Kishky style), restricted to letters of the word plus the weak-letter and hamza restorations (و ي ا ء). Use it only when the reranker's top candidate has low confidence, or as an extra candidate. This is the only way to break the 98% ceiling.
- **E3. LLM as a retrieval-ICL tie-breaker.** On the hardest about 5% (low reranker margin), prompt a frontier LLM with k=10 nearest QAC examples (chrF++ retrieval, as in Adel et al.) and ask it to choose among candidates, not to generate. The 2026 numbers suggest LLMs are weak at open generation but much better at constrained choice with retrieval. This is unverified for roots.
- QAC is Classical Arabic, so CAMeLBERT-CA should be preferred over MSA variants. Alrajhi et al. (Q4) found CAMeL-CA best on Arabic minimal pairs.

### Gaps
- No 2020-2026 paper was found that reports BERT-based root extraction accuracy on QAC specifically. The exact CAMeLBERT PATB all-tags numbers are in Table 5 of 2110.06852, but the PDF could not be text-extracted here (no PDF tools installed).
- El-Kishky et al.'s exact root accuracy and dataset were not retrievable from the abstract.
- No published lemma or root accuracy for LLMs on QAC was found.

## Q2. Unsupervised and self-training methods for learning root and pattern from raw (diacritized) text

### Takeaway
The unsupervised literature is mostly pre-2020. It reaches about 87-94% root accuracy, below the project's supervised 95%, so its value is as a training signal on unlabeled classical text, not as a replacement analyzer. The practical recipe is self-training or EM over a fixed candidate lattice, constrained by a lexicon: Qabas or CamelMorph lemma-root pairs, as distant supervision.

### Cited Findings
- Sakakini, Bhat and Viswanath (2017), "Fixing the Infix": an unsupervised, language-agnostic method for learning root-and-pattern rules. Native speakers judged all of the top-30 learned rules correct in Arabic, Hebrew and Amharic. Their unsupervised root extractor JZR "compares favorably" with the engineered ISRI extractor on a 1,200-word sample. The exact numbers were not extracted — [arXiv 1702.02211](https://arxiv.org/abs/1702.02211v2)
- Khaliq's unsupervised induction of Arabic non-concatenative morphology reports:
  - 87.2% final root extraction accuracy in one paper
  - over 94% root identification after refinement in another
  - about 86% on inflected words with triliteral roots in the thesis, and about 93% on a QAC version — [Sussex SRO thesis](https://sro.sussex.ac.uk/id/eprint/53865/); [RANLP R13-1045](https://preview.aclanthology.org/author-url/R13-1045.pdf)
- El-Kishky et al. show that root decompositions used as subword signals improve word embeddings and language modeling — [W19-4610](https://aclanthology.org/W19-4610/)
- Distant-supervision sources: Qabas lemmas carry root(s), POS, augmentation and transitivity, and link to 110 lexicons and 12 annotated corpora, including the Quran (see Q3) — [Qabas arXiv](https://arxiv.org/html/2406.06598v1)

### Inferences (proposed experiments)
- **E4. EM / self-training over AlKhalil lattices on unlabeled classical text** (for example, a diacritized hadith or tafsir corpus).
  - E-step: the current reranker gives a posterior over candidates.
  - M-step: retrain on high-confidence words (margin > τ) plus gold QAC.
  - Add a type-level prior p(root | lemma) and p(pattern | POS) that is shared across tokens. This "one root per lemma-type" constraint is the main source of signal.
  - Evaluate on held-out QAC suras. Expect gains on rare lemmas.
- **E5. Lexicon-constrained distant supervision.** For each word, intersect the AlKhalil candidates with Qabas and CamelMorph lemma→root entries. A unique survivor becomes a silver label. Measure silver-label precision against QAC gold first.
- **E6. Co-training the analyzer with the LM.** Train a small LM with an auxiliary root-prediction head (multi-task). Use LM perplexity improvement as a reward to pick among analyses when the reranker is uncertain, i.e. choose the root that minimizes LM loss on the word's context. This tests whether morphology helps the LM and whether the LM helps morphology.

### Gaps
- No 2020-2026 neural unsupervised Arabic root-pattern learner with QAC numbers was found.
- No machine-readable, openly licensed digitization of Lane's Lexicon, Lisan al-Arab or al-Mu'jam al-Waseet with root fields was verified in this search. Qabas says copyrighted source lexicon content is not redistributed, only lemma mappings.

## Q3. Lexical resources with roots and patterns, and their licenses

### Takeaway
The resources with the clearest licenses are CamelMorph MSA (code MIT, data CC BY 4.0) and Qabas (open-source, about 58K lemmas with roots; the exact license still needs checking). QAC is GPL with "research-only and citation" conditions in the FAQ. SAMA 3.1 is LDC-licensed and not redistributable. Qutrub is GPL.

### Cited Findings
- **Quranic Arabic Corpus (morphology v0.4, May 2011).** GNU GPL. The FAQ adds that it should be used purely for research, not commercially, and must be cited. These conditions are in tension with the GPL — [Wikipedia](https://en.wikipedia.org/wiki/Quranic_Arabic_Corpus); [QAC FAQ](https://Corpus.Quran.com/faq.jsp); [release notes](https://corpus.quran.com/releasenotes.jsp)
- **Qabas (SinaLab, Birzeit; LREC-COLING 2024).** 58,171 lemmas: about 45K nominal, about 12.8K verbal, 473 functional.
  - Each lemma has 8 features: POS (41 tags), gender, number, aspect, person, root(s), augmentation, transitivity.
  - It links to 110 lexicons (about 256K mappings) and 12 morphologically annotated corpora (about 2M tokens, including PATB, SALMA, Quran, Curras, Nabra).
  - No root or pattern counts are given, and there is no explicit wazn field.
  - License: "open-source" is stated, but no specific license is named in the paper. The paper/proceedings show CC BY-NC 4.0 in one repository and CC BY 4.0 on an aggregator, so this is unresolved. Check sina.birzeit.edu/qabas — [Qabas paper](https://arxiv.org/html/2406.06598v1); [ACL 2024.lrec-main.1170](https://aclanthology.org/2024.lrec-main.1170); [HBKU record](https://elmi.hbku.edu.qa/en/publications/qabas-an-open-source-arabic-lexicographic-database/)
- **CamelMorph MSA (LREC-COLING 2024).**
  - Over 100K lemmas, about 1.45B analyses, about 535M unique diacritizations. That is about an order of magnitude larger than SAMA, with about 36% lower OOV on a 10B-word corpus.
  - It models MSA features of Classical Arabic origin.
  - Integrates with CAMeL Tools — [ACL 2024.lrec-main.240](https://aclanthology.org/2024.lrec-main.240)
  - License: code MIT, data CC BY 4.0. The DB is `camel_morph_msa_v1.0.db`. EGY verb data comes from the SIGMORPHON 2022 release — [github.com/CAMeL-Lab/camel_morph](https://github.com/CAMeL-Lab/camel_morph)
- **SAMA 3.1 (LDC2010L01).** Based on BAMA 2.0. Under an LDC user license agreement; the 2010 announcement said members-only. The current catalog lists non-member terms, a conflict to confirm with LDC — [LDC catalog](https://catalog.ldc.upenn.edu/LDC2010L01); [license PDF](https://Catalog.ldc.upenn.edu/license/ldc-standard-arabic-morphological-analyzer-sama-version-3-dot-1-ldc2010l01.pdf); [2010 announcement](https://listserv.linguistlist.org/pipermail/arabic-l/2010-July/006029.html)
- **Arabic Ontology / lexicographic search engine (Birzeit, ontology.birzeit.edu).**
  - About 150 digitized multilingual lexicons. The Arabic Ontology is a WordNet-like resource mapped to Princeton WordNet and Wikidata.
  - Free access plus an API. License terms were not found in search results; there is a "License" page on the site — [Arabic Ontology arXiv 2205.09664](https://arxiv.org/pdf/2205.09664); [Birzeit announcement](https://www.birzeit.edu/en/node/33464); [Jarrar NLDB 2019 slides](https://www.jarrar.info/Talks/NLDB2019.pdf)
- **Qutrub (Taha Zerrouki).** Arabic verb conjugator. Takes a vocalized past verb plus the present-tense middle vowel and needs no database. GPL. `pip install libqutrub` (lib 1.2.4) — [github.com/linuxscout/qutrub](https://github.com/linuxscout/qutrub); [PyPI](https://pypi.org/project/libqutrub)
- **Related Zerrouki tools.** Arramooz contains Qutrub's verb list (`ar_verb_normalized.dict`, `triverbtable.py` of triliteral verbs), which serves as a root/verb inventory; check its own license. Qalsadi is a morphological analyzer and lemmatizer — [Arramooz](https://github.com/karimamer/arramooz); [Qalsadi](https://github.com/linuxscout/qalsadi)

### Inferences (proposed experiments)
- **E7. License-clean candidate expansion.** Add CamelMorph MSA analyses (CC BY 4.0) as a second candidate generator next to AlKhalil, union the candidates, and re-measure the oracle ceiling on QAC. It may move from 98% toward 99%+ for words where AlKhalil misses the root. Also log how often only one of the two systems has the gold root.
- **E8. Qutrub as a generator of synthetic training data.** Conjugate every triliteral and augmented-form verb in the Arramooz list across all persons, tenses and moods. This gives (surface → root, pattern/form) pairs for pretraining the E2 seq2seq extractor and for building minimal pairs (Q4). GPL affects distribution of code, not necessarily the generated data; check before release.
- For LM work, prefer CamelMorph MSA and Qabas as bundled assets. Keep QAC and SAMA-derived artefacts internal, research-only.

### Gaps
- The exact Qabas data license and the Arabic Ontology license text were not confirmed.
- The AlKhalil Morpho Sys 2 license was not checked in this search.
- No dedicated open wazn (pattern) inventory dataset or "Sarf dataset" with a verified license was found.
- Al-Mu'jam al-Waseet, Lisan al-Arab and Lane's Lexicon digitizations were not verified for license or format.

## Q4. Evaluation benchmarks: morphology, reinflection, minimal pairs, knowledge tests

### Takeaway
There are now usable Arabic-specific generation and minimal-pair evaluations:
- **YallaMorph** (EMNLP 2026): 600K+ items, built from CamelMorph. Even GPT-5.4 gets only 46-67% here, and Arabic open 7-70B models get under 37%.
- **Morphemes Without Borders** (LREC 2026): root-pattern generation and tokenizer alignment.
- **Alrajhi et al. 2022**: Arabic minimal pairs.
- **SIGMORPHON**: Arabic and Gulf Arabic reinflection data.
- **ArabicMMLU**: general knowledge, MSA, school exams.

No Classical-Arabic or sarf-specific LLM benchmark was found.

### Cited Findings
- **YallaMorph** (Reda, Khalifa, Marzouk, Habash; EMNLP 2026) — [arXiv 2609.10153](https://arxiv.org/html/2609.10153); data at [github.com/CAMeL-Lab/YallaMorph](https://github.com/CAMeL-Lab/YallaMorph); data license not stated on arXiv:
  - Task: generate forms from lemma plus features, including clitics and invalid configurations, in diacritized and undiacritized settings. Over 600K entries, built from CamelMorph MSA, with frequencies from BAREC-10M.
  - Any-match accuracy, 10-shot, diacritized / undiacritized: GPT-5.4 51.9 / 67.0, Gemini 3.1 Flash-Lite 49.7 / 60.7, Fanar-2-27B 21.5 / 36.5, Jais-2-70B 9.1 / 20.9, ALLaM-7B 4.7 / 10.7, Qwen2.5-7B 4.5 / 13.0.
  - Arabic specialization alone does not guarantee good morphological generation. Accuracy drops for rare and cliticized forms.
- **Morphemes Without Borders** (Alakeel, Qwaider, Aldarmaki, Alqahtani; LREC 2026). It measures tokenizer alignment with gold segmentation and tests 7 LLMs on productive root-pattern generation with a new test set. Finding: tokenizer morphological alignment is "not necessary nor sufficient" for morphological generation. GPT-4 scored second-highest despite high fertility and low alignment (reported by search summary) — [arXiv 2603.15773](https://arxiv.org/abs/2603.15773); [LREC 2026.lrec-1.923](https://aclanthology.org/2026.lrec-1.923/)
- **Alrajhi, Al-Khalifa, AlSalman (WANLP 2022).** Minimal pairs for 9 Arabic phenomena (verbal and nominal sentences, adjective modification, idafa, and others), run over 15 Arabic BERTs. CAMeL-CA had the highest overall accuracy — [ACL 2022.wanlp-1.17](https://aclanthology.org/2022.wanlp-1.17)
- **MultiBLiMP 1.0.** 101 languages, more than 125K minimal pairs, mainly subject-verb agreement in number, person and gender. Arabic inclusion was not confirmed in snippets — [arXiv 2504.02768](https://arxiv.org/html/2504.02768v1)
- **SIGMORPHON reinflection.**
  - 2016: Arabic included; the best system averaged 95.56% across all languages.
  - 2021: MSA, Egyptian and Gulf included.
  - 2023: Gulf Arabic (data from Obeid et al. 2020).
  - Per-language Arabic scores were not extracted — [SIGMORPHON 2016](https://aclanthology.org/W16-2002.pdf); [2023 overview](https://aclweb.org/anthology/2023.sigmorphon-1.13.pdf)
- **ArabicMMLU** (Findings ACL 2024). 40 tasks, 14,575 MSA multiple-choice questions from school exams. The best Arabic-centric model scored 62.3% at release — [arXiv 2402.12840](https://arxiv.org/pdf/2402.12840)
- **Morphology-aware tokenization evidence for LM design:**
  - Semitic Root Encoding (Hatch & Richardson, ArabicNLP 2025) encodes words as root + template-stem + BPE tokens. It gives +1.15 BLEU on average in NMT and produces fewer non-existent root-template combinations — [ACL 2025.arabicnlp-main.3](https://aclanthology.org/2025.arabicnlp-main.3/)
  - MorphBPE (2025, ACL Findings 2026) uses morpheme-boundary-respecting BPE merges and is used in Fanar — [arXiv 2502.00894](https://arxiv.org/html/2502.00894v1)

### Inferences (proposed experiments)
- **E9. Root-pattern minimal pairs for the LM.** Use the analyzer plus Qutrub/CamelMorph to generate pairs of a valid form versus the same root in a wrong or non-existent pattern, wrong agreement, or a nonce root in a real pattern. Score LM log-prob preference, BLiMP style. Compare a BPE LM against a root+pattern-tokenized LM (SRE-style) at equal parameters.
- **E10. Evaluate on YallaMorph.** It is open data from the CamelMorph lineage. Compare the small LM, with and without morphological auxiliary losses, against the published GPT-5.4 and Jais baselines. Even small gains are meaningful given that 7B Arabic models score 4-13%.
- **E11. Classical Arabic held-out eval.** Report root, lemma and POS accuracy on CAMeLTB's Classical genres (Quran, Odes, Hayy) in addition to QAC, to test generalization beyond Quranic text.

### Gaps
- No Classical-Arabic / nahw / sarf LLM knowledge benchmark was found in this search.
- The per-language SIGMORPHON Arabic accuracies were not extracted.
- The Morphemes Without Borders per-model numbers and test-set license were not retrievable (the HTML version returned 404).
- Whether MultiBLiMP includes Arabic was not confirmed.
