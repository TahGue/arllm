# Tashkeela model check: root accuracy (tashkeela_roots_300_claude.csv)

Checked 300 words, skipped 0, not done 0. Predictions were shown to the annotator, so errors may be under-counted.

**This is not the human hand check.** The verdicts were given by Claude (an AI model) on 2026-12-02, reading each word in its context. The human sheet `tashkeela_roots_300.csv` is still empty; this file does not close the ADR-001 caveat.

Conventions used: QAC roots (ابن is بني, صلّى is صلو, اسم is سمو, مكان is كون); بنو was also accepted for ابنة. A proper name counts as right if the analyzer gave either no root or the root the name derives from, and wrong only if it gave another root. Particles, pronouns, letter names and foreign words have no root. 20 words were judged wrong: 9 where a first letter that belongs to the root was taken as a prefix or a weak radical was guessed wrong (فسّر, نقل, فرد, وقّاص, صاروا, الناسي, صلّى, الرياء, لديك), 4 cases of بن read as بين, 5 words given no root that have one (نحو, أبواي, مائة, لنبؤات, ما يؤكد written as one token), 1 single letter read as a verb, and 1 Persian page-header word.

| Group | Words | Chooser (accepted analyzer) | CAMeL, `#` resolved | Right root among AlKhalil candidates |
|---|---|---|---|---|
| all | 300 | 93.3% | 88.3% | 97.7% |
| classical | 200 | 94.5% | 89.0% | 99.5% |
| msa | 100 | 91.0% | 87.0% | 94.0% |
| has root | 187 | 90.4% | 84.0% | 96.8% |
| function word | 113 | 98.2% | 95.6% | 99.1% |
| classical / has root | 121 | 91.7% | 84.3% | 100.0% |
| msa / has root | 66 | 87.9% | 83.3% | 90.9% |

## After the بن fix

The table above scores the analyzer as it was when the sheet was made. Bare بن, وبن, بنت and
وبنت now get the fixed root بني (`FIXED_ROOTS` in `src/arllm/morph/chooser.py`), which makes
rows 7, 10, 59 and 112 right. Counted by hand from the table, not by re-running the sheet:
284 of 300 = 94.7% for all words, 193 of 200 = 96.5% for classical, 173 of 187 = 92.5% for
words that have a root. Modern text is unchanged at 91.0%.

Cause: QAC writes ابن with its alif, so the chooser never saw bare بن. CAMeL gives it no
root, the chooser falls back on how often each root occurs in QAC, and بين (523 words) beat
AlKhalil's ابن analysis.

The slot data in `data/interim/slots` was built before the fix and still has it: about
193,000 of the 20.1M training words (1.0%) are بن with root بين (patterns `1ْ3` and `13`).
The M1 runs up to E37 were trained on that data; it changes only when the slots are rebuilt.

## After the diacritics filter

The analyzer used to choose a root from the undiacritized word alone. It now drops the
AlKhalil analyses that the word's own diacritics contradict before the chooser scores them
(`filter_by_diacritics` in `src/arllm/morph/alkhalil.py`): a letter the word leaves bare
allows anything, a marked letter must carry the same marks in the analysis, sukun counts as
"no vowel", and on the last letter only shadda is compared. If nothing survives, all
analyses are kept.

The same 300 words, re-analyzed with both fixes and scored against the verdicts above:

| Group | Words | Before | With the بن fix | With both fixes |
|---|---|---|---|---|
| all | 300 | 93.3% | 94.7% | 95.7% |
| classical | 200 | 94.5% | 96.5% | 97.5% |
| msa | 100 | 91.0% | 91.0% | 92.0% |
| has root | 187 | 90.4% | 92.5% | 94.1% |
| function word | 113 | 98.2% | 98.2% | 98.2% |

The filter makes فَسَّرَهُ (فسر, was سرر), نَقْلِهِ (نقل, was قول) and فَرْدٌ (فرد, was ردد) right
and no word that was right wrong. وَقَّاصٍ changes from قصص to no root, which the name
convention above would accept; it is counted wrong here because the verdict sheet names وقص.
Of the 4,572 analyses AlKhalil lists for these words, the diacritics rule out 2,595.

Limits of this number: the rule that sukun counts as evidence was added after seeing فَرْدٌ
in this same sample, so the sample is not independent of the fix; the verdicts are a
model's, not a hand check; and 300 words give about ±2.5 points. The 13 remaining errors
are out of the filter's reach: 4 words are written without diacritics (صاروا, صلى, لديك,
اصلي), 4 have no AlKhalil analysis or none with the right root (ما يؤكد, أبواي, لنبؤات,
مائة), and the rest are weak-radical or convention choices.

## After the rules around the chooser

Eight of the 13 remaining errors are addressed by rules in `Chooser.choose_root`
(`src/arllm/morph/chooser.py`) and one root alias in `alkhalil.root_of`:

| Rule | Words in the sample it fixes |
|---|---|
| A one-letter word has no root | ر (row 56) |
| No AlKhalil analysis: take CAMeL's root if it names every radical | أَبَوَايَ |
| Fixed words: لدى with a pronoun has no root; مائة is مءي | لديك, مِائَةً |
| The chosen lemma decides the root: صَارَ is صير, صَلَّى is صلو, نَحْوَ is نحو | صاروا, نَحْوَها |
| Pick is صلي but صَلَّى is among the candidates: صلو | صلى |
| AlKhalil's root ريء is written رءي | الرِّيَاءِ |

On this sample that is 295 of 300 (98.3%). **This is not an accuracy estimate.** The rules
were written from these very errors, so the sample now only shows that they do what they
were written to do. A fresh sample is needed to measure the analyzer again.

The independent check is QAC, which played no part in writing the rules. With the same
fitted chooser, on all 77,429 QAC words (undiacritized input, so the diacritics filter is
not involved), the rules change 237 words: 159 become right, 20 become wrong, 58 stay
wrong. Root accuracy goes from 95.12% to 95.30% (both in-sample for the chooser; only the
difference means something). Most of the gain is the CAMeL fallback (آباؤنا, خلائف,
شركائكم) and لدى. Of the 20 that become wrong, 9 are the Quran's صلي "burn" verbs
(نصليه, سيصلى) read as صلو, 1 is يصوركم read as صير, and 10 are words with no gold root
where CAMeL names one (سبإ, الائي). The صلي and يصوركم cases arise only without
diacritics: on a diacritized word the filter removes the صَلَّى or صَارَ analysis first.

Not fixed, and why: النَّاسِي (AlKhalil lists the same lemma under نسو and نسي and nothing
in the word tells them apart), مَايُؤكِدُ (two words run together in the source), اصلي (a
Persian page header), لنبؤات (no analysis from AlKhalil and no root from CAMeL), and
وَقَّاصٍ (a name now given no root, which the name convention accepts).
