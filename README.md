# Detecting Diachronic Semantic Change with Contextual Embeddings

Can contextualised BERT embeddings detect how word meanings shift over time — and does the best method for doing so hold across languages?

This project implements an unsupervised pipeline for **lexical semantic change detection**, evaluated on [**SemEval-2020 Task 1, Subtask 2**](https://competitions.codalab.org/competitions/20948) (graded change detection) for **English** and **German**.

**Main finding:** the comparison strategy that works best for English is the *opposite* of the one that works best for German.

---

## Background

SemEval-2020 Task 1 provides diachronic corpora and human-annotated graded semantic-change scores for a set of target words. Subtask 2 evaluates systems by **Spearman rank correlation** between predicted change scores and those human judgements.

| Language | Corpora | Periods |
|---|---|---|
| English | CCOHA (Clean Corpus of Historical American English) — `ccoha1`, `ccoha2` | 1810–1860 vs 1960–2010 |
| German | DTA (Deutsches Textarchiv), BZ (Berliner Zeitung), ND (Neues Deutschland) | 1800–1899 vs 1946–1990 |

A relevant asymmetry: the English corpora are spelling-normalised throughout, while the German modern-period subcorpora (BZ, ND) are OCR-derived newspaper text and carry recognition noise. This matters for the results below.

---

## Method

For each target word:

1. Extract all sentences containing the target from both time periods.
2. Sample up to 100 contexts per period.
3. Extract contextualised token representations with BERT (`bert-base-uncased` for English and `bert-base-german-cased` for German).
4. Quantify semantic change between periods using two strategies:
   - **Centroid displacement** — cosine distance between the mean embedding of each period.
   - **Pairwise displacement** — mean cosine distance across all cross-period pairs of individual usages.
5. Apply **K-means and hierarchical clustering** to the pooled embeddings and measure temporal sense separation with **Adjusted Rand Index (ARI)**.
6. Evaluate predictions against the graded gold scores using **Spearman rank correlation**.
7. Inspect representative contexts qualitatively for successful and failed cases.

Because step 2 samples randomly, all English results are reported over **10 random seeds**.

### BERT Models

- English: `bert-base-uncased`
- German: `bert-base-german-cased`

---

## Results

### English

The English experiment was evaluated across **10 random seeds**.

| Method | Mean Spearman ρ | SD | Min | Max |
|---|---:|---:|---:|---:|
| SemEval count baseline | 0.022 | — | — | — |
| Centroid displacement | 0.379 | 0.033 | 0.331 | 0.441 |
| **Pairwise displacement** | **0.543** | **0.016** | 0.509 | 0.562 |

Pairwise displacement outperformed centroid displacement on **10 of 10 seeds** and showed lower variation across seeds.

### German

| Method | Spearman ρ |
|---|---:|
| **Centroid displacement** | **0.492** |
| Pairwise displacement | 0.348 |

*German figures are from single runs; the 10-seed protocol used for English has not yet been applied.*

Interestingly, German showed the opposite ordering from English: centroid displacement performed better than pairwise displacement.

---

## Why pairwise helps in English

Centroid displacement averages every historical usage into one vector and every modern usage into another. For a word that **retains several senses in both periods**, the sense-specific differences can partly cancel out during averaging, making the word appear less changed.

**`tip`** is the clearest case: annotators rated it highly changed, while centroid displacement ranked it near the bottom of the target list. Comparing individual usages pairwise, rather than their averages, recovers it.

**`plane`** is the complementary success case, and both methods find it — historical contexts are dominated by geometric uses (*inclined plane*, *horizontal plane*), while modern contexts are dominated by aircraft-related uses. Its human change score is approximately **0.882**.

---

## Why the German result may reverse

A working hypothesis, **not yet tested**: the difference is driven by corpus quality rather than by anything linguistic.

Pairwise comparison evaluates every cross-period pair of usages, so an OCR-corrupted sentence contributes noise to many comparisons. Centroid averaging suppresses some of that noise before comparison.

If so, the two methods trade off along different axes:

- **Centroid:** more robust to noisy text, but can hide mixed-sense structure.
- **Pairwise:** preserves contextual variation, but may be more sensitive to noisy individual contexts.

This would predict that the pairwise advantage returns on the clean DTA subcorpus alone and degrades on BZ/ND. Testing that split is the obvious next step.

Alternative explanations not yet ruled out include the differing number of target words (37 English vs 48 German), differences in the gold-score distributions, and morphological richness affecting subword tokenisation in German.

---

## Limitations

- German results are single-run; seed variance is unmeasured.
- With 37 English target words, Spearman estimates carry wide confidence intervals — differences of this size should be interpreted with that in mind.
- BERT is pretrained primarily on contemporary text and is applied here to historical material without temporal adaptation.
- The corpus-noise hypothesis above is untested.
- Contexts are capped at 100 per word per period; a higher cap may change the estimates.

---

## Repository structure

```text
src        # pipeline modules
notebooks    # exploratory analysis and result generation
requirements.txt
README.md
LICENSE
```

## Reproducing the results

Install the dependencies:

```bash
git clone https://github.com/kamalasrivalli/diachronic_semantic_change.git
cd diachronic_semantic_change
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Download the SemEval-2020 Task 1 data from the [task organisers at the University of Stuttgart](https://www.ims.uni-stuttgart.de/data/sem-eval-ulscd) and place the corpora in the expected data directory.

The experimental workflow is currently implemented in the Jupyter notebooks under:

```text
notebooks
```

The source modules used by the notebooks are located under:

```text
src
```

The notebooks contain the steps used to generate the reported results, including the 10-seed English evaluation.

---

## References

- Schlechtweg, D., McGillivray, B., Hengchen, S., Dubossarsky, H., & Tahmasebi, N. (2020). *SemEval-2020 Task 1: Unsupervised Lexical Semantic Change Detection.* Proceedings of the 14th Workshop on Semantic Evaluation.
- Alatrash, R., Schlechtweg, D., Kuhn, J., & Schulte im Walde, S. (2020). *CCOAHA: Cleaned Corpus of Historical American English.* LREC 2020.

## Licence

This project is licensed under the **MIT License**. See [LICENSE](LICENSE) for details.
