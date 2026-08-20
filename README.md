Project: Detecting Semantic Change with Contextual Embeddings
Overview

This project investigates whether contextualized BERT embeddings can detect diachronic semantic change by comparing word usage across two historical periods.

The analysis uses the COHA (Corpus of Historical American English) dataset, specifically the ccoha1.txt.gz and ccoha2.txt.gz corpus files representing the periods 1810–1860 and 1960–2010. The dataset also provides human-annotated graded semantic-change scores used as the gold standard.

Method

For each target word:

## Method

- Centroid-based semantic displacement
- Pairwise contextual displacement
- K-means and hierarchical clustering
- Cluster distribution analysis
- Evaluation against human semantic-change scores using Spearman correlation

## Results

For English, pairwise contextual displacement consistently outperformed centroid displacement across 10 random seeds.

| Method | Mean Spearman ρ | SD |
|---|---:|---:|
| Centroid displacement | 0.379 | 0.033 |
| Pairwise displacement | **0.543** | 0.016 |

Pairwise displacement outperformed centroid displacement on **10/10 seeds**.

For German, the same methodology produced the opposite ordering:

| Method | Spearman ρ |
|---|---:|
| Centroid displacement | **0.492** |
| Pairwise displacement | 0.348 |

This cross-lingual contrast suggests that the effectiveness of contextual representation methods may depend on properties of the language, corpus, and distribution of contextual usages.
