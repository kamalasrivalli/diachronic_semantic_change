Project: Detecting Semantic Change with Contextual Embeddings
Overview

This project investigates whether contextualized BERT embeddings can detect diachronic semantic change by comparing word usage across two historical periods.

The analysis uses the COHA (Corpus of Historical American English) dataset, specifically the ccoha1.txt.gz and ccoha2.txt.gz corpus files representing the periods 1810–1860 and 1960–2010. The dataset also provides human-annotated graded semantic-change scores used as the gold standard.

Method

For each target word:

1. Extract sentences containing the target word from both time periods.
2. Sample up to 100 contexts from each period.
3. Extract contextualized word representations using BERT (bert-base-uncased).
4. Compare the semantic representations between the two periods using:
5. Centroid-based semantic displacement
6. K-means clustering
7. Hierarchical clustering
8. Evaluate the detected changes against the human-annotated gold scores using    Spearman rank correlation.
9. Inspect representative contexts qualitatively to understand successful and unsuccessful cases.

Results

The centroid-based displacement showed a positive correlation with the human annotations:

Spearman ρ = 0.367
p = 0.025

Hierarchical clustering also showed a positive correlation:

Spearman ρ = 0.301
p = 0.071

A strong qualitative example was plane. Historical contexts primarily contained geometric uses such as inclined plane and horizontal plane, while modern contexts frequently referred to aircraft. This corresponds to its high human semantic-change score of approximately 0.882.

Limitations

The results show that contextual embeddings can capture some patterns of semantic change, but the correlations are moderate. Words with multiple senses occurring in both periods can be difficult to distinguish using aggregate representations. For example, tip received a relatively high human-change score while showing comparatively low centroid displacement.