import numpy as np

from sklearn.metrics.pairwise import cosine_similarity

from .embeddings import (
    get_word_sentences,
    sample_contexts,
    extract_embeddings
)

from .clustering import (
    cluster_and_evaluate,
    get_cluster_distribution
)


def calculate_displacement(X1, X2):
    centroid_1 = X1.mean(axis=0)
    centroid_2 = X2.mean(axis=0)

    similarity = cosine_similarity(
        centroid_1.reshape(1, -1),
        centroid_2.reshape(1, -1)
    )[0][0]

    displacement = 1 - similarity

    return similarity, displacement


def analyze_word(
    word,
    corpus1,
    corpus2,
    tokenizer,
    model,
    n=100,
    seed=42
):

    # 1. Get contexts
    sentences_1 = get_word_sentences(
        corpus1,
        word
    )

    sentences_2 = get_word_sentences(
        corpus2,
        word
    )

    # 2. Sample contexts
    sample_1 = sample_contexts(
        sentences_1,
        n=n,
        seed=seed
    )

    sample_2 = sample_contexts(
        sentences_2,
        n=n,
        seed=seed
    )

    # 3. Get BERT embeddings

    embeddings_1, valid_1 = extract_embeddings(
    sample_1,
    word,
    tokenizer,
    model
)

    embeddings_2, valid_2 = extract_embeddings(
    sample_2,
    word,
    tokenizer,
    model
)


    

    # 4. Convert to NumPy
    X1 = embeddings_1.numpy()
    X2 = embeddings_2.numpy()

    X = np.vstack([
        X1,
        X2
    ])

    # 5. Period labels
    period_labels = np.array(
        ["1810-1860"] * len(X1)
        +
        ["1960-2010"] * len(X2)
    )

    # 6. K-means + ARI
    clusters, ari = cluster_and_evaluate(
        X,
        period_labels
    )

    # 7. Cluster distribution
    distribution = get_cluster_distribution(
        period_labels,
        clusters
    )

    # 8. Semantic displacement
    similarity, displacement = calculate_displacement(
        X1,
        X2
    )

    return {
        "word": word,
        "n_1": len(X1),
        "n_2": len(X2),
        "ARI": ari,
        "distribution": distribution,
        "cosine_similarity": similarity,
        "displacement": displacement,
        "clusters": clusters,
        "period_labels": period_labels,
        "X": X,
        "sentences": sample_1 + sample_2
    }