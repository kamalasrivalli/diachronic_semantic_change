import numpy as np
import pandas as pd

from sklearn.cluster import KMeans
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score


def cluster_and_evaluate(X, period_labels):
    kmeans = KMeans(
        n_clusters=2,
        random_state=42,
        n_init=10
    )

    clusters = kmeans.fit_predict(X)

    true_labels = np.array([
        0 if period == "1810-1860" else 1
        for period in period_labels
    ])

    ari = adjusted_rand_score(
        true_labels,
        clusters
    )

    return clusters, ari


def get_cluster_distribution(period_labels, clusters):
    results = pd.DataFrame({
        "period": period_labels,
        "cluster": clusters
    })

    return pd.crosstab(
        results["period"],
        results["cluster"],
        normalize="index"
    )


def hierarchical_cluster(X, n_clusters=2):
    model = AgglomerativeClustering(
        n_clusters=n_clusters,
        linkage="ward"
    )

    labels = model.fit_predict(X)

    return labels


def distribution_distance(distribution):
    old = distribution.loc["1810-1860"].values
    new = distribution.loc["1960-2010"].values

    distance = 0.5 * np.sum(
        np.abs(old - new)
    )

    return distance