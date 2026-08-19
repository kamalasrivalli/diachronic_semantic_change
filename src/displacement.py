from sklearn.metrics.pairwise import cosine_distances
import numpy as np


def calculate_pairwise_displacement(X1, X2):
    distances = cosine_distances(X1, X2)

    displacement = distances.mean()

    return displacement