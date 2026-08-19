from scipy.stats import spearmanr


def calculate_spearman(
    model_scores,
    gold_scores
):
    rho, p = spearmanr(
        model_scores,
        gold_scores
    )

    return rho, p