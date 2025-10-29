def compute_brier_score(forecast: float, outcome: int) -> float:
    """Compute the Brier score for a single probabilistic forecast.

    Args:
        forecast (float): The predicted probability of the event occurring (between 0 and 1).
        outcome (int): The actual outcome of the event (1 if occurred, 0 if not).

    Returns:
        float: The Brier score for the forecast.
    """
    return (forecast - outcome) ** 2


def compute_per_question_brier_scores(
    forecasts: dict[str, float], outcomes: dict[str, int]
) -> dict[str, float]:
    """Compute Brier scores for multiple questions.

    Args:
        forecasts (dict[str, float]): A dictionary mapping question IDs to predicted probabilities.
        outcomes (dict[str, int]): A dictionary mapping question IDs to actual outcomes.

    Returns:
        dict[str, float]: A dictionary mapping question IDs to their Brier scores.
    """
    brier_scores = {}
    for question_id, forecast in forecasts.items():
        outcome = outcomes.get(question_id)
        if outcome is not None:
            brier_scores[question_id] = compute_brier_score(forecast, outcome)
    return brier_scores


def compute_average_brier_score(
    forecasts: dict[str, float], outcomes: dict[str, int]
) -> float:
    """Compute the aggregate Brier score across multiple questions.

    Args:
        forecasts (dict[str, float]): A dictionary mapping question IDs to predicted probabilities.
        outcomes (dict[str, int]): A dictionary mapping question IDs to actual outcomes.

    Returns:
        float: The aggregate Brier score.
    """
    brier_scores = compute_per_question_brier_scores(forecasts, outcomes)
    if not brier_scores:
        return float("nan")
    return sum(brier_scores.values()) / len(brier_scores)
