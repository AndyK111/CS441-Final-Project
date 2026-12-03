"""Summarize recorded trials from one frozen evaluation checkpoint."""

from statistics import mean


def summarize_checkpoint(rows: list[dict]) -> dict:
    """Calculate accuracy, silence, ties and group bias over one frozen evaluation block.

    @param rows: All balanced evaluation trials at one repetition count.
    @type rows: list[dict]
    @return: One CSV row containing integer counts and mean fractional error.
    @rtype: dict
    """
    scores = [row["observation"]["score"] for row in rows]
    first = rows[0]
    return dict(seed=first["seed"], neurons=first["neurons"], condition=first["condition"],
                repetition=first["repetition"], trials=len(rows), correct=sum(s["correct"] for s in scores),
                silent=sum(s["silent"] for s in scores), ties=sum(s["tied"] for s in scores),
                predicted_a=sum(s["prediction"] == "A" for s in scores),
                predicted_b=sum(s["prediction"] == "B" for s in scores),
                mean_error=round(mean(s["error"] for s in scores), 5))
