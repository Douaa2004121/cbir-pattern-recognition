import numpy as np


def precision_at_k(relevant_flags: np.ndarray, k: int) -> float:
    if k <= 0:
        return 0.0
    return float(np.mean(relevant_flags[:k]))


def recall_at_k(relevant_flags: np.ndarray, k: int, total_relevant: int) -> float:
    if total_relevant <= 0 or k <= 0:
        return 0.0
    return float(np.sum(relevant_flags[:k]) / total_relevant)


def average_precision(relevant_flags: np.ndarray) -> float:
    relevant_indices = np.where(relevant_flags == 1)[0]
    if len(relevant_indices) == 0:
        return 0.0

    precisions = [
        np.sum(relevant_flags[: idx + 1]) / (idx + 1)
        for idx in relevant_indices
    ]
    return float(np.mean(precisions))


def mean_average_precision(all_relevant_flags: list[np.ndarray]) -> float:
    if len(all_relevant_flags) == 0:
        return 0.0
    return float(np.mean([average_precision(flags) for flags in all_relevant_flags]))


def evaluate_retrieval(
    ranked_gallery_labels: np.ndarray,
    gallery_labels: np.ndarray,
    query_labels: np.ndarray,
    ks: tuple[int, ...] = (5, 10),
):
    results = {f"P@{k}": [] for k in ks}
    results.update({f"R@{k}": [] for k in ks})
    all_flags = []

    for i, q_label in enumerate(query_labels):
        retrieved_labels = ranked_gallery_labels[i]
        flags = (retrieved_labels == q_label).astype(int)
        total_rel = int(np.sum(gallery_labels == q_label))

        all_flags.append(flags)
        for k in ks:
            results[f"P@{k}"].append(precision_at_k(flags, k))
            results[f"R@{k}"].append(recall_at_k(flags, k, total_rel))

    summary = {metric: float(np.mean(vals)) for metric, vals in results.items()}
    summary["mAP"] = mean_average_precision(all_flags)
    return summary