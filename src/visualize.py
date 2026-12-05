from pathlib import Path
from typing import Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patches

from src.baseline import run_baseline


def plot_retrieval_for_query(
    query_idx: int,
    query_imgs: Sequence,
    query_labels: np.ndarray,
    gallery_imgs: Sequence,
    gallery_labels: np.ndarray,
    similarity_matrix: np.ndarray,
    class_names: Optional[Sequence[str]] = None,
    top_k: int = 5,
    save_path: Optional[str] = None,
    show: bool = True,
) -> None:
    """
    Affiche la requête et ses Top-K images retrouvées (cadre vert = bonne classe, rouge = erreur).
    """
    q_img = query_imgs[query_idx]
    q_label = int(query_labels[query_idx])
    q_class_name = class_names[q_label] if class_names is not None else f"Class {q_label}"

    scores = similarity_matrix[query_idx]
    sorted_indices = np.argsort(-scores)
    top_indices = sorted_indices[:top_k]

    fig, axes = plt.subplots(1, top_k + 1, figsize=(3.0 * (top_k + 1), 3.6))
    if top_k + 1 == 1:
        axes = [axes]

    # --- Colonne 0 : Image Requête ---
    ax_q = axes[0]
    ax_q.imshow(q_img)
    ax_q.set_title(f"QUERY #{query_idx}\n{q_class_name}", fontsize=9, fontweight="bold", color="#1f618d")
    ax_q.set_xticks([])
    ax_q.set_yticks([])
    for spine in ax_q.spines.values():
        spine.set_edgecolor("#3498db")
        spine.set_linewidth(3.0)

    # --- Colonnes 1..K : Résultats Top-K ---
    for rank, g_idx in enumerate(top_indices, start=1):
        ax = axes[rank]
        g_img = gallery_imgs[g_idx]
        g_label = int(gallery_labels[g_idx])
        g_class_name = class_names[g_label] if class_names is not None else f"Class {g_label}"
        sim_val = float(scores[g_idx])

        is_correct = g_label == q_label
        border_color = "#2ecc71" if is_correct else "#e74c3c"
        status_text = "OK" if is_correct else "ERR"

        ax.imshow(g_img)
        ax.set_title(
            f"#{rank} [{status_text}] {g_class_name}\nsim={sim_val:.3f}",
            fontsize=8.5,
            color="#1e8449" if is_correct else "#922b21",
        )
        ax.set_xticks([])
        ax.set_yticks([])

        # Cadre coloré autour de l'image
        rect = patches.Rectangle(
            (0, 0),
            1,
            1,
            transform=ax.transAxes,
            fill=False,
            edgecolor=border_color,
            linewidth=4.0,
        )
        ax.add_patch(rect)
        for spine in ax.spines.values():
            spine.set_visible(False)

    plt.tight_layout()

    if save_path is not None:
        out_file = Path(save_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(out_file, dpi=150, bbox_inches="tight")

    if show:
        plt.show()
    else:
        plt.close(fig)


def save_sample_visualizations(
    query_indices: Sequence[int],
    query_imgs: Sequence,
    query_labels: np.ndarray,
    gallery_imgs: Sequence,
    gallery_labels: np.ndarray,
    similarity_matrix: np.ndarray,
    class_names: Optional[Sequence[str]] = None,
    top_k: int = 5,
    output_dir: str = "outputs/visualizations",
) -> None:
    """
    Sauvegarde plusieurs figures de résultats pour les inclure facilement dans un rapport.
    """
    for q_idx in query_indices:
        out_path = Path(output_dir) / f"query_{q_idx:03d}_top{top_k}.png"
        plot_retrieval_for_query(
            query_idx=q_idx,
            query_imgs=query_imgs,
            query_labels=query_labels,
            gallery_imgs=gallery_imgs,
            gallery_labels=gallery_labels,
            similarity_matrix=similarity_matrix,
            class_names=class_names,
            top_k=top_k,
            save_path=str(out_path),
            show=False,
        )


if __name__ == "__main__":
    from src.dataset import extract_labels_and_images, load_cbir_splits
    from src.baseline import compute_cosine_similarity_matrix, compute_features

    gallery_ds, query_ds, class_names = load_cbir_splits()
    gallery_imgs, gallery_labels, query_imgs, query_labels = extract_labels_and_images(
        gallery_ds, query_ds, size=(224, 224)
    )

    gallery_feats = compute_features(gallery_imgs, bins_per_channel=16)
    query_feats = compute_features(query_imgs, bins_per_channel=16)
    sim_matrix = compute_cosine_similarity_matrix(query_feats, gallery_feats)

    # Exemple : sauvegarder les 5 premières requêtes dans outputs/visualizations/
    sample_queries = [0, 1, 2, 3, 4]
    save_sample_visualizations(
        query_indices=sample_queries,
        query_imgs=query_imgs,
        query_labels=query_labels,
        gallery_imgs=gallery_imgs,
        gallery_labels=gallery_labels,
        similarity_matrix=sim_matrix,
        class_names=class_names,
        top_k=5,
        output_dir="outputs/visualizations",
    )
    print("Visualisations enregistrées dans outputs/visualizations/")