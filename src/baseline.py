import numpy as np
from PIL import Image

from src.dataset import extract_labels_and_images, load_cbir_splits
from src.metrics import evaluate_retrieval


def extract_color_histogram(image: Image.Image, bins_per_channel: int = 16, eps: float = 1e-8) -> np.ndarray:
    """
    Extrait un histogramme RGB normalisé en L1 pour une image PIL RGB.
    Retourne un vecteur 1D de taille (3 * bins_per_channel,).
    """
    arr = np.asarray(image, dtype=np.float32)  # Forme (H, W, 3), valeurs dans [0, 255]
    channel_hists = []

    for c in range(3):
        # Compte les pixels dans `bins_per_channel` intervalles sur [0, 256)
        hist, _ = np.histogram(arr[:, :, c], bins=bins_per_channel, range=(0.0, 256.0))
        hist = hist.astype(np.float32)
        # Normalisation L1 : chaque bin devient une proportion
        hist = hist / (np.sum(hist) + eps)
        channel_hists.append(hist)

    return np.concatenate(channel_hists, axis=0)


def compute_features(images, bins_per_channel: int = 16) -> np.ndarray:
    """
    Calcule la matrice des descripteurs pour une liste d'images.
    Retourne un tableau de forme (N, 3 * bins_per_channel).
    """
    feats = [extract_color_histogram(img, bins_per_channel=bins_per_channel) for img in images]
    return np.stack(feats, axis=0)


def compute_cosine_similarity_matrix(
    query_features: np.ndarray,
    gallery_features: np.ndarray,
    eps: float = 1e-8,
) -> np.ndarray:
    """
    Calcule la similarité cosinus entre chaque query (Q, D) et chaque image gallery (G, D).
    Retourne une matrice de forme (Q, G).
    """
    q_norm = np.linalg.norm(query_features, axis=1, keepdims=True) + eps
    g_norm = np.linalg.norm(gallery_features, axis=1, keepdims=True) + eps

    q_unit = query_features / q_norm
    g_unit = gallery_features / g_norm

    return q_unit @ g_unit.T


def rank_gallery_by_similarity(similarity_matrix: np.ndarray, gallery_labels: np.ndarray) -> np.ndarray:
    """
    Trie les labels de la gallery par similarité décroissante pour chaque query.
    Retourne une matrice de forme (num_queries, num_gallery).
    """
    # argsort sur -similarity_matrix place les plus grandes similarités en premier
    sorted_indices = np.argsort(-similarity_matrix, axis=1)
    return gallery_labels[sorted_indices]


def run_baseline(bins_per_channel: int = 16, image_size=(224, 224), ks=(5, 10)):
    """
    Exécute le pipeline complet de baseline et affiche les métriques.
    """
    gallery_ds, query_ds, _ = load_cbir_splits()
    gallery_imgs, gallery_labels, query_imgs, query_labels = extract_labels_and_images(
        gallery_ds, query_ds, size=image_size
    )

    gallery_feats = compute_features(gallery_imgs, bins_per_channel=bins_per_channel)
    query_feats = compute_features(query_imgs, bins_per_channel=bins_per_channel)

    sim_matrix = compute_cosine_similarity_matrix(query_feats, gallery_feats)
    ranked_labels = rank_gallery_by_similarity(sim_matrix, gallery_labels)

    results = evaluate_retrieval(ranked_labels, gallery_labels, query_labels, ks=ks)
    return results, sim_matrix, ranked_labels, gallery_imgs, query_imgs, gallery_labels, query_labels


if __name__ == "__main__":
    metrics, _, _, _, _, _, _ = run_baseline(bins_per_channel=16, image_size=(224, 224), ks=(5, 10))
    print("Baseline RGB Histogram + Cosine Similarity:")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")