from pathlib import Path
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split


def load_cbir_splits(
    repo_id: str = "Genius-Society/CBIR",
    local_dir: str = "data/cbir",
    test_size: float = 0.2,
    seed: int = 42,
):
    """
    Charge le dataset Genius-Society/CBIR (depuis Hugging Face ou un dossier local)
    et retourne un split stratifié (gallery, queries, label_names).
    """
    local_path = Path(local_dir)

    # 1. Essai depuis Hugging Face datasets
    try:
        from datasets import load_dataset

        ds = load_dataset(repo_id)
        if "train" in ds and len(ds) == 1:
            full_ds = ds["train"]
            labels = np.array(full_ds["label"])
            indices = np.arange(len(full_ds))

            gallery_idx, query_idx = train_test_split(
                indices,
                test_size=test_size,
                random_state=seed,
                stratify=labels,
            )
            gallery = full_ds.select(gallery_idx.tolist())
            queries = full_ds.select(query_idx.tolist())
        else:
            gallery = ds["train"]
            queries = ds["test"] if "test" in ds else ds["validation"]

        label_names = (
            gallery.features["label"].names
            if hasattr(gallery, "features") and "label" in gallery.features
            else sorted(list(set(gallery["label"])))
        )
        return gallery, queries, label_names

    except Exception as hf_err:
        # 2. Repli sur un dossier local si les fichiers ont été téléchargés manuellement
        if not local_path.exists():
            raise RuntimeError(
                f"Impossible de charger '{repo_id}' via datasets ({hf_err}) "
                f"et le dossier local '{local_path}' n'existe pas."
            ) from hf_err

        exts = (".png", ".jpg", ".jpeg", ".bmp", ".webp")
        class_dirs = sorted([d for d in local_path.iterdir() if d.is_dir()])

        if class_dirs:
            label_names = [d.name for d in class_dirs]
            samples = []
            for idx, cdir in enumerate(class_dirs):
                for p in sorted(cdir.rglob("*")):
                    if p.is_file() and p.suffix.lower() in exts:
                        samples.append({"path": str(p), "label": idx})
        else:
            files = sorted([p for p in local_path.rglob("*") if p.is_file() and p.suffix.lower() in exts])
            if not files:
                raise ValueError(f"Aucune image trouvée dans {local_path}")
            label_names = ["unknown"]
            samples = [{"path": str(p), "label": 0} for p in files]

        labels = np.array([s["label"] for s in samples])
        indices = np.arange(len(samples))
        stratify_arg = labels if len(np.unique(labels)) > 1 and np.min(np.bincount(labels)) >= 2 else None

        gallery_idx, query_idx = train_test_split(
            indices,
            test_size=test_size,
            random_state=seed,
            stratify=stratify_arg,
        )
        return (
            [samples[i] for i in gallery_idx],
            [samples[i] for i in query_idx],
            label_names,
        )


def prepare_rgb_image(image_or_path, size=(224, 224)):
    """
    Convertit une image (PIL ou chemin) en RGB et la redimensionne si demandé.
    """
    if isinstance(image_or_path, (str, Path)):
        with Image.open(image_or_path) as raw:
            img = raw.convert("RGB")
    else:
        img = image_or_path.convert("RGB")

    if size is not None:
        img = img.resize(size)
    return img

def extract_labels_and_images(gallery_ds, query_ds, size=(224, 224)):
    """
    Extrait les labels et les images RGB préparées pour la gallery et les queries.
    """
    gallery_labels = np.array(gallery_ds["label"])
    query_labels = np.array(query_ds["label"])

    gallery_images = [prepare_rgb_image(item["image"], size=size) for item in gallery_ds]
    query_images = [prepare_rgb_image(item["image"], size=size) for item in query_ds]

    return gallery_images, gallery_labels, query_images, query_labels

if __name__ == "__main__":
    gallery, queries, classes = load_cbir_splits()
    print(f"Gallery size : {len(gallery)}")
    print(f"Queries size : {len(queries)}")
    print(f"Classes ({len(classes)}) : {classes}")

