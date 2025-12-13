"""Task 3: generate embeddings and clustering for descriptions and contexts."""

from collections import Counter
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.cluster import DBSCAN
from sklearn.feature_extraction.text import CountVectorizer


def load_embeddings_model(device: str = None) -> SentenceTransformer:
    model_name = "sentence-transformers/all-MiniLM-L6-v2"
    print(f"Loading embeddings model: {model_name}")
    return SentenceTransformer(model_name, device=device)


def embed_phrases(model: SentenceTransformer, phrases: List[str]) -> np.ndarray:
    return model.encode(
        phrases,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )


def cluster_embeddings(embeddings: np.ndarray, eps: float = 0.4, min_samples: int = 3) -> np.ndarray:
    print(f"Running DBSCAN with eps={eps}, min_samples={min_samples}")
    db = DBSCAN(eps=eps, min_samples=min_samples, metric="cosine")
    return db.fit_predict(embeddings)


def project_2d(embeddings: np.ndarray):
    try:
        import umap
    except ImportError:
        print("umap-learn not installed; skipping 2D projection")
        return None

    reducer = umap.UMAP(n_neighbors=10, min_dist=0.1, metric="cosine", random_state=42)
    return reducer.fit_transform(embeddings)


def top_terms_per_cluster(phrases: List[str], labels: np.ndarray, top_k: int = 5):
    df = pd.DataFrame({"phrase": phrases, "cluster": labels})
    summaries = []
    vectorizer = CountVectorizer(stop_words="english", ngram_range=(1, 2))
    for cluster_id, group in df[df["cluster"] != -1].groupby("cluster"):
        X = vectorizer.fit_transform(group["phrase"])
        freqs = np.asarray(X.sum(axis=0)).ravel()
        terms = vectorizer.get_feature_names_out()
        top_indices = freqs.argsort()[::-1][:top_k]
        top_terms = [terms[i] for i in top_indices]
        summaries.append({"cluster": cluster_id, "top_terms": top_terms, "size": len(group)})
    return summaries


def main(eps: float = 0.35, min_samples: int = 3, device: str = None):
    desc_path = Path("data/descriptions/descriptions.csv")
    if not desc_path.exists():
        raise FileNotFoundError("Run description_extraction.py first to build descriptions.csv")

    df = pd.read_csv(desc_path)
    phrases = df["phrase"].tolist()

    model = load_embeddings_model(device=device)
    embeddings = embed_phrases(model, phrases)
    labels = cluster_embeddings(embeddings, eps=eps, min_samples=min_samples)
    coords = project_2d(embeddings)

    out_dir = Path("data/clusters")
    out_dir.mkdir(parents=True, exist_ok=True)

    assignments = df.copy()
    assignments["cluster"] = labels
    if coords is not None:
        assignments["x"] = coords[:, 0]
        assignments["y"] = coords[:, 1]
    assignments_path = out_dir / "cluster_assignments.csv"
    assignments.to_csv(assignments_path, index=False)

    np.save(out_dir / "embeddings.npy", embeddings)

    summaries = top_terms_per_cluster(phrases, labels)
    summary_df = pd.DataFrame(summaries)
    summary_df.to_csv(out_dir / "cluster_summary.csv", index=False)

    # Optional visualization
    try:
        import matplotlib.pyplot as plt
        import seaborn as sns
    except ImportError:
        print("matplotlib/seaborn not installed; skipping cluster plot")
    else:
        if coords is not None:
            plt.figure(figsize=(8, 6))
            sns.scatterplot(
                data=assignments,
                x="x",
                y="y",
                hue="cluster",
                palette="tab20",
                s=30,
                alpha=0.8,
                legend=False,
            )
            plt.title("Description clusters (UMAP + DBSCAN)")
            plt.tight_layout()
            plot_path = out_dir / "cluster_scatter.png"
            plt.savefig(plot_path, dpi=200)
            plt.close()
            print(f"Saved cluster visualization to {plot_path}")

    print(f"Wrote cluster assignments to {assignments_path}")


if __name__ == "__main__":
    main()
