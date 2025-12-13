"""Task 4: evaluate clustering performance and labeling quality."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import silhouette_score


def main():
    assignments_path = Path("data/clusters/cluster_assignments.csv")
    embeddings_path = Path("data/clusters/embeddings.npy")
    if not assignments_path.exists() or not embeddings_path.exists():
        raise FileNotFoundError("Run clustering.py first to build cluster assignments and embeddings.")

    df = pd.read_csv(assignments_path)
    embeddings = np.load(embeddings_path)

    clustered_df = df[df["cluster"] != -1]
    noise_count = len(df) - len(clustered_df)

    # Silhouette score as a coarse semantic coherence check 
    if clustered_df["cluster"].nunique() > 1:
        sil_score = silhouette_score(
            embeddings[clustered_df.index],
            clustered_df["cluster"],
            metric="cosine",
        )
    else:
        sil_score = float("nan")

    summary_rows = []
    for cluster_id, group in clustered_df.groupby("cluster"):
        summary_rows.append(
            {
                "cluster": cluster_id,
                "size": len(group),
                "outlets": ",".join(sorted(group["outlet"].unique())),
                "entities": ",".join(sorted(group["entity"].unique())),
                "sample_phrases": " | ".join(group["phrase"].head(5)),
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    summary_dir = Path("data/clusters")
    summary_dir.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(summary_dir / "cluster_manual_review.csv", index=False)

    metrics = {
        "silhouette_score": sil_score,
        "num_clusters": clustered_df["cluster"].nunique(),
        "num_noise": noise_count,
    }
    pd.Series(metrics).to_csv(summary_dir / "cluster_metrics.csv")
    print(f"Saved cluster metrics and review tables under {summary_dir}")


if __name__ == "__main__":
    main()
