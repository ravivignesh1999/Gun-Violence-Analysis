"""Task 6: statistical testing and comparisons across outlets and clusters."""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency


def chi_square_for_cluster(assignments: pd.DataFrame, entity: str, cluster_id: int):
    entity_df = assignments[assignments["entity"] == entity]
    outlets = sorted(entity_df["outlet"].unique())
    cluster_counts = entity_df.groupby("outlet").apply(lambda g: (g["cluster"] == cluster_id).sum())
    other_counts = entity_df.groupby("outlet").apply(lambda g: (g["cluster"] != cluster_id).sum())
    contingency = np.vstack([cluster_counts.values, other_counts.values]).T  

    # guard against rows with all zeros 
    mask = contingency.sum(axis=1) > 0
    contingency = contingency[mask]
    if contingency.shape[0] == 0:
        return {"entity": entity, "cluster": cluster_id, "chi2": np.nan, "p_value": np.nan, "dof": 0}

    # add small constant if needed to avoid zeros in expected
    if (contingency == 0).any():
        contingency = contingency + 1e-6

    chi2, p, dof, expected = chi2_contingency(contingency)
    return {
        "entity": entity,
        "cluster": cluster_id,
        "chi2": chi2,
        "p_value": p,
        "dof": dof,
    }


def main(top_n: int = 3):
    assignments_path = Path("data/clusters/cluster_assignments.csv")
    if not assignments_path.exists():
        raise FileNotFoundError("Run clustering.py first to build cluster assignments.")

    assignments = pd.read_csv(assignments_path)
    results = []

    for entity in assignments["entity"].unique():
        top_clusters = (
            assignments[assignments["entity"] == entity]["cluster"]
            .value_counts()
            .head(top_n)
            .index.tolist()
        )
        for cluster_id in top_clusters:
            if cluster_id == -1:
                continue  # skip noise
            results.append(chi_square_for_cluster(assignments, entity, cluster_id))

    out_dir = Path("data/analysis")
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(out_dir / "chi_squared_results.csv", index=False)
    print(f"Wrote chi-squared results to {out_dir}")


if __name__ == "__main__":
    main()
