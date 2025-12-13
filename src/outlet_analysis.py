"""Task 5: analyze reporting by news outlet on victims and shooters."""

from pathlib import Path
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt


def compute_tables(assignments: pd.DataFrame):
    freq = (
        assignments.groupby(["entity", "outlet", "cluster"])
        .size()
        .reset_index(name="count")
    )
    total = freq.groupby(["entity", "outlet"])["count"].transform("sum")
    freq["proportion"] = freq["count"] / total
    return freq


def plot_heatmap(freq: pd.DataFrame, entity: str, out_dir: Path):
    entity_df = freq[freq["entity"] == entity]
    viz_df = entity_df[entity_df["cluster"] >= 0]
    if viz_df.empty:
        viz_df = entity_df

    pivot = viz_df.pivot_table(
        index="outlet", columns="cluster", values="proportion", fill_value=0
    )
    plt.figure(figsize=(10, 5))
    vmin = 0
    vmax = max(1e-6, pivot.values.max())
    sns.heatmap(pivot, annot=True, fmt=".2f", cmap="viridis", vmin=vmin, vmax=vmax, cbar=True)
    plt.title(f"Proportion of clusters per outlet ({entity})")
    plt.tight_layout()
    out_path = out_dir / f"heatmap_{entity}.png"
    plt.savefig(out_path, dpi=200)
    plt.close()
    print(f"Saved heatmap to {out_path}")


def main():
    assignments_path = Path("data/clusters/cluster_assignments.csv")
    if not assignments_path.exists():
        raise FileNotFoundError("Run clustering.py first to build cluster assignments.")

    assignments = pd.read_csv(assignments_path)
    freq = compute_tables(assignments)

    out_dir = Path("data/analysis")
    out_dir.mkdir(parents=True, exist_ok=True)
    freq.to_csv(out_dir / "cluster_frequencies.csv", index=False)

    for entity in assignments["entity"].unique():
        plot_heatmap(freq, entity, out_dir)

    print(f"Wrote frequency and proportion tables to {out_dir}")


if __name__ == "__main__":
    main()
