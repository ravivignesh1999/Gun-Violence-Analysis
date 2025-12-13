"""Entrypoint to run all pipeline tasks end-to-end."""

from src.coref_extraction import main as run_coref
from src.description_extraction import main as run_descriptions
from src.clustering import main as run_clustering
from cluster_evaluation import main as run_cluster_eval
from src.outlet_analysis import main as run_outlet_analysis
from src.statistics_tests import main as run_stats


def main():
    print("=== Task 1: Coreference + context extraction ===")
    run_coref()

    print("=== Task 2: Description extraction ===")
    run_descriptions()

    print("=== Task 3: Embeddings + clustering ===")
    run_clustering()

    print("=== Task 4: Cluster evaluation ===")
    run_cluster_eval()

    print("=== Task 5: Cross-outlet analysis ===")
    run_outlet_analysis()

    print("=== Task 6: Statistical tests ===")
    run_stats()

    print("Pipeline complete.")


if __name__ == "__main__":
    main()
