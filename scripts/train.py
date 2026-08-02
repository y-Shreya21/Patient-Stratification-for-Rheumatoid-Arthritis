"""Script to run the clinical Patient Stratification training pipeline."""

import argparse
import os
import sys

# Add src to path for direct imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from config import load_config
from pipeline import ClinicalPatientStratificationPipeline


def main():
    parser = argparse.ArgumentParser(
        description="Run clinical Patient Stratification training pipeline."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="Path to YAML configuration file.",
    )
    parser.add_argument(
        "--seed", type=int, help="Override random seed for reproducibility."
    )
    parser.add_argument(
        "--clusters", type=int, dest="n_clusters", help="Override number of clusters."
    )

    args = parser.parse_args()

    # Load configuration
    config = load_config(args.config)

    # Apply overrides
    if args.seed is not None:
        config["seed"] = args.seed
    if args.n_clusters is not None:
        config["clustering"]["n_clusters"] = args.n_clusters

    pipeline = ClinicalPatientStratificationPipeline(config)
    pipeline.run()


if __name__ == "__main__":
    main()
