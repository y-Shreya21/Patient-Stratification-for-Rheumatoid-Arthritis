"""Script to execute the Rheumatoid Arthritis Patient Stratification pipeline."""

import argparse
from patient_stratification.config import load_config
from patient_stratification.pipeline import PatientStratificationPipeline


def main():
    parser = argparse.ArgumentParser(
        description="Run Rheumatoid Arthritis Patient Stratification training pipeline."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="Path to YAML configuration file.",
    )
    parser.add_argument(
        "--device", type=str, help="Override execution device (cpu, cuda, mps)."
    )
    parser.add_argument(
        "--seed", type=int, help="Override random seed for reproducibility."
    )
    parser.add_argument(
        "--save-plots",
        action="store_true",
        default=None,
        help="Enable diagnostic plot output.",
    )
    parser.add_argument(
        "--no-save-plots",
        action="store_false",
        dest="save_plots",
        help="Disable diagnostic plot output.",
    )
    parser.add_argument(
        "--save-embeddings",
        action="store_true",
        default=None,
        help="Enable embedding file output.",
    )
    parser.add_argument(
        "--no-save-embeddings",
        action="store_false",
        dest="save_embeddings",
        help="Disable embedding file output.",
    )

    args = parser.parse_args()

    # Load configuration
    config = load_config(args.config)

    # Apply overrides
    if args.device is not None:
        config["device"] = args.device
    if args.seed is not None:
        config["seed"] = args.seed
    if args.save_plots is not None:
        config["output"]["save_plots"] = args.save_plots
    if args.save_embeddings is not None:
        config["output"]["save_embeddings"] = args.save_embeddings

    pipeline = PatientStratificationPipeline(config)
    pipeline.run()


if __name__ == "__main__":
    main()
