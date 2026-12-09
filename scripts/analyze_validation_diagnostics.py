"""Run the long-tail extension's validation-only baseline and error analysis."""

import argparse

from obc_lt.analysis.validation_diagnostics import run


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=".")
    parser.add_argument("--output", default="experiments/results/validation_diagnostics")
    parser.add_argument("--smoke", action="store_true", help="Use only split 42, training seed 0")
    args = parser.parse_args()
    if args.smoke and args.output == parser.get_default("output"):
        parser.error("--smoke requires a separate --output directory")
    run(args.root, args.output, [(42, 0)] if args.smoke else None)
