"""Run the glyph reranking pilot, freeze the follow-up, or evaluate a locked partition."""
import argparse
from pathlib import Path

from obc_lt.analysis.glyph_rerank import run_pilot
from obc_lt.analysis.glyph_rerank_followup import evaluate, freeze


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path, default=Path("experiments/results/glyph_rerank"))
    parser.add_argument("--cache", type=Path, default=Path("data/cache/glyph_rerank"))
    parser.add_argument("--stage", choices=("pilot", "freeze", "cross-validation", "test"), default="pilot")
    args = parser.parse_args()
    root, output, cache = (p.resolve() for p in (args.root, args.output, args.cache))
    if args.stage == "pilot":
        run_pilot(root, output, cache)
    elif args.stage == "freeze":
        freeze(root, output)
    else:
        evaluate(root, output, cache, args.stage)
