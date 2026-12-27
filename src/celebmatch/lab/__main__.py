"""Prepare data, train face representations, and measure held-out retrieval."""

import argparse
import json
from pathlib import Path

from .data import prepare
from .models import MODEL_NAMES
from .synthetic import fixtures
from .training import TrainingConfig, evaluate, fit


def add_train_options(parser):
    parser.add_argument("dataset", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("--models", nargs="+", choices=MODEL_NAMES, default=list(MODEL_NAMES))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=.0003)
    parser.add_argument("--dimension", type=int, default=128)
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--beta", type=float, default=.015)
    parser.add_argument("--critic-steps", type=int, default=3)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--resume", action="store_true", help="Resume an interrupted run with the same settings.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare", help="Detect faces, remove duplicates and split by person.")
    prep.add_argument("source", type=Path)
    prep.add_argument("output", type=Path)
    prep.add_argument("--seed", type=int, default=42)
    prep.add_argument("--gallery-size", type=int, default=1)
    prep.add_argument("--duplicate-distance", type=int, default=8)
    mode = prep.add_mutually_exclusive_group()
    mode.add_argument("--yunet", type=Path)
    mode.add_argument("--already-cropped", action="store_true")
    prep.add_argument("--synthetic", action="store_true", help="Mark drawn or otherwise synthetic fixtures.")
    prep.add_argument("--identity-file", type=Path, help="Whitespace-separated image and identity, for CelebA.")
    prep.add_argument("--max-people", type=int)
    prep.add_argument("--max-photos-per-person", type=int)

    test_fixture = commands.add_parser("fixture", help="Draw a synthetic dataset for offline testing.")
    test_fixture.add_argument("output", type=Path)
    test_fixture.add_argument("--people", type=int, default=12)
    test_fixture.add_argument("--photos", type=int, default=8)
    test_fixture.add_argument("--seed", type=int, default=17)

    add_train_options(commands.add_parser("train", help="Select per-model checkpoints on development retrieval."))
    benchmark = commands.add_parser("benchmark", help="Train and evaluate all requested models.")
    add_train_options(benchmark)
    score = commands.add_parser("evaluate", help="Evaluate a completed, frozen run.")
    score.add_argument("dataset", type=Path)
    score.add_argument("run", type=Path)
    score.add_argument("--split", choices=("dev", "test"), default="test")
    score.add_argument("--device", choices=("auto", "cpu", "cuda"))

    args = parser.parse_args()
    try:
        if args.command == "fixture":
            fixtures(args.output, people=args.people, photos=args.photos, seed=args.seed)
            print(f"Wrote {args.people * args.photos} synthetic photos to {args.output}.")
        elif args.command == "prepare":
            manifest = prepare(args.source, args.output, seed=args.seed, gallery_size=args.gallery_size,
                               duplicate_distance=args.duplicate_distance, yunet=args.yunet,
                               cropped=args.already_cropped, kind="synthetic" if args.synthetic else "portraits",
                               identities=args.identity_file, max_people=args.max_people,
                               max_photos=args.max_photos_per_person)
            print(json.dumps({key: manifest[key] for key in ("kind", "fingerprint", "counts", "people")}, indent=2))
            print(f"Skipped {len(manifest['skipped'])} photos. See {args.output / 'dataset.json'}.")
        elif args.command == "evaluate":
            evaluate(args.dataset, args.run, args.split, args.device)
        else:
            cfg = TrainingConfig(**{name: getattr(args, name) for name in TrainingConfig.__dataclass_fields__})
            fit(args.dataset, args.run, args.models, cfg, resume=args.resume)
            if args.command == "benchmark":
                evaluate(args.dataset, args.run)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
