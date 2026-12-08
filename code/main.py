"""Command-line entry point for coursework experiment 2."""

import argparse
from datetime import datetime
import os
from pathlib import Path


PROJECT = Path(__file__).resolve().parent.parent
DEFAULT_DATA = PROJECT / "data" / "fashion-mnist"


def main():
    # Very small matrix products can be slower with many BLAS threads.
    os.environ.setdefault("MKL_NUM_THREADS", "2")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

    from experiment import MODELS, run_experiment
    from model import ACTIVATIONS, CNNConfig

    parser = argparse.ArgumentParser(description="Train and check a NumPy CNN on Fashion-MNIST.")
    subparsers = parser.add_subparsers(dest="command", required=True)
    check = subparsers.add_parser("check", help="Verify forward and backward calculations.")
    check.add_argument("--overfit", action="store_true", help="Also overfit 32 Fashion-MNIST images.")
    check.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)

    run = subparsers.add_parser("run", help="Train, compare, and evaluate the networks.")
    model_group = run.add_mutually_exclusive_group()
    model_group.add_argument("--models", nargs="+", choices=MODELS)
    model_group.add_argument("--channels", nargs="+", type=int, help="Custom channels, one per layer.")
    run.add_argument("--activation", choices=ACTIVATIONS, help="Activation for custom channels.")
    run.add_argument("--pool-after", nargs="*", type=int, help="Custom pooling indices, starting at 1.")
    run.add_argument("--seeds", nargs="+", type=int, default=[42])
    run.add_argument("--split-seed", type=int, default=42)
    run.add_argument("--epochs", type=int, help="Default: 20, or 2 with --quick.")
    run.add_argument("--batch-size", type=int, default=64)
    run.add_argument("--lr", type=float, default=0.01)
    run.add_argument("--quick", action="store_true", help="Use reduced training and validation sets.")
    run.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    run.add_argument("--out", type=Path, help="Path for a new output directory.")
    args = parser.parse_args()

    if args.command == "check":
        from checks import check_gradients, check_overfit

        check_gradients()
        if args.overfit:
            check_overfit(args.data_dir)
        return

    if args.epochs is None:
        args.epochs = 2 if args.quick else 10
    if args.epochs < 1 or args.batch_size < 1 or not 0 < args.lr < float("inf"):
        run.error("--epochs and --batch-size must be positive, and --lr must be positive and finite.")
    if args.split_seed < 0 or any(seed < 0 for seed in args.seeds):
        run.error("Random seeds must be nonnegative integers.")
    names = args.models if args.models is not None else list(MODELS)
    if len(names) != len(set(names)) or len(args.seeds) != len(set(args.seeds)):
        run.error("Model names and seeds must be unique.")
    if args.channels is not None:
        pool_after = range(1, min(2, len(args.channels)) + 1)
        if args.pool_after is not None:
            pool_after = args.pool_after
        try:
            custom = CNNConfig(tuple(args.channels), args.activation or "relu", tuple(pool_after))
        except ValueError as error:
            run.error(str(error))
        configs = {"custom": custom}
    else:
        if args.activation is not None or args.pool_after is not None:
            run.error("--activation and --pool-after require --channels.")
        configs = {name: MODELS[name] for name in names}
    if args.out is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        args.out = PROJECT / "results" / stamp
    if args.out.exists():
        run.error(f"Output directory already exists: {args.out}")
    run_experiment(args, configs)


if __name__ == "__main__":
    main()
