"""Command-line entry points for the seed-42 experiment."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from .g2 import load_calibration, reference_calibration
from .splits import SPLITS
from .utils import file_sha256, read_json, require


class Settings:
    def __init__(self, path: Path):
        self.data = read_json(path)
        self.base = path.resolve().parent
        self.output = self.path("output")

    def path(self, key: str) -> Path:
        value = self.data.get(key)
        require(isinstance(value, str) and value.strip(), f"Set '{key}' in the configuration.")
        return (self.base / Path(value).expanduser()).resolve()

    def checkpoint(self) -> Path:
        if self.data.get("checkpoint"):
            return self.path("checkpoint")
        folder = self.output / "training"
        require((folder / "train.json").is_file(), "Set 'checkpoint' or finish training first.")
        best = folder / "best.pth"
        require(
            file_sha256(best) == read_json(folder / "train.json")["checkpoint_sha256"],
            "Training checkpoint has changed.",
        )
        return best

    def tiles(self):
        from .data import Tiles

        return Tiles(self.path("source_images"), self.path("source_masks"))


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="csrpv", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    def command(name, description):
        cmd = commands.add_parser(name, help=description)
        cmd.add_argument("--config", type=Path, required=True, help="Local JSON settings.")
        return cmd

    training = command("train", "Train the seed-42 model.")
    training.add_argument(
        "--resume", action="store_true", help="Continue after the last saved epoch."
    )
    training.add_argument(
        "--smoke", action="store_true", help="Run one offline train and validation batch."
    )
    command("calibrate", "Estimate G2 on the source validation split.")
    prediction = command("predict", "Predict A, B, C and D without reading their masks.")
    prediction.add_argument(
        "--reference",
        action="store_true",
        help="Use archived source counts and CDF with the original checkpoint.",
    )
    prediction.add_argument(
        "--split",
        choices=tuple(SPLITS),
        default="all",
        help="Select development (A, B, C), frozen (D) or all scenes.",
    )
    return parser


def run(args) -> None:
    cfg = Settings(args.config)
    output = cfg.output
    predictions = output / "predictions"

    from .runtime import configure_device

    device = configure_device(cfg.data.get("device", "auto"))
    if args.command == "train":
        from .training import train

        require(not cfg.data.get("checkpoint"), "Leave 'checkpoint' empty for training.")
        path = train(
            cfg.tiles(),
            output / ("smoke" if args.smoke else "training"),
            device,
            encoder_weights=None if args.smoke else "imagenet",
            resume=args.resume,
            smoke=args.smoke,
        )
        print(f"Saved checkpoint: {path}")
        return

    from .inference import TiledInfer
    from .model import load_model

    path = cfg.checkpoint()
    checksum = file_sha256(path)
    calibration = output / "calibration"
    if args.command == "calibrate":
        from .calibration import calibrate

        tiles = cfg.tiles()
        if not cfg.data.get("checkpoint"):
            training = read_json(output / "training" / "train.json")
            require(
                tiles.fingerprint == training["recipe"]["source_sha256"],
                "The source files have changed since training.",
            )
        engine = TiledInfer(load_model(path, device), device)
        frozen = calibrate(tiles, engine, checksum, calibration)
        print(f"Frozen G2 threshold: {frozen['threshold']:.2f}")
        return

    from .scenes import predict

    if args.reference:
        frozen = reference_calibration()
    else:
        frozen = load_calibration(calibration)
    require(
        checksum == frozen["checkpoint_sha256"],
        "Checkpoint does not match this calibration. Run calibrate for your own weights.",
    )
    images = cfg.path("scene_images")
    engine = TiledInfer(load_model(path, device), device)
    predict(engine, images, frozen, predictions, split=args.split)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    parser = _parser()
    args = parser.parse_args()
    try:
        run(args)
    except (OSError, ValueError) as error:
        parser.error(str(error))
