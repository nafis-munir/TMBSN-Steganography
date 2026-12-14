"""Held-out grayscale prediction and residual analysis."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.io import savemat

from pixel_project import images, read, model


@torch.no_grad()
def predict(net, a, args):
    """Predict full-resolution grayscale intensities."""

    h, w = a.shape
    tile = args.tile
    halo = args.halo

    padded = np.pad(
        a,
        (
            (halo, halo + (-h) % tile),
            (halo, halo + (-w) % tile)
        ),
        mode="constant"
    )

    out = np.empty((h, w), dtype=np.float32)

    net.eval()

    for i in range(0, h, tile):
        for j in range(0, w, tile):

            patch = padded[
                i:i + tile + 2 * halo,
                j:j + tile + 2 * halo
            ]

            x = torch.from_numpy(patch.copy()).to(
                args.device,
                dtype=torch.float32
            )[None, None] / 255.0

            y = net(x, args.hole)[0, 0]
            y = y.cpu().numpy() * 255.0

            hi = min(tile, h - i)
            wi = min(tile, w - j)

            out[i:i + hi, j:j + wi] = y[
                halo:halo + hi,
                halo:halo + wi
            ]

    if not np.isfinite(out).all():
        raise RuntimeError("Nonfinite predictions")

    return np.clip(out, 0, 255)


def calculate_residual(a, mu):
    """Calculate signed reconstruction errors."""

    a = np.asarray(a, dtype=np.float32)
    mu = np.asarray(mu, dtype=np.float32)

    if a.shape != mu.shape:
        raise ValueError("Image dimensions do not match")

    if not np.isfinite(mu).all():
        raise ValueError("Nonfinite predictions")

    return a - mu


def main():

    parser = argparse.ArgumentParser(
        description="TM-BSN grayscale reconstruction analysis"
    )

    parser.add_argument("--covers", required=True)
    parser.add_argument("--repo", default="TM-BSN")
    parser.add_argument("--out", default="output")
    parser.add_argument("--tile", type=int, default=128)
    parser.add_argument("--halo", type=int, default=64)

    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu"
    )

    args = parser.parse_args()

    root = Path(args.out)

    config = json.loads(
        (root / "config.json").read_text()
    )

    splits = json.loads(
        (root / "splits.json").read_text()
    )

    args.features = config["features"]
    args.blocks = config["blocks"]
    args.hole = config["hole"]

    image_paths = {
        p.name: p for p in images(args.covers)
    }

    prediction_dir = root / "predictions"
    diagnostic_dir = root / "diagnostics"

    prediction_dir.mkdir(parents=True, exist_ok=True)
    diagnostic_dir.mkdir(parents=True, exist_ok=True)

    mae_values = []
    rmse_values = []

    for part in splits:

        fold = part["fold"]

        checkpoint_path = (
            root / "checkpoints" / f"fold_{fold}.pt"
        )

        checkpoint = torch.load(
            checkpoint_path,
            map_location=args.device,
            weights_only=True
        )

        net = model(args)
        net.load_state_dict(checkpoint["model"])
        net.eval()

        training_names = set(checkpoint["train_names"])

        print(f"Processing fold {fold}")

        for name in part["held_out"]:

            if name in training_names:
                raise RuntimeError(
                    f"Training overlap detected: {name}"
                )

            path = image_paths[name]

            a = read(path)
            mu = predict(net, a, args)

            delta = calculate_residual(a, mu)

            mae = float(np.mean(np.abs(delta)))
            rmse = float(np.sqrt(np.mean(delta**2)))

            mae_values.append(mae)
            rmse_values.append(rmse)

            # Save grayscale reconstruction.
            Image.fromarray(
                np.rint(mu).astype(np.uint8)
            ).save(prediction_dir / name)

            # Save full-precision reconstruction diagnostics.
            savemat(
                diagnostic_dir / f"{path.stem}.mat",
                {
                    "mu_hat": mu,
                    "delta_hat": delta,
                    "fold": fold,
                    "MAE": mae,
                    "RMSE": rmse
                },
                do_compression=True
            )

            print(
                f"{name}: MAE={mae:.4f}, "
                f"RMSE={rmse:.4f}"
            )

        del net

    print("\nReconstruction summary")
    print(f"Images processed: {len(mae_values)}")
    print(f"Mean MAE: {np.mean(mae_values):.4f}")
    print(f"Mean RMSE: {np.mean(rmse_values):.4f}")


if __name__ == "__main__":
    main()