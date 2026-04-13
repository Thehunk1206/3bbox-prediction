import argparse
from pathlib import Path
from urllib import request
import pickle
import torch


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="scannet")
    p.add_argument("--encoder", default="_masked", help="'' or '_masked'")
    p.add_argument("--epoch", type=int, default=1080)
    p.add_argument("--base_url", default="https://dl.fbaipublicfiles.com/3detr/checkpoints")
    p.add_argument("--out_dir", default="weights/3detr")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    weights_file = f"{args.dataset}{args.encoder}_ep{args.epoch}.pth"
    metrics_file = f"{args.dataset}{args.encoder}_ep{args.epoch}_metrics.pkl"

    local_weights = out_dir / weights_file
    local_metrics = out_dir / metrics_file

    url = f"{args.base_url}/{weights_file}"
    request.urlretrieve(url, local_weights)
    print(f"Downloaded weights: {url} -> {local_weights}")

    url = f"{args.base_url}/{metrics_file}"
    request.urlretrieve(url, local_metrics)
    print(f"Downloaded metrics: {url} -> {local_metrics}")

    weights = torch.load(local_weights, map_location="cpu")
    print(f"Weights loaded successfully. Type={type(weights).__name__}")

    with open(local_metrics, "rb") as fh:
        metrics = pickle.load(fh)
    print(f"Metrics loaded successfully. Type={type(metrics).__name__}")


if __name__ == "__main__":
    main()
