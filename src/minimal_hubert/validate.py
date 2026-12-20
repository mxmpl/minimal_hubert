import json
import logging
import math
from pathlib import Path

import polars as pl
import torch
from spidr.checkpoint import find_checkpoints
from spidr.config import MaskingConfig
from spidr.environment import set_seed, setup_environment, setup_pytorch
from spidr.tools import init_logger
from torch.utils.data import DataLoader

from .config import hubert_data_config
from .data import build_dataloader_with_labels
from .model import HuBERTPretrain

logger = logging.getLogger()


@torch.no_grad()
def validate(
    model: HuBERTPretrain,
    loader: DataLoader,
    device: torch.device,
    dtype: torch.dtype,
) -> dict[str, float | None]:
    model.eval()
    total_loss = torch.zeros(1, device=device)
    total_feature_loss = torch.zeros(1, device=device)
    mixed_precision = dtype != torch.float32
    for waveforms, labels, attention_mask, mask in loader:
        with torch.autocast("cuda", dtype, mixed_precision):
            loss, outputs = model(
                waveforms.to(device, non_blocking=True),
                labels.to(device, non_blocking=True),
                mask=mask.to(device, non_blocking=True),
                attention_mask=attention_mask.to(device, non_blocking=True) if attention_mask is not None else None,
            )
        total_loss += loss.mean()
        total_feature_loss += outputs["feature_loss"]
    total_loss /= len(loader)
    total_feature_loss /= len(loader)
    losses = {"loss": total_loss.item(), "feature_loss": total_feature_loss.item()}
    return {k: v if math.isfinite(v) else None for k, v in losses.items()}


def validate_all_checkpoints(manifest: str, checkpoints: str | Path, output: str | Path, *, seed: int = 0) -> None:
    init_logger()
    set_seed(seed)
    setup_pytorch(use_deterministic=False)
    setup_environment()
    device, dtype = torch.device("cuda"), torch.bfloat16
    for path in find_checkpoints(Path(checkpoints)):
        set_seed(seed)  # Same batches and masks for every checkpoint
        loader = build_dataloader_with_labels(hubert_data_config(manifest), MaskingConfig())
        model = HuBERTPretrain.from_pretrained(path).to(device)
        losses = validate(model, loader, device, dtype)
        with Path(output).open("a", encoding="utf-8") as f:
            f.write(json.dumps({"name": path.stem} | losses, separators=(",", ":")) + "\n")


def find_and_symlink_best_checkpoint(checkpoints: str | Path, validation: str | Path) -> None:
    best = pl.read_ndjson(validation).sort("name").filter(pl.col("loss") == pl.col("loss").min()).to_dicts()[0]
    logger.info("Best checkpoint: '%s' with %s val. loss", best["name"], best["loss"])
    best_link = Path(checkpoints) / "best.pt"
    best_link.unlink(missing_ok=True)
    best_link.symlink_to(f"{best['name']}.pt")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run validation for all existing HuBERT checkpoints")
    parser.add_argument("path_manifest", type=str, help="Path to the validation manifest file")
    parser.add_argument("path_checkpoints", type=Path, help="Directory containing all intermediate checkpoints")
    parser.add_argument("output_validation", type=Path, help="Path to the output JSONL file with validation losses")
    args = parser.parse_args()
    validate_all_checkpoints(args.path_manifest, args.path_checkpoints, args.output_validation)
    find_and_symlink_best_checkpoint(args.path_checkpoints, args.output_validation)
