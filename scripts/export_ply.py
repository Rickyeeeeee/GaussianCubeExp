"""Convert saved ShapeNet GaussianCube tensors to Gaussian-splat PLY files."""
import argparse
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from plyfile import PlyData, PlyElement


def export(source, destination, mean, std, bound):
    volume = torch.load(str(source), map_location="cpu").float()
    if volume.ndim != 4 or volume.shape[-1] != 14:
        raise ValueError(f"Expected a degree-0 tensor with shape (H, W, D, 14): {source}")
    if mean.shape != volume.shape or std.shape != volume.shape:
        raise ValueError("Checkpoint statistics and sample shapes do not match")
    volume = (volume * std + mean).reshape(-1, 14)
    if not torch.isfinite(volume).all():
        raise ValueError(f"Non-finite values in {source}")

    axes = [np.linspace(-bound, bound, n) for n in mean.shape[:3]]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    data = volume.numpy()
    xyz = data[:, :3] + grid
    opacity = np.clip(data[:, 6:7], 1e-6, 1 - 1e-6)
    scale = np.clip(data[:, 7:10], 1e-8, 1)
    rotation = data[:, 10:14]
    norms = np.linalg.norm(rotation, axis=1, keepdims=True)
    rotation = rotation / np.maximum(norms, 1e-12)
    rotation[norms[:, 0] < 1e-12] = [1, 0, 0, 0]
    # Standard 3DGS PLY stores opacity and scale before sigmoid/exp activation.
    values = np.concatenate((xyz, np.zeros_like(xyz), data[:, 3:6],
                             np.log(opacity / (1 - opacity)), np.log(scale), rotation), axis=1)
    names = ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2",
             "opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    vertices = np.empty(len(values), dtype=[(name, "f4") for name in names])
    for index, name in enumerate(names):
        vertices[name] = values[:, index]
    PlyData([PlyElement.describe(vertices, "vertex")], text=False).write(str(destination))
    print(f"{source} -> {destination}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Sample .pt file or directory of rank_*.pt files")
    parser.add_argument("--model", choices=["shapenet_chair", "shapenet_car"], required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    sources = sorted(args.input.glob("rank_*.pt")) if args.input.is_dir() else [args.input]
    if not sources or not all(path.is_file() for path in sources):
        parser.error("No input samples found")
    kind = args.model.split("_")[1]
    repo = "BwZhang/GaussianCube-ShapeNet" + kind.capitalize() + "-v1.0"
    mean = torch.load(hf_hub_download(repo, "mean.pt"), map_location="cpu").float()
    std = torch.load(hf_hub_download(repo, "std.pt"), map_location="cpu").float()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for source in sources:
        destination = args.output_dir / (source.stem + ".ply")
        if destination.exists():
            raise FileExistsError(f"Refusing to overwrite {destination}")
        export(source, destination, mean, std, 0.35 if kind == "chair" else 0.45)


if __name__ == "__main__":
    main()
