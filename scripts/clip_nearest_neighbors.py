"""Compare generated GaussianCube objects using multiview CLIP embeddings.

Run from the repository root; see --help for the standalone CLI. Inputs are
existing render_images/rank_*_render_*_cam_*.png files, never regenerated.
"""
import argparse
import csv
import hashlib
import html
import json
import re
from pathlib import Path

import numpy as np
from PIL import Image


IMAGE_PATTERN = re.compile(r"rank_(\d+)_render_(\d+)_cam_(\d+)\.png")
CAMERA_COUNT = 60


def discover_images(input_dir, view_step):
    if view_step <= 0 or CAMERA_COUNT % view_step:
        raise ValueError("--view-step must be a positive divisor of 60")
    cameras = list(range(0, CAMERA_COUNT, view_step))
    groups = {}
    for path in sorted((input_dir / "render_images").glob("*.png")):
        match = IMAGE_PATTERN.fullmatch(path.name)
        if match is None:
            continue
        rank, sample, camera = map(int, match.groups())
        views = groups.setdefault((rank, sample), {})
        if camera in views:
            raise ValueError(f"Duplicate camera ID for {path}")
        views[camera] = path
    if len(groups) < 2:
        raise ValueError("At least two rendered objects are required")
    objects, paths, manifest = [], [], []
    for (rank, sample), views in sorted(groups.items()):
        object_id = f"rank_{rank:02d}_sample_{sample:06d}"
        missing = sorted(set(cameras) - set(views))
        if missing:
            raise ValueError(f"{object_id}: missing camera IDs {missing}")
        objects.append(object_id)
        selected = []
        for camera in cameras:
            path = views[camera]
            try:
                with Image.open(path) as image:
                    image.load()
                    size = list(image.size)
            except (OSError, ValueError) as error:
                raise ValueError(f"Cannot read image {path}: {error}") from error
            selected.append(path)
            manifest.append({
                "object_id": object_id, "camera_id": camera,
                "path": str(path.relative_to(input_dir)),
                "size": size, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            })
        paths.append(selected)
    return objects, cameras, paths, manifest


def normalize(values):
    values = np.asarray(values, dtype=np.float32)
    norms = np.linalg.norm(values, axis=-1, keepdims=True)
    if not np.isfinite(values).all() or not np.isfinite(norms).all() or np.any(norms < 1e-12):
        raise ValueError("Embeddings must be finite and have nonzero norms")
    return values / norms


def calculate_distances(view_embeddings):
    if view_embeddings.ndim != 3 or len(view_embeddings) < 2:
        raise ValueError("Expected embeddings shaped (objects >= 2, views, dimensions)")
    views = normalize(view_embeddings)
    objects = normalize(views.mean(axis=1))
    pooled = np.clip(1 - objects @ objects.T, 0, 2)
    matched = np.clip(1 - np.einsum("ivd,jvd->ij", views, views) / views.shape[1], 0, 2)
    np.fill_diagonal(pooled, 0)
    np.fill_diagonal(matched, 0)
    return views, objects, pooled, matched


def rank_neighbors(distances, top_k):
    if not 1 <= top_k < len(distances):
        raise ValueError("--top-k must be between 1 and the number of objects minus one")
    scores = distances.copy()
    np.fill_diagonal(scores, np.inf)
    # Stable ordering resolves ties using the already sorted object IDs.
    return np.argsort(scores, axis=1, kind="stable")[:, :top_k]


def rank_pairs(distances):
    i, j = np.triu_indices(len(distances), k=1)
    order = np.argsort(distances[i, j], kind="stable")
    return list(zip(i[order].tolist(), j[order].tolist()))


def encode_images(paths, model_name, batch_size, device):
    import torch
    import transformers
    from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection
    from tqdm import tqdm

    if device.startswith("cuda") and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable; use --device cpu or fix GPU visibility")
    processor = CLIPImageProcessor.from_pretrained(model_name)
    model = CLIPVisionModelWithProjection.from_pretrained(model_name).float().to(device).eval()
    flattened = [path for views in paths for path in views]
    embeddings = []
    with torch.no_grad():
        for start in tqdm(range(0, len(flattened), batch_size), desc="Encoding CLIP views"):
            images = []
            for path in flattened[start:start + batch_size]:
                with Image.open(path) as image:
                    images.append(image.convert("RGB"))
            inputs = processor(images=images, return_tensors="pt")
            inputs = {key: value.to(device) for key, value in inputs.items()}
            output = model(**inputs).image_embeds
            embeddings.append(output.float().cpu().numpy())
    values = np.concatenate(embeddings).reshape(len(paths), len(paths[0]), -1)
    metadata = {
        "model": model_name, "model_revision": getattr(model.config, "_commit_hash", None),
        "processor": processor.to_dict(), "dtype": "float32", "device": device,
        "torch": str(torch.__version__), "transformers": transformers.__version__,
    }
    return values, metadata


def write_csv(path, fields, rows):
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        writer.writerows(rows)


def describe(values):
    return {
        "mean": float(np.mean(values)), "min": float(np.min(values)),
        "max": float(np.max(values)),
        "percentiles": {str(p): float(np.percentile(values, p)) for p in [5, 25, 50, 75, 95]},
    }


def write_plots(output_dir, nearest, all_pairs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for name, values, title, ylabel in [
        ("nearest_neighbor_distances", nearest, "Nearest other object", "Objects"),
        ("all_pair_distances", all_pairs, "All unique object pairs", "Pairs"),
    ]:
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.hist(values, bins=20, edgecolor="white")
        ax.set(xlabel="Pooled CLIP cosine distance (smaller = more similar)", ylabel=ylabel, title=title)
        fig.tight_layout()
        fig.savefig(str(output_dir / (name + ".png")), dpi=150)
        plt.close(fig)


def write_report(output_dir, objects, cameras, paths, pooled, matched, pairs, summary):
    assets = output_dir / "thumbnails"
    assets.mkdir()
    for index in sorted({index for pair in pairs for index in pair}):
        for camera, path in zip(cameras, paths[index]):
            with Image.open(path) as image:
                thumbnail = image.convert("RGB")
                thumbnail.thumbnail((160, 160))
                thumbnail.save(str(assets / f"{objects[index]}_cam_{camera:02d}.jpg"), quality=85)
    chunks = ["""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Generated-chair CLIP nearest neighbors</title>
<style>body{font:16px system-ui;margin:24px;color:#222}table{border-collapse:collapse}
td,th{padding:4px;text-align:center}img{max-width:140px}td:first-child{text-align:left}
.scroll{overflow-x:auto}section{margin:32px 0}.plot{max-width:650px;width:100%}</style>
<h1>Generated-object CLIP nearest neighbors</h1>
<p>Smaller distances indicate greater CLIP similarity. These are candidates for visual review;
scores do not establish duplicates, geometric identity, or training-set memorization.</p>"""]
    chunks.append(f"<p>{len(objects)} objects; {len(cameras)} views per object. "
                  f"Model: {html.escape(summary['encoder']['model'])}. "
                  f"Median nearest-neighbor distance: {summary['nearest_neighbor_distances']['percentiles']['50']:.6f}.</p>")
    chunks.append('<p><a href="nearest_neighbors.csv">All nearest neighbors (CSV)</a> · '
                  '<a href="closest_pairs.csv">Ranked unique pairs (CSV)</a> · '
                  '<a href="summary.json">Settings and summary</a></p>')
    for name in ["nearest_neighbor_distances", "all_pair_distances"]:
        chunks.append(f'<img class="plot" src="{name}.png" alt="{name.replace("_", " ")}">')
    chunks.append("<h2>Closest unique pairs</h2><p>Each column uses the same camera for both objects. "
                  "Matching-view distance is the average distance between corresponding camera embeddings.</p>")
    for number, (i, j) in enumerate(pairs, 1):
        chunks.append(f"<section><h3>Pair {number}: pooled {pooled[i, j]:.6f}; "
                      f"matching-view {matched[i, j]:.6f}</h3><div class=\"scroll\"><table>")
        chunks.append("<tr><th>Object</th>" + "".join(f"<th>Camera {v:02d}</th>" for v in cameras) + "</tr>")
        for index in [i, j]:
            object_id = html.escape(objects[index])
            chunks.append(f"<tr><th>{object_id}</th>" + "".join(
                f'<td><img loading="lazy" src="thumbnails/{object_id}_cam_{v:02d}.jpg" '
                f'alt="{object_id}, camera {v:02d}"></td>' for v in cameras) + "</tr>")
        chunks.append("</table></div></section>")
    chunks.append("</html>")
    (output_dir / "report.html").write_text("\n".join(chunks), encoding="utf-8")


def save_results(output_dir, objects, cameras, paths, manifest, raw_embeddings, encoder, args):
    views, embeddings, pooled, matched = calculate_distances(raw_embeddings)
    neighbors = rank_neighbors(pooled, args.top_k)
    pairs = rank_pairs(pooled)
    nearest = pooled[np.arange(len(objects)), neighbors[:, 0]]
    all_distances = pooled[np.triu_indices(len(objects), k=1)]
    summary = {
        "object_count": len(objects), "view_count": len(cameras), "image_count": len(manifest),
        "unique_pair_count": len(pairs), "camera_ids": cameras, "top_k": args.top_k,
        "review_pair_count": min(args.top_pairs, len(pairs)),
        "nearest_neighbor_distances": describe(nearest), "all_pair_distances": describe(all_distances),
        "encoder": encoder, "numpy": np.__version__,
        "input_dir": str(args.input_dir.resolve()), "batch_size": args.batch_size,
        "aggregation": "normalize each view; mean views; normalize object",
        "distance": "1 - cosine similarity", "manifest": manifest,
        "interpretation": "Descriptive generated-set similarity; no duplicate threshold or memorization claim.",
    }
    np.savez_compressed(str(output_dir / "embeddings.npz"), view_embeddings=views,
                        object_embeddings=embeddings, object_ids=np.array(objects), camera_ids=np.array(cameras))
    np.save(str(output_dir / "pooled_distances.npy"), pooled)
    np.save(str(output_dir / "matching_view_distances.npy"), matched)
    (output_dir / "object_ids.json").write_text(json.dumps(objects, indent=2) + "\n")
    write_csv(output_dir / "nearest_neighbors.csv",
              ["object_id", "neighbor_rank", "neighbor_id", "pooled_distance", "matching_view_distance"],
              ((objects[i], rank + 1, objects[j], float(pooled[i, j]), float(matched[i, j]))
               for i, row in enumerate(neighbors) for rank, j in enumerate(row)))
    write_csv(output_dir / "closest_pairs.csv",
              ["pair_rank", "object_a", "object_b", "pooled_distance", "matching_view_distance"],
              ((rank + 1, objects[i], objects[j], float(pooled[i, j]), float(matched[i, j]))
               for rank, (i, j) in enumerate(pairs)))
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    write_plots(output_dir, nearest, all_distances)
    write_report(output_dir, objects, cameras, paths, pooled, matched, pairs[:args.top_pairs], summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True, help="Run directory containing render_images/")
    parser.add_argument("--output-dir", type=Path, required=True, help="New or empty directory for results")
    parser.add_argument("--model", default="openai/clip-vit-large-patch14")
    parser.add_argument("--view-step", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", default="cuda", help="Torch device, e.g. cuda, cuda:0, or cpu")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--top-pairs", type=int, default=20)
    args = parser.parse_args()
    try:
        if args.batch_size < 1 or args.top_pairs < 1:
            raise ValueError("--batch-size and --top-pairs must be positive")
        if args.output_dir.exists() and (not args.output_dir.is_dir() or any(args.output_dir.iterdir())):
            raise ValueError("Output directory must be new or empty; existing artifacts are never overwritten")
        objects, cameras, paths, manifest = discover_images(args.input_dir, args.view_step)
        if not 1 <= args.top_k < len(objects):
            raise ValueError("--top-k must be between 1 and the number of objects minus one")
        # Check plotting support before expensive encoding.
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot
        print(f"Validated {len(objects)} objects, {len(cameras)} views each ({len(manifest)} images)", flush=True)
        embeddings, encoder = encode_images(paths, args.model, args.batch_size, args.device)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        summary = save_results(args.output_dir, objects, cameras, paths, manifest, embeddings, encoder, args)
    except (ValueError, OSError, ImportError) as error:
        parser.exit(1, f"Error: {error}\n")
    print(f"Median nearest-neighbor distance: {summary['nearest_neighbor_distances']['percentiles']['50']:.6f}")
    print(f"Report: {args.output_dir / 'report.html'}")


if __name__ == "__main__":
    main()
