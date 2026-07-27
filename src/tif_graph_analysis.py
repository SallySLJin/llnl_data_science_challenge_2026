"""Identify an aligned lattice graph in a CT TIFF using its registered JSON.

The JSON graph is the geometric reference: ``junctions`` supply node locations
in TIFF voxel coordinates (x, y, z), and ``struts`` supply graph edges.  No STL
is read and no registration is performed.  The TIFF is sampled only to attach
image-derived intensity/material-support measurements to those graph elements.

Example
-------
python src/tif_graph_analysis.py \
  "data/missing_struts/tif_stacks/210127_Brian_Tran_strut_lattices_0point5dash1 1 Slices.tif" \
  "data/missing_struts/registered_jsons/210127_Brian_Tran_strut_lattices_0point5dash1 1 Slices.json" \
  outputs/missing_struts_graph
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tifffile
from matplotlib.collections import LineCollection
from scipy.ndimage import map_coordinates
from skimage.filters import threshold_otsu


DEFAULT_TIF = Path("data/missing_struts/tif_stacks/210127_Brian_Tran_strut_lattices_0point5dash1 1 Slices.tif")
DEFAULT_JSON = Path("data/missing_struts/registered_jsons/210127_Brian_Tran_strut_lattices_0point5dash1 1 Slices.json")
DEFAULT_OUTPUT = Path("outputs/missing_struts_json_graph")


def load_graph(path: Path) -> tuple[dict[int, dict], list[dict]]:
    """Load and validate the JSON's explicit junction/strut graph."""
    graph = json.loads(path.read_text(encoding="utf-8"))
    junctions = graph.get("junctions")
    struts = graph.get("struts")
    if not isinstance(junctions, list) or not isinstance(struts, list):
        raise ValueError("JSON must contain list fields 'junctions' and 'struts'.")
    nodes = {int(node["id"]): node for node in junctions}
    if len(nodes) != len(junctions):
        raise ValueError("Junction IDs must be unique.")
    for node in nodes.values():
        if len(node.get("position", [])) != 3:
            raise ValueError(f"Junction {node['id']} has no 3-D position.")
    for edge in struts:
        if int(edge["junction0"]) not in nodes or int(edge["junction1"]) not in nodes:
            raise ValueError(f"Strut {edge.get('id')} references a missing junction.")
    return nodes, struts


def material_threshold(volume: np.ndarray, stride: int) -> float:
    """Estimate a bright-material threshold from a bounded, evenly spaced sample."""
    sample = np.asarray(volume[::stride, ::stride, ::stride], dtype=np.float32)
    if sample.size == 0 or float(sample.max()) <= float(sample.min()):
        raise ValueError("TIFF has insufficient intensity range for material sampling.")
    return float(threshold_otsu(sample))


def sample_volume(volume: np.ndarray, xyz: np.ndarray) -> np.ndarray:
    """Trilinearly sample a (z, y, x) TIFF at JSON (x, y, z) coordinates."""
    return map_coordinates(volume, xyz[:, [2, 1, 0]].T, order=1, mode="constant", cval=np.nan)


def node_rows(nodes: dict[int, dict], degree: dict[int, int], volume: np.ndarray,
              threshold: float, radius: int) -> list[dict]:
    """Attach local cubic-neighbourhood material support to every JSON node."""
    offsets = np.stack(np.meshgrid(np.arange(-radius, radius + 1),
                                   np.arange(-radius, radius + 1),
                                   np.arange(-radius, radius + 1), indexing="ij"), axis=-1).reshape(-1, 3)
    rows: list[dict] = []
    node_ids = sorted(nodes)
    # A few large interpolation calls are dramatically faster than one call per
    # node, but batches keep the temporary coordinate array modest in size.
    for begin in range(0, len(node_ids), 512):
        batch_ids = node_ids[begin:begin + 512]
        positions = np.asarray([nodes[node_id]["position"] for node_id in batch_ids], dtype=float)
        values_by_node = sample_volume(volume, (positions[:, None, :] + offsets).reshape(-1, 3)).reshape(len(batch_ids), -1)
        for node_id, xyz, values in zip(batch_ids, positions, values_by_node):
            node = nodes[node_id]
            finite = values[np.isfinite(values)]
            rows.append({
                "node_id": node_id,
                "x": xyz[0], "y": xyz[1], "z": xyz[2],
                "lattice_i": node.get("indices", [None, None, None])[0],
                "lattice_j": node.get("indices", [None, None, None])[1],
                "lattice_k": node.get("indices", [None, None, None])[2],
                "degree": degree[node_id],
                "sample_count": int(finite.size),
                "mean_intensity": float(np.mean(finite)) if finite.size else float("nan"),
                "material_fraction": float(np.mean(finite > threshold)) if finite.size else float("nan"),
            })
    return rows


def edge_rows(nodes: dict[int, dict], edges: list[dict], volume: np.ndarray,
              threshold: float, samples_per_voxel: float) -> list[dict]:
    """Sample each JSON strut centreline while excluding its junction regions."""
    rows: list[dict] = []
    for begin in range(0, len(edges), 256):
        batch = edges[begin:begin + 256]
        descriptions: list[tuple[dict, int, int, float, int]] = []
        locations: list[np.ndarray] = []
        for edge in batch:
            start_id, end_id = int(edge["junction0"]), int(edge["junction1"])
            start = np.asarray(nodes[start_id]["position"], dtype=float)
            end = np.asarray(nodes[end_id]["position"], dtype=float)
            length = float(np.linalg.norm(end - start))
            count = max(8, int(np.ceil(length * samples_per_voxel)))
            descriptions.append((edge, start_id, end_id, length, count))
            locations.append(start + np.linspace(0.10, 0.90, count)[:, None] * (end - start))
        all_values = sample_volume(volume, np.concatenate(locations, axis=0))
        offset = 0
        for edge, start_id, end_id, length, count in descriptions:
            values, offset = all_values[offset:offset + count], offset + count
            finite = values[np.isfinite(values)]
            rows.append({
                "edge_id": int(edge["id"]), "junction0": start_id, "junction1": end_id,
                "unit_cell_edge_idx": edge.get("unit_cell_edge_idx"), "json_thickness": edge.get("thickness"),
                "length_voxels": length, "sample_count": int(finite.size),
                "mean_intensity": float(np.mean(finite)) if finite.size else float("nan"),
                "median_intensity": float(np.median(finite)) if finite.size else float("nan"),
                "material_fraction": float(np.mean(finite > threshold)) if finite.size else float("nan"),
            })
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else [])
        writer.writeheader()
        writer.writerows(rows)


def save_overlay(volume: np.ndarray, nodes: dict[int, dict], edges: list[dict], output: Path,
                 projection_stride: int) -> None:
    """Save a compact XY maximum-intensity projection annotated with the graph."""
    projection = np.max(np.asarray(volume[::projection_stride]), axis=0)
    figure, axis = plt.subplots(figsize=(10, 10), constrained_layout=True)
    axis.imshow(projection, cmap="gray", origin="lower")
    segments = [[nodes[int(edge["junction0"])]["position"][:2],
                 nodes[int(edge["junction1"])]["position"][:2]] for edge in edges]
    axis.add_collection(LineCollection(segments, colors="#00d9ff", linewidths=0.22, alpha=0.55))
    coordinates = np.asarray([node["position"] for node in nodes.values()])
    axis.scatter(coordinates[:, 0], coordinates[:, 1], s=0.7, c="#ffb000", alpha=0.8, linewidths=0)
    axis.set(title="Registered JSON graph over TIF XY maximum-intensity projection", xlabel="x (voxel)", ylabel="y (voxel)")
    figure.savefig(output, dpi=220)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tif", nargs="?", type=Path, default=DEFAULT_TIF)
    parser.add_argument("graph_json", nargs="?", type=Path, default=DEFAULT_JSON)
    parser.add_argument("output", nargs="?", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--threshold-stride", type=int, default=4)
    parser.add_argument("--node-radius", type=int, default=3, help="Node sampling radius in voxels")
    parser.add_argument("--samples-per-voxel", type=float, default=0.5)
    parser.add_argument("--projection-stride", type=int, default=4)
    args = parser.parse_args()
    if args.threshold_stride < 1 or args.node_radius < 0 or args.samples_per_voxel <= 0 or args.projection_stride < 1:
        parser.error("sampling strides must be >= 1, radius >= 0, and samples-per-voxel > 0")

    nodes, edges = load_graph(args.graph_json)
    volume = tifffile.memmap(args.tif)
    if volume.ndim != 3:
        raise ValueError(f"Expected a 3-D TIFF stack, received {volume.shape}.")
    positions = np.asarray([node["position"] for node in nodes.values()])
    upper_xyz = np.asarray(volume.shape[::-1], dtype=float) - 1
    if np.any(positions < 0) or np.any(positions > upper_xyz):
        raise ValueError(f"JSON positions fall outside TIFF bounds x/y/z={upper_xyz.tolist()}; they are not aligned.")

    threshold = material_threshold(volume, args.threshold_stride)
    degree = {node_id: 0 for node_id in nodes}
    for edge in edges:
        degree[int(edge["junction0"])] += 1
        degree[int(edge["junction1"])] += 1
    node_measurements = node_rows(nodes, degree, volume, threshold, args.node_radius)
    edge_measurements = edge_rows(nodes, edges, volume, threshold, args.samples_per_voxel)

    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "nodes.csv", node_measurements)
    write_csv(args.output / "edges.csv", edge_measurements)
    save_overlay(volume, nodes, edges, args.output / "graph_overlay_xy.png", args.projection_stride)
    summary = {
        "tif": str(args.tif), "graph_json": str(args.graph_json), "tif_shape_zyx": list(volume.shape),
        "coordinate_convention": "JSON position is [x, y, z] in registered TIFF voxel coordinates",
        "registration": "none; the supplied JSON is already aligned to the TIFF",
        "material_threshold": threshold, "node_count": len(nodes), "edge_count": len(edges),
        "mean_node_material_fraction": float(np.nanmean([row["material_fraction"] for row in node_measurements])),
        "mean_edge_material_fraction": float(np.nanmean([row["material_fraction"] for row in edge_measurements])),
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
