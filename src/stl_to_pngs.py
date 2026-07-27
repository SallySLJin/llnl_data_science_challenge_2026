"""Render an STL or OBJ mesh to PNG views without a dedicated mesh package."""

from __future__ import annotations

import struct
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d.art3d import Poly3DCollection


# Change these paths to render another STL or OBJ file.
MESH_PATH = Path(
    "data/PacificVis Datasets/"
    "8x8x8 octet lattice with defects/octet_truss_8x8x8_with_defects.obj"
)
OUTPUT_DIR = Path("pngs/from_gt/octet_truss_8x8x8_with_defects")

# Large STL files can contain millions of triangles. This limit keeps rendering
# practical while retaining a uniform sample of the mesh surface.
MAX_FACETS = 100_000


def load_binary_stl(path: Path) -> np.ndarray | None:
    """Load binary STL triangles; return None when the file is not binary STL."""
    file_size = path.stat().st_size
    if file_size < 84:
        return None
    with path.open("rb") as file:
        file.seek(80)
        facet_count = struct.unpack("<I", file.read(4))[0]
    if 84 + facet_count * 50 != file_size:
        return None
    record_type = np.dtype([("normal", "<f4", 3), ("vertices", "<f4", (3, 3)), ("attribute", "<u2")])
    records = np.fromfile(path, dtype=record_type, offset=84, count=facet_count)
    return records["vertices"].astype(np.float32, copy=False)


def load_ascii_stl(path: Path) -> np.ndarray:
    """Load triangles from a simple ASCII STL file."""
    vertices: list[list[float]] = []
    with path.open("r", encoding="utf-8", errors="ignore") as file:
        for line in file:
            fields = line.strip().split()
            if len(fields) == 4 and fields[0].lower() == "vertex":
                vertices.append([float(value) for value in fields[1:]])
    if not vertices or len(vertices) % 3:
        raise ValueError(f"Could not parse STL triangles from {path}")
    return np.asarray(vertices, dtype=np.float32).reshape(-1, 3, 3)


def load_stl(path: Path) -> np.ndarray:
    """Load binary or ASCII STL triangles as an array of shape (facet, 3, 3)."""
    triangles = load_binary_stl(path)
    return triangles if triangles is not None else load_ascii_stl(path)


def load_obj(path: Path) -> np.ndarray:
    """Load OBJ vertices/faces and triangulate any polygonal faces."""
    vertices: list[list[float]] = []
    triangles: list[list[int]] = []
    with path.open("r", encoding="utf-8", errors="ignore") as file:
        for line in file:
            fields = line.strip().split()
            if not fields:
                continue
            if fields[0] == "v" and len(fields) >= 4:
                vertices.append([float(value) for value in fields[1:4]])
            elif fields[0] == "f" and len(fields) >= 4:
                face = []
                for token in fields[1:]:
                    vertex_index = int(token.split("/")[0])
                    face.append(vertex_index - 1 if vertex_index > 0 else len(vertices) + vertex_index)
                for position in range(1, len(face) - 1):
                    triangles.append([face[0], face[position], face[position + 1]])
    if not vertices or not triangles:
        raise ValueError(f"Could not parse vertices and faces from {path}")
    return np.asarray(vertices, dtype=np.float32)[np.asarray(triangles, dtype=np.int64)]


def load_mesh(path: Path) -> np.ndarray:
    """Load STL or OBJ triangles as an array of shape (facet, 3, 3)."""
    suffix = path.suffix.lower()
    if suffix == ".stl":
        return load_stl(path)
    if suffix == ".obj":
        return load_obj(path)
    raise ValueError(f"Unsupported mesh type {suffix!r}; use .stl or .obj")


def sample_triangles(triangles: np.ndarray, maximum_facets: int) -> np.ndarray:
    """Uniformly sample facets for faster rendering of very large meshes."""
    if maximum_facets < 1 or len(triangles) <= maximum_facets:
        return triangles
    indices = np.linspace(0, len(triangles) - 1, maximum_facets, dtype=int)
    return triangles[indices]


def render_view(triangles: np.ndarray, output_path: Path, elev: float, azim: float, title: str) -> None:
    """Render one orthographic mesh view with equal axis scaling."""
    points = triangles.reshape(-1, 3)
    lower = points.min(axis=0)
    upper = points.max(axis=0)
    center = (lower + upper) / 2
    radius = float((upper - lower).max() / 2)

    figure = plt.figure(figsize=(8, 8), constrained_layout=True)
    axis = figure.add_subplot(projection="3d")
    mesh = Poly3DCollection(triangles, facecolor="#8da0ae", edgecolor="none", alpha=1.0)
    axis.add_collection3d(mesh)
    axis.set_xlim(center[0] - radius, center[0] + radius)
    axis.set_ylim(center[1] - radius, center[1] + radius)
    axis.set_zlim(center[2] - radius, center[2] + radius)
    axis.set_proj_type("ortho")
    axis.view_init(elev=elev, azim=azim)
    axis.set(title=title, xlabel="X", ylabel="Y", zlabel="Z")
    figure.savefig(output_path, dpi=180, transparent=False)
    plt.close(figure)


def convert_mesh_to_pngs(mesh_path: Path, output_dir: Path, maximum_facets: int) -> None:
    """Render standard front, side, top, and isometric mesh PNG views."""
    triangles = sample_triangles(load_mesh(mesh_path), maximum_facets)
    output_dir.mkdir(parents=True, exist_ok=True)
    views = [
        (30, 45, "isometric", "Isometric"),
        (0, 0, "front", "Front"),
        (0, 90, "side", "Side"),
        (90, -90, "top", "Top"),
    ]
    for elev, azim, filename, title in views:
        output_path = output_dir / f"{filename}.png"
        render_view(triangles, output_path, elev, azim, title)
        print(f"Saved {output_path}")


if __name__ == "__main__":
    convert_mesh_to_pngs(MESH_PATH, OUTPUT_DIR, MAX_FACETS)
