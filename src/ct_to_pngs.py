"""Convert every slice in a 3D TIFF stack or NPY volume into a PNG image."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tifffile


# Change these paths when converting a different CT TIFF stack or NPY volume.
VOLUME_PATH = Path(
    "outputs/9x9x9_octet_lattice_orientation/"
    "material_mask.npy"
)
OUTPUT_DIR = Path("pngs/outputs/9x9x9_octet_lattice_orientation")


def load_volume(volume_path: Path) -> np.ndarray:
    """Memory-map a TIFF stack or NPY volume without loading it all at once."""
    suffix = volume_path.suffix.lower()
    if suffix in {".tif", ".tiff"}:
        return tifffile.memmap(volume_path)
    if suffix == ".npy":
        return np.load(volume_path, mmap_mode="r", allow_pickle=False)
    raise ValueError(f"Unsupported file type {suffix!r}; use .tif, .tiff, or .npy")


def convert_volume_to_pngs(volume_path: Path, output_dir: Path) -> None:
    """Write one grayscale PNG for each XY slice in a supported 3D CT volume."""
    volume = load_volume(volume_path)
    if volume.ndim != 3:
        raise ValueError(f"Expected a 3D TIFF stack, found shape {volume.shape}")

    output_dir.mkdir(parents=True, exist_ok=True)
    for slice_index in range(volume.shape[0]):
        output_path = output_dir / f"slice_{slice_index:04d}.png"
        plt.imsave(output_path, volume[slice_index], cmap="gray")
        print(f"Saved {output_path}")


if __name__ == "__main__":
    convert_volume_to_pngs(VOLUME_PATH, OUTPUT_DIR)
