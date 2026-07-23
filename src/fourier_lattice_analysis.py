"""Screen repeated octet-lattice cells in a 3D CT scan with Fourier analysis.

The script deliberately downsamples a CT volume before computing the FFT.  The
provided scans can be several gigabytes, and their full-resolution 3D FFTs
require substantially more memory. The downsampled result is sufficient to
determine the repeating unit-cell pitch; later defect analysis uses local,
full-resolution windows around suspicious cells.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
import tifffile
from matplotlib.patches import Circle, Rectangle
from skimage.draw import circle_perimeter
from skimage.filters import threshold_otsu


def block_mean_downsample(volume: np.ndarray, factor: int) -> np.ndarray:
    """Downsample a 3D volume by averaging non-overlapping cubic blocks."""
    if factor < 1:
        raise ValueError("factor must be at least 1")
    if factor == 1:
        return volume.astype(np.float32, copy=False)

    usable_shape = tuple((size // factor) * factor for size in volume.shape)
    if min(usable_shape) == 0:
        raise ValueError("downsampling factor is larger than a volume dimension")
    cropped = volume[tuple(slice(0, size) for size in usable_shape)]
    reshaped = cropped.reshape(
        usable_shape[0] // factor,
        factor,
        usable_shape[1] // factor,
        factor,
        usable_shape[2] // factor,
        factor,
    )
    return reshaped.mean(axis=(1, 3, 5), dtype=np.float32)


def load_volume(input_path: Path) -> np.ndarray:
    """Open a 3D TIFF stack or NPY CT volume without eagerly loading it all."""
    suffix = input_path.suffix.lower()
    if suffix in {".tif", ".tiff"}:
        return tifffile.memmap(input_path)
    if suffix == ".npy":
        return np.load(input_path, mmap_mode="r", allow_pickle=False)
    raise ValueError(f"Unsupported input type {suffix!r}; use a .tif, .tiff, or .npy CT volume")


def radial_power_profile(power: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return mean power at each integer radial frequency from the FFT center."""
    center = np.asarray([(size - 1) / 2 for size in power.shape])
    coordinates = np.ogrid[tuple(slice(0, size) for size in power.shape)]
    radius = np.sqrt(sum((coordinate - midpoint) ** 2 for coordinate, midpoint in zip(coordinates, center)))
    radius_bin = radius.astype(np.int32)
    sums = np.bincount(radius_bin.ravel(), weights=power.ravel())
    counts = np.bincount(radius_bin.ravel())
    return np.arange(len(sums)), sums / np.maximum(counts, 1)


def estimate_pitch(
    power: np.ndarray, expected_cells_per_axis: int | None = None
) -> tuple[float, int, np.ndarray, np.ndarray]:
    """Estimate the dominant lattice period, in downsampled voxels.

    Finite CT crops have a strong low-frequency envelope caused by the outer
    shape of the specimen.  For a scan with a known number of repeated cells,
    constrain the spectral search around that count instead of mistaking the
    specimen envelope (often bins 1--3) for a unit-cell period.
    """
    radii, profile = radial_power_profile(power)
    max_radius = min(power.shape) // 4
    valid = (radii >= 2) & (radii <= max_radius)
    candidate_radii = radii[valid]
    candidate_power = profile[valid]

    # Prefer the first substantial local maximum: it is normally the fundamental
    # cell period, while later strong peaks are harmonics from individual struts.
    maxima = np.zeros_like(candidate_power, dtype=bool)
    maxima[1:-1] = (
        (candidate_power[1:-1] > candidate_power[:-2])
        & (candidate_power[1:-1] >= candidate_power[2:])
    )
    if expected_cells_per_axis is not None:
        if expected_cells_per_axis < 1:
            raise ValueError("expected_cells_per_axis must be at least 1")
        lower = max(2, int(np.floor(expected_cells_per_axis * 0.6)))
        upper = int(np.ceil(expected_cells_per_axis * 1.4))
        expected_range = (candidate_radii >= lower) & (candidate_radii <= upper)
        if not np.any(expected_range):
            raise ValueError("expected cell count is outside the available frequency range")
        # With a known 8x8x8 or 9x9x9 design, the fundamental frequency is the
        # cell count itself.  The radial spectrum still validates the pattern,
        # but choosing a neighbouring local maximum (for example 7 instead of
        # 8) would make every proposed cell too large.
        peak_radius = int(expected_cells_per_axis)
    else:
        strong = maxima & (candidate_power >= 0.25 * candidate_power.max())
        if np.any(strong):
            peak_radius = int(candidate_radii[np.flatnonzero(strong)[0]])
        else:
            peak_radius = int(candidate_radii[np.argmax(candidate_power)])

    pitch = float(np.mean(power.shape) / peak_radius)
    return pitch, peak_radius, radii, profile


def save_spectrum_figure(log_power: np.ndarray, output_path: Path) -> None:
    """Save orthogonal central slices through a centered 3D power spectrum."""
    midpoint = tuple(size // 2 for size in log_power.shape)
    slices = [
        (log_power[midpoint[0], :, :], "XY spectrum (central Z slice)"),
        (log_power[:, midpoint[1], :], "XZ spectrum (central Y slice)"),
        (log_power[:, :, midpoint[2]], "YZ spectrum (central X slice)"),
    ]
    figure, axes = plt.subplots(1, 3, figsize=(15, 5), constrained_layout=True)
    for axis, (image, title) in zip(axes, slices):
        displayed = axis.imshow(image, cmap="magma", origin="lower")
        axis.set_title(title)
        axis.set_xlabel("frequency bin")
        axis.set_ylabel("frequency bin")
        figure.colorbar(displayed, ax=axis, label="log(1 + power)")
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def build_cell_grid(
    volume_shape: Sequence[int], pitch_voxels: float, overlap_fraction: float, crop_to_full_cells: bool
) -> tuple[np.ndarray, list[dict[str, object]], list[list[int]]]:
    """Construct a centered grid of nominal cells and overlap-expanded boxes.

    The nominal cells tile the estimated lattice region.  Their expanded boxes
    add a margin on every side so that boundary struts are included in both
    neighbouring cells during later local analysis.
    """
    if not 0 <= overlap_fraction < 0.5:
        raise ValueError("overlap_fraction must be in the range [0, 0.5)")
    shape = np.asarray(volume_shape, dtype=int)
    counts = np.maximum(1, np.rint(shape / pitch_voxels).astype(int))
    covered = counts * pitch_voxels
    origin = (shape - covered) / 2.0
    overlap = int(round(pitch_voxels * overlap_fraction))
    candidate_cells: list[dict[str, object]] = []

    for z in range(counts[0]):
        for y in range(counts[1]):
            for x in range(counts[2]):
                index = np.array([z, y, x])
                nominal_start = np.rint(origin + index * pitch_voxels).astype(int)
                nominal_end = np.rint(origin + (index + 1) * pitch_voxels).astype(int)
                is_complete = bool(np.all(nominal_start >= 0) and np.all(nominal_end <= shape))
                core_start = np.clip(nominal_start, 0, shape)
                core_end = np.clip(nominal_end, 0, shape)
                expanded_start = np.clip(core_start - overlap, 0, shape)
                expanded_end = np.clip(core_end + overlap, 0, shape)
                candidate_cells.append(
                    {
                        "index_zyx": [int(z), int(y), int(x)],
                        "is_complete": is_complete,
                        "core_bounds_zyx": [[int(a), int(b)] for a, b in zip(core_start, core_end)],
                        "expanded_bounds_zyx": [
                            [int(a), int(b)] for a, b in zip(expanded_start, expanded_end)
                        ],
                    }
                )
    cells = [cell for cell in candidate_cells if cell["is_complete"]] if crop_to_full_cells else candidate_cells
    if not cells:
        raise ValueError("No complete unit cells fit inside the scan with the current pitch estimate")

    if crop_to_full_cells:
        starts = np.asarray([[axis[0] for axis in cell["core_bounds_zyx"]] for cell in cells])
        ends = np.asarray([[axis[1] for axis in cell["core_bounds_zyx"]] for cell in cells])
        roi_bounds = [[int(starts[:, axis].min()), int(ends[:, axis].max())] for axis in range(3)]
    else:
        roi_bounds = [[0, int(size)] for size in shape]
    return origin, cells, roi_bounds


def save_grid_samples(
    volume: np.ndarray,
    pitch_voxels: float,
    origin: np.ndarray,
    overlap_voxels: int,
    roi_bounds: Sequence[Sequence[int]],
    cells: Sequence[dict[str, object]],
    output_path: Path,
) -> None:
    """Save representative axial CT slices with the proposed cell grid overlaid."""
    shape = np.asarray(volume.shape)
    # Select the centers of an early, middle, and late nominal Z cell.
    available_z_cells = sorted({int(cell["index_zyx"][0]) for cell in cells})
    selected_z_cells = [available_z_cells[0], available_z_cells[len(available_z_cells) // 2], available_z_cells[-1]]
    selected_z_cells = sorted(set(selected_z_cells))
    figure, axes = plt.subplots(1, len(selected_z_cells), figsize=(5 * len(selected_z_cells), 5), constrained_layout=True)
    if len(selected_z_cells) == 1:
        axes = [axes]
    display_min, display_max = np.percentile(volume[::4, ::4, ::4], [1, 99])

    for axis, z_cell in zip(axes, selected_z_cells):
        z_start = origin[0] + z_cell * pitch_voxels
        z_end = z_start + pitch_voxels
        z_slice = int(np.clip(round((z_start + z_end) / 2), 0, shape[0] - 1))
        axis.imshow(volume[z_slice], cmap="gray", origin="lower", vmin=display_min, vmax=display_max)
        for coordinate in (1, 2):
            lower_bound, upper_bound = roi_bounds[coordinate]
            start_index = int(np.ceil((lower_bound - origin[coordinate]) / pitch_voxels))
            end_index = int(np.floor((upper_bound - origin[coordinate]) / pitch_voxels))
            for boundary in origin[coordinate] + np.arange(start_index, end_index + 1) * pitch_voxels:
                if coordinate == 1:
                    axis.axhline(boundary, color="lime", linewidth=0.8)
                else:
                    axis.axvline(boundary, color="lime", linewidth=0.8)

        # The orange rectangle demonstrates the extra extraction margin for the
        # central XY cell on this Z plane.
        y_cell = sorted({int(cell["index_zyx"][1]) for cell in cells})
        x_cell = sorted({int(cell["index_zyx"][2]) for cell in cells})
        y_cell = y_cell[len(y_cell) // 2]
        x_cell = x_cell[len(x_cell) // 2]
        y_start = origin[1] + y_cell * pitch_voxels - overlap_voxels
        x_start = origin[2] + x_cell * pitch_voxels - overlap_voxels
        rectangle = Rectangle(
            (x_start, y_start),
            pitch_voxels + 2 * overlap_voxels,
            pitch_voxels + 2 * overlap_voxels,
            fill=False,
            edgecolor="orange",
            linewidth=2,
        )
        axis.add_patch(rectangle)
        axis.set_title(f"Z cell {z_cell}; slice {z_slice}")
        axis.set_xlabel("X voxel")
        axis.set_ylabel("Y voxel")
        axis.set_xlim(roi_bounds[2])
        axis.set_ylim(roi_bounds[1])
    figure.suptitle("Interior analysis region. Green: complete cell boundaries; orange: overlap-expanded cell")
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def cell_feature_vector(binary_volume: np.ndarray, cell: dict[str, object], downsample: int) -> np.ndarray:
    """Return geometry and normalized local-Fourier features for one nominal cell."""
    bounds = cell["core_bounds_zyx"]
    starts = [int(axis[0]) // downsample for axis in bounds]
    ends = [int(axis[1]) // downsample for axis in bounds]
    crop = binary_volume[tuple(slice(start, end) for start, end in zip(starts, ends))]
    if min(crop.shape) < 8:
        raise ValueError(f"Cell {cell['index_zyx']} is too small after downsampling: {crop.shape}")

    centered = crop.astype(np.float32) - float(crop.mean())
    power = np.abs(np.fft.fftn(centered)) ** 2
    # Fourier-band energy captures pattern changes but is normalized so that
    # variation in overall CT brightness or material amount is not dominant.
    coordinates = np.ogrid[tuple(slice(0, size) for size in crop.shape)]
    radius = np.sqrt(
        sum(((coordinate - size // 2) / (size / 2)) ** 2 for coordinate, size in zip(coordinates, crop.shape))
    )
    power = np.fft.fftshift(power)
    total_non_dc_power = float(power[radius >= 0.04].sum()) + 1e-12
    bands = ((0.04, 0.20), (0.20, 0.40), (0.40, 0.70))
    band_energy = [
        float(power[(radius >= lower) & (radius < upper)].sum() / total_non_dc_power)
        for lower, upper in bands
    ]
    return np.asarray([float(crop.mean()), *band_energy], dtype=float)


def build_local_references(
    binary_volume: np.ndarray,
    cells: Sequence[dict[str, object]],
    downsample: int,
    neighbourhood_radius: int,
    minimum_relative_solid_fraction: float,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Score every cell against a robust reference made from nearby cells only."""
    if neighbourhood_radius < 1:
        raise ValueError("neighbourhood_radius must be at least 1")
    if not 0 < minimum_relative_solid_fraction < 1:
        raise ValueError("minimum_relative_solid_fraction must be in the range (0, 1)")
    features = np.vstack([cell_feature_vector(binary_volume, cell, downsample) for cell in cells])
    indices = np.asarray([cell["index_zyx"] for cell in cells], dtype=int)
    nonzero_solid_fraction = features[features[:, 0] > 0, 0]
    if len(nonzero_solid_fraction) == 0:
        raise ValueError("No cells contain segmented material; check the threshold and grid alignment")
    reference_solid_fraction = float(np.median(nonzero_solid_fraction))
    minimum_solid_fraction = reference_solid_fraction * minimum_relative_solid_fraction
    valid = features[:, 0] >= minimum_solid_fraction
    excluded = [
        {
            "index_zyx": [int(value) for value in indices[position]],
            "solid_fraction": float(features[position, 0]),
            "reason": "below_minimum_relative_solid_fraction",
        }
        for position in np.flatnonzero(~valid)
    ]
    valid_features = features[valid]
    valid_indices = indices[valid]
    valid_cells = [cell for cell, keep in zip(cells, valid) if keep]
    records: list[dict[str, object]] = []

    for position, (cell, feature) in enumerate(zip(valid_cells, valid_features)):
        neighbour_mask = np.max(np.abs(valid_indices - valid_indices[position]), axis=1) <= neighbourhood_radius
        neighbour_mask[position] = False
        neighbours = valid_features[neighbour_mask]
        if len(neighbours) < 3:
            # Only expected for unusually small grids; fall back to all other cells.
            neighbours = np.delete(valid_features, position, axis=0)
        reference_median = np.median(neighbours, axis=0)
        mad = np.median(np.abs(neighbours - reference_median), axis=0)
        # The small relative floor prevents a zero-MAD feature from producing an
        # infinite score due only to voxel rounding.
        scale = np.maximum(1.4826 * mad, 0.02 * np.maximum(np.abs(reference_median), 1e-3))
        z_scores = (feature - reference_median) / scale
        score = float(np.sqrt(np.mean(z_scores**2)))
        fourier_score = float(np.sqrt(np.mean(z_scores[1:] ** 2)))
        records.append(
            {
                "index_zyx": [int(value) for value in cell["index_zyx"]],
                "feature_names": ["solid_fraction", "fourier_low", "fourier_mid", "fourier_high"],
                "features": [float(value) for value in feature],
                "local_neighbour_count": int(len(neighbours)),
                "local_reference_median": [float(value) for value in reference_median],
                "local_reference_scale": [float(value) for value in scale],
                "anomaly_score": score,
                "fourier_anomaly_score": fourier_score,
            }
        )
    return records, excluded


def save_score_slices(
    records: Sequence[dict[str, object]], output_path: Path, score_key: str, title: str
) -> None:
    """Save a selected score as heatmaps for representative grid layers."""
    z_values = sorted({record["index_zyx"][0] for record in records})
    selected_z = sorted({z_values[0], z_values[len(z_values) // 2], z_values[-1]})
    y_values = sorted({record["index_zyx"][1] for record in records})
    x_values = sorted({record["index_zyx"][2] for record in records})
    y_lookup = {value: position for position, value in enumerate(y_values)}
    x_lookup = {value: position for position, value in enumerate(x_values)}
    score_limit = max(float(record[score_key]) for record in records)

    figure, axes = plt.subplots(1, len(selected_z), figsize=(5 * len(selected_z), 4.5), constrained_layout=True)
    if len(selected_z) == 1:
        axes = [axes]
    for axis, z_value in zip(axes, selected_z):
        image = np.full((len(y_values), len(x_values)), np.nan)
        for record in records:
            z, y, x = record["index_zyx"]
            if z == z_value:
                image[y_lookup[y], x_lookup[x]] = float(record[score_key])
        shown = axis.imshow(image, origin="lower", cmap="magma", vmin=0, vmax=score_limit)
        axis.set(title=f"{title}, Z cell {z_value}", xlabel="X cell", ylabel="Y cell")
        axis.set_xticks(range(len(x_values)), x_values)
        axis.set_yticks(range(len(y_values)), y_values)
        for y, x in np.argwhere(~np.isnan(image)):
            axis.text(x, y, f"{image[y, x]:.1f}", ha="center", va="center", color="white", fontsize=7)
        figure.colorbar(shown, ax=axis, label=score_key.replace("_", " "))
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def adaptive_fourier_threshold(records: Sequence[dict[str, object]], mad_multiplier: float) -> tuple[float, float, float]:
    """Choose a scan-specific screening cutoff from robust score statistics."""
    if mad_multiplier <= 0:
        raise ValueError("mad_multiplier must be positive")
    scores = np.asarray([float(record["fourier_anomaly_score"]) for record in records])
    median = float(np.median(scores))
    robust_sigma = float(1.4826 * np.median(np.abs(scores - median)))
    # Scores are not perfectly Gaussian, but this provides a transparent,
    # repeatable starting cutoff that follows the normal score spread.
    return median + mad_multiplier * robust_sigma, median, robust_sigma


def save_anomaly_cell_samples(
    volume: np.ndarray,
    cells: Sequence[dict[str, object]],
    records: Sequence[dict[str, object]],
    output_path: Path,
    maximum_cells: int = 12,
) -> None:
    """Save central CT-slice crops for the highest-scoring suspicious cells."""
    cells_by_index = {tuple(cell["index_zyx"]): cell for cell in cells}
    selected = sorted(
        (record for record in records if record["is_fourier_suspicious"]),
        key=lambda record: float(record["fourier_anomaly_score"]),
        reverse=True,
    )[:maximum_cells]
    if not selected:
        figure, axis = plt.subplots(figsize=(7, 2.5), constrained_layout=True)
        axis.text(0.5, 0.5, "No cells exceeded the Fourier screening threshold.", ha="center", va="center")
        axis.axis("off")
        figure.savefig(output_path, dpi=180)
        plt.close(figure)
        return

    columns = min(4, len(selected))
    rows = int(np.ceil(len(selected) / columns))
    figure, axes = plt.subplots(rows, columns, figsize=(4 * columns, 4 * rows), constrained_layout=True)
    axes = np.atleast_1d(axes).ravel()
    display_min, display_max = np.percentile(volume[::4, ::4, ::4], [1, 99])

    for axis, record in zip(axes, selected):
        cell = cells_by_index[tuple(record["index_zyx"])]
        expanded = cell["expanded_bounds_zyx"]
        core = cell["core_bounds_zyx"]
        z_slice = int((core[0][0] + core[0][1]) // 2)
        y_start, y_end = expanded[1]
        x_start, x_end = expanded[2]
        crop = volume[z_slice, y_start:y_end, x_start:x_end]
        axis.imshow(crop, cmap="gray", origin="lower", vmin=display_min, vmax=display_max)
        rectangle = Rectangle(
            (core[2][0] - x_start, core[1][0] - y_start),
            core[2][1] - core[2][0],
            core[1][1] - core[1][0],
            fill=False,
            edgecolor="lime",
            linewidth=1.5,
        )
        axis.add_patch(rectangle)
        z, y, x = record["index_zyx"]
        axis.set_title(f"Cell ({z}, {y}, {x})\nFourier score {record['fourier_anomaly_score']:.2f}")
        axis.set_xticks([])
        axis.set_yticks([])
    for axis in axes[len(selected) :]:
        axis.axis("off")
    figure.suptitle("Fourier-suspicious cells. Green: nominal cell; surrounding image: overlap margin")
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def save_ct_suspicious_overlays(
    volume: np.ndarray,
    cells: Sequence[dict[str, object]],
    records: Sequence[dict[str, object]],
    roi_bounds: Sequence[Sequence[int]],
    output_dir: Path,
) -> list[str]:
    """Save one axial CT overlay for each lattice layer containing a suspicious cell."""
    output_dir.mkdir(parents=True, exist_ok=True)
    cells_by_index = {tuple(cell["index_zyx"]): cell for cell in cells}
    suspicious = [record for record in records if record["is_fourier_suspicious"]]
    grouped: dict[int, list[dict[str, object]]] = {}
    for record in suspicious:
        grouped.setdefault(int(record["index_zyx"][0]), []).append(record)

    saved_paths: list[str] = []
    display_min, display_max = np.percentile(volume[::4, ::4, ::4], [1, 99])
    for z_cell, layer_records in sorted(grouped.items()):
        layer_cell = cells_by_index[tuple(layer_records[0]["index_zyx"])]
        z_bounds = layer_cell["core_bounds_zyx"][0]
        z_slice = int((z_bounds[0] + z_bounds[1]) // 2)
        figure, axis = plt.subplots(figsize=(7, 7), constrained_layout=True)
        axis.imshow(volume[z_slice], cmap="gray", origin="lower", vmin=display_min, vmax=display_max)
        for record in layer_records:
            cell = cells_by_index[tuple(record["index_zyx"])]
            y_bounds = cell["core_bounds_zyx"][1]
            x_bounds = cell["core_bounds_zyx"][2]
            center_x = (x_bounds[0] + x_bounds[1]) / 2
            center_y = (y_bounds[0] + y_bounds[1]) / 2
            radius = 0.45 * min(x_bounds[1] - x_bounds[0], y_bounds[1] - y_bounds[0])
            axis.add_patch(Circle((center_x, center_y), radius, fill=False, edgecolor="red", linewidth=2.2))
            z, y, x = record["index_zyx"]
            axis.text(
                center_x,
                center_y,
                f"({z},{y},{x})\n{record['fourier_anomaly_score']:.1f}",
                color="red",
                fontsize=8,
                ha="center",
                va="center",
                bbox={"facecolor": "black", "alpha": 0.55, "edgecolor": "none", "pad": 1.5},
            )
        axis.set_xlim(roi_bounds[2])
        axis.set_ylim(roi_bounds[1])
        axis.set(title=f"CT slice {z_slice}: Fourier-suspicious cells in Z layer {z_cell}", xlabel="X voxel", ylabel="Y voxel")
        output_path = output_dir / f"ct_suspicious_z_cell_{z_cell:02d}.png"
        figure.savefig(output_path, dpi=180)
        plt.close(figure)
        saved_paths.append(str(output_path))
    return saved_paths


def save_suspicious_cell_slice_stacks(
    volume: np.ndarray,
    cells: Sequence[dict[str, object]],
    records: Sequence[dict[str, object]],
    output_dir: Path,
    maximum_cells: int | None = None,
) -> list[dict[str, object]]:
    """Export every acquired XY slice spanning each suspicious cell's expanded box."""
    output_dir.mkdir(parents=True, exist_ok=True)
    cells_by_index = {tuple(cell["index_zyx"]): cell for cell in cells}
    suspicious = sorted(
        (record for record in records if record["is_fourier_suspicious"]),
        key=lambda record: float(record["fourier_anomaly_score"]),
        reverse=True,
    )
    if maximum_cells is not None and maximum_cells > 0:
        suspicious = suspicious[:maximum_cells]

    display_min, display_max = np.percentile(volume[::4, ::4, ::4], [1, 99])
    manifests: list[dict[str, object]] = []
    for record in suspicious:
        index = tuple(record["index_zyx"])
        cell = cells_by_index[index]
        expanded = cell["expanded_bounds_zyx"]
        z_start, z_end = expanded[0]
        y_start, y_end = expanded[1]
        x_start, x_end = expanded[2]
        cell_dir = output_dir / f"cell_z{index[0]:02d}_y{index[1]:02d}_x{index[2]:02d}"
        cell_dir.mkdir(parents=True, exist_ok=True)
        for z_slice in range(z_start, z_end):
            # These are direct crops from the original acquired XY TIFF slices;
            # no synthetic XZ/YZ view is created here.
            crop = volume[z_slice, y_start:y_end, x_start:x_end]
            plt.imsave(
                cell_dir / f"slice_{z_slice:04d}.png",
                crop,
                cmap="gray",
                vmin=display_min,
                vmax=display_max,
            )
        manifests.append(
            {
                "index_zyx": [int(value) for value in index],
                "fourier_anomaly_score": float(record["fourier_anomaly_score"]),
                "core_bounds_zyx": cell["core_bounds_zyx"],
                "expanded_bounds_zyx": expanded,
                "slice_count": z_end - z_start,
                "directory": str(cell_dir),
            }
        )
    return manifests


def write_suspicious_cell_overlay_tiff(
    volume: np.ndarray,
    cells: Sequence[dict[str, object]],
    records: Sequence[dict[str, object]],
    output_path: Path,
) -> int:
    """Write a CT TIFF stack with circles around Fourier-suspicious cell regions.

    The source intensity is retained.  A high-intensity circle is added to every
    Z slice through each suspicious nominal cell, allowing the result to be
    opened directly in a TIFF stack viewer.
    """
    cells_by_index = {tuple(cell["index_zyx"]): cell for cell in cells}
    suspicious = [record for record in records if record["is_fourier_suspicious"]]
    circles_by_z: dict[int, list[tuple[np.ndarray, np.ndarray]]] = {}
    for record in suspicious:
        core = cells_by_index[tuple(record["index_zyx"])]["core_bounds_zyx"]
        center_y = int((core[1][0] + core[1][1]) // 2)
        center_x = int((core[2][0] + core[2][1]) // 2)
        radius = max(3, int(0.42 * min(core[1][1] - core[1][0], core[2][1] - core[2][0])))
        rows, columns = circle_perimeter(center_y, center_x, radius, shape=volume.shape[1:])
        for z_index in range(core[0][0], core[0][1]):
            circles_by_z.setdefault(z_index, []).append((rows, columns))

    if np.issubdtype(volume.dtype, np.integer):
        highlight = np.iinfo(volume.dtype).max
    else:
        highlight = float(np.nanmax(volume))
    with tifffile.TiffWriter(output_path, bigtiff=True) as writer:
        for z_index in range(volume.shape[0]):
            page = np.array(volume[z_index], copy=True)
            for rows, columns in circles_by_z.get(z_index, []):
                page[rows, columns] = highlight
            writer.write(page, photometric="minisblack", contiguous=True)
    return len(suspicious)


def analyze(
    input_path: Path,
    output_dir: Path,
    downsample: int,
    overlap_fraction: float,
    pitch_override: float | None,
    expected_cells_per_axis: int | None,
    crop_to_full_cells: bool,
    local_reference_radius: int,
    manual_fourier_threshold: float | None,
    threshold_mad_multiplier: float,
    write_overlay_tiff: bool,
    minimum_relative_solid_fraction: float,
) -> dict[str, object]:
    """Load CT data, create a mask, and estimate its repeated lattice pitch."""
    output_dir.mkdir(parents=True, exist_ok=True)
    volume = load_volume(input_path)
    if volume.ndim != 3:
        raise ValueError(f"Expected a 3D TIFF volume, received shape {volume.shape}")

    reduced = block_mean_downsample(volume, downsample)
    # Sampled Otsu threshold avoids copying the entire original 1 GB volume.
    threshold = float(threshold_otsu(reduced[::4, ::4, ::4]))
    binary_mask = reduced >= threshold
    mask = binary_mask.astype(np.float32)
    mask -= mask.mean()  # Remove the DC term before the FFT.

    spectrum = np.fft.fftshift(np.fft.fftn(mask))
    power = np.abs(spectrum) ** 2
    del spectrum
    log_power = np.log1p(power)
    pitch_reduced, peak_radius, radii, profile = estimate_pitch(power, expected_cells_per_axis)
    pitch_original = pitch_reduced * downsample
    if pitch_override is not None:
        if pitch_override <= 0:
            raise ValueError("pitch_override must be positive")
        pitch_original = pitch_override

    save_spectrum_figure(log_power, output_dir / "power_spectrum_slices.png")
    figure, axis = plt.subplots(figsize=(8, 4.5), constrained_layout=True)
    axis.plot(radii[1:], np.log1p(profile[1:]), color="tab:blue")
    axis.axvline(peak_radius, color="tab:red", linestyle="--", label=f"peak radius = {peak_radius}")
    axis.set(xlabel="Radial frequency bin", ylabel="log(1 + mean power)", title="Radially averaged 3D power spectrum")
    axis.legend()
    figure.savefig(output_dir / "radial_power_profile.png", dpi=180)
    plt.close(figure)

    origin, cells, roi_bounds = build_cell_grid(
        volume.shape, pitch_original, overlap_fraction, crop_to_full_cells
    )
    overlap_voxels = int(round(pitch_original * overlap_fraction))
    save_grid_samples(
        volume,
        pitch_original,
        origin,
        overlap_voxels,
        roi_bounds,
        cells,
        output_dir / "cell_grid_sample_slices.png",
    )
    grid = {
        "coordinate_order": "zyx",
        "nominal_pitch_voxels": pitch_original,
        "overlap_fraction": overlap_fraction,
        "overlap_voxels": overlap_voxels,
        "origin_zyx": [float(value) for value in origin],
        "crop_to_full_cells": crop_to_full_cells,
        "analysis_roi_bounds_zyx": roi_bounds,
        "analysis_roi_shape_zyx": [int(end - start) for start, end in roi_bounds],
        "cell_count": len(cells),
        "cells": cells,
    }
    (output_dir / "cell_grid.json").write_text(json.dumps(grid, indent=2), encoding="utf-8")

    local_records, excluded_cells = build_local_references(
        binary_mask, cells, downsample, local_reference_radius, minimum_relative_solid_fraction
    )
    adaptive_threshold, score_median, score_robust_sigma = adaptive_fourier_threshold(
        local_records, threshold_mad_multiplier
    )
    fourier_threshold = manual_fourier_threshold if manual_fourier_threshold is not None else adaptive_threshold
    if fourier_threshold <= 0:
        raise ValueError("fourier screen threshold must be positive")
    for record in local_records:
        record["is_anomalous"] = bool(record["anomaly_score"] >= fourier_threshold)
        record["is_fourier_suspicious"] = bool(record["fourier_anomaly_score"] >= fourier_threshold)
    local_summary = {
        "description": "Each cell is compared to the robust median and MAD scale of nearby cells only.",
        "neighbourhood_radius_cells": local_reference_radius,
        "fourier_screen_threshold": fourier_threshold,
        "threshold_method": "manual" if manual_fourier_threshold is not None else "median + multiplier * robust_sigma",
        "score_median": score_median,
        "score_robust_sigma": score_robust_sigma,
        "threshold_mad_multiplier": threshold_mad_multiplier,
        "anomalous_cell_count": sum(record["is_anomalous"] for record in local_records),
        "fourier_suspicious_cell_count": sum(record["is_fourier_suspicious"] for record in local_records),
        "excluded_low_material_cell_count": len(excluded_cells),
        "cells": local_records,
    }
    (output_dir / "local_reference_anomalies.json").write_text(
        json.dumps(local_summary, indent=2), encoding="utf-8"
    )
    save_score_slices(
        local_records,
        output_dir / "local_reference_score_slices.png",
        "anomaly_score",
        "Combined local-reference score",
    )
    fourier_screening = {
        "description": (
            "Fourier-first screening. A cell is suspicious when its normalized local Fourier-band "
            "pattern differs from the robust local reference by at least the configured threshold."
        ),
        "score": "root-mean-square robust z-score of Fourier low/mid/high band energies",
        "threshold": fourier_threshold,
        "threshold_method": local_summary["threshold_method"],
        "score_median": score_median,
        "score_robust_sigma": score_robust_sigma,
        "suspicious_cells": [record for record in local_records if record["is_fourier_suspicious"]],
    }
    (output_dir / "fourier_screening.json").write_text(json.dumps(fourier_screening, indent=2), encoding="utf-8")
    save_score_slices(
        local_records,
        output_dir / "fourier_screening_score_slices.png",
        "fourier_anomaly_score",
        "Fourier screening score",
    )
    save_anomaly_cell_samples(volume, cells, local_records, output_dir / "fourier_suspicious_cells.png")
    overlay_paths = save_ct_suspicious_overlays(
        volume, cells, local_records, roi_bounds, output_dir / "ct_suspicious_overlays"
    )
    (output_dir / "excluded_grid_cells.json").write_text(
        json.dumps(
            {
                "description": "Cells excluded before local-reference screening because they are likely edge/padding cells.",
                "minimum_relative_solid_fraction": minimum_relative_solid_fraction,
                "cells": excluded_cells,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (output_dir / "ct_suspicious_overlays.json").write_text(
        json.dumps({"description": "CT overlays with red circles around Fourier-suspicious cell centers.", "files": overlay_paths}, indent=2),
        encoding="utf-8",
    )
    slice_stack_manifest = save_suspicious_cell_slice_stacks(
        volume, cells, local_records, output_dir / "suspicious_cell_slice_stacks"
    )
    (output_dir / "suspicious_cell_slice_stacks.json").write_text(
        json.dumps(
            {
                "description": (
                    "Each listed directory contains every original XY TIFF slice that intersects the "
                    "overlap-expanded box of one Fourier-suspicious cell."
                ),
                "cells": slice_stack_manifest,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    overlay_cell_count = 0
    if write_overlay_tiff:
        overlay_cell_count = write_suspicious_cell_overlay_tiff(
            volume,
            cells,
            local_records,
            output_dir / "fourier_suspicious_cells_overlay.tif",
        )

    result = {
        "input_file": str(input_path),
        "original_volume_shape_zyx": list(volume.shape),
        "downsample_factor": downsample,
        "fft_volume_shape_zyx": list(mask.shape),
        "otsu_threshold": threshold,
        "foreground_fraction": float(mask.mean() + 0.0),
        "dominant_radial_frequency_bin": peak_radius,
        "expected_cells_per_axis": expected_cells_per_axis,
        "estimated_unit_cell_pitch_voxels": pitch_original,
        "grid_origin_zyx": [float(value) for value in origin],
        "grid_overlap_voxels": overlap_voxels,
        "grid_cell_count": len(cells),
        "analysis_roi_bounds_zyx": roi_bounds,
        "local_reference_radius_cells": local_reference_radius,
        "fourier_screen_threshold": fourier_threshold,
        "local_anomalous_cell_count": local_summary["anomalous_cell_count"],
        "fourier_suspicious_cell_count": local_summary["fourier_suspicious_cell_count"],
        "ct_suspicious_overlay_count": len(overlay_paths),
        "suspicious_cell_slice_stack_count": len(slice_stack_manifest),
        "excluded_low_material_cell_count": len(excluded_cells),
        "overlay_tiff_written": write_overlay_tiff,
        "overlay_tiff_suspicious_cell_count": overlay_cell_count,
        "note": "The grid uses only complete interior cells by default. Use the sample grid overlay to validate pitch and phase before defect analysis.",
    }
    # foreground_fraction needs the binary mask, not the DC-centered FFT input.
    result["foreground_fraction"] = float((reduced >= threshold).mean())
    (output_dir / "periodicity_metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=Path(
            "data/PacificVis Datasets/8x8x8 octet lattice with defects/five_defects_1200_xray_recon.npy"
        ),
        help="Path to a 3D CT TIFF stack or NPY volume.",
    )
    parser.add_argument(
        "--keep-partial-edge-cells",
        action="store_true",
        help="Include partial cells at the specimen edge instead of restricting analysis to the complete interior grid.",
    )
    parser.add_argument(
        "--local-reference-radius",
        type=int,
        default=1,
        help="Chebyshev radius, in cells, for each cell's local normal reference (default: 1).",
    )
    parser.add_argument(
        "--fourier-screen-threshold",
        type=float,
        default=None,
        help="Manual Fourier-screening cutoff. By default, a scan-specific robust threshold is used.",
    )
    parser.add_argument(
        "--threshold-mad-multiplier",
        type=float,
        default=3.0,
        help="Multiplier for adaptive threshold: median + multiplier × robust sigma (default: 3.0).",
    )
    parser.add_argument(
        "--write-suspicious-overlay-tiff",
        action="store_true",
        help="Write a full-size CT TIFF stack with circles around Fourier-suspicious cells.",
    )
    parser.add_argument(
        "--minimum-relative-solid-fraction",
        type=float,
        default=0.25,
        help=(
            "Exclude cells below this fraction of the median non-empty cell material fraction before "
            "screening (default: 0.25)."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/five_defects_8x8x8_fourier"),
        help="Directory for spectra and metrics.",
    )
    parser.add_argument(
        "--downsample",
        type=int,
        default=4,
        help="Block-mean downsampling factor used before the FFT (default: 4).",
    )
    parser.add_argument(
        "--overlap-fraction",
        type=float,
        default=0.10,
        help="Extra margin around each extracted cell as a fraction of its pitch (default: 0.10).",
    )
    parser.add_argument(
        "--pitch-voxels",
        type=float,
        default=None,
        help="Override the Fourier-estimated pitch after visually checking the grid.",
    )
    parser.add_argument(
        "--expected-cells-per-axis",
        type=int,
        default=8,
        help=(
            "Known number of repeated cells along each axis. This suppresses the specimen-boundary "
            "envelope when selecting the Fourier peak (default: 8). Use 0 for unconstrained selection."
        ),
    )
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    metrics = analyze(
        arguments.input,
        arguments.output_dir,
        arguments.downsample,
        arguments.overlap_fraction,
        arguments.pitch_voxels,
        None if arguments.expected_cells_per_axis == 0 else arguments.expected_cells_per_axis,
        not arguments.keep_partial_edge_cells,
        arguments.local_reference_radius,
        arguments.fourier_screen_threshold,
        arguments.threshold_mad_multiplier,
        arguments.write_suspicious_overlay_tiff,
        arguments.minimum_relative_solid_fraction,
    )
    print(json.dumps(metrics, indent=2))
