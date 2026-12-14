"""Transparent four-stage HMAX alternative; not the complete PNAS07/CNS model.

S1: locally contrast-normalized, absolute Gabor responses, 4 orientations x 8 sizes.
C1: max across adjacent sizes and local spatial neighborhoods, then subsampling.
S2: Gaussian tuning to L2-normalized C1 patches imprinted from fit images only.
C2: maximum S2 activation over every valid position and all four C1 scale bands.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy import fft, ndimage


class HMAX:
    def __init__(self, config: dict):
        self.config = config
        self.prototypes = {}
        self._kernels = self._make_kernels()
        self._pad = max(config["gabor_sizes"]) // 2
        side = config["image_size"] + 2 * self._pad
        self._fft_side = fft.next_fast_len(side + max(config["gabor_sizes"]) - 1)
        self._spectra = [fft.rfft2(k, s=(self._fft_side, self._fft_side)) for k in self._kernels]

    def _make_kernels(self):
        kernels = []
        for size in self.config["gabor_sizes"]:
            coordinate = np.arange(size, dtype=np.float32) - (size - 1) / 2
            yy, xx = np.meshgrid(coordinate, coordinate, indexing="ij")
            for degrees in self.config["orientations_degrees"]:
                theta = np.deg2rad(degrees)
                x = xx * np.cos(theta) + yy * np.sin(theta)
                y = -xx * np.sin(theta) + yy * np.cos(theta)
                sigma, wavelength = size / 3.0, size / 2.0
                kernel = np.exp(-(x*x + 0.5**2*y*y) / (2*sigma*sigma)) * np.cos(2*np.pi*x/wavelength)
                kernel -= kernel.mean()
                kernel /= max(np.linalg.norm(kernel), 1e-8)
                kernels.append(kernel.astype(np.float32))
        return kernels

    def s1(self, image: np.ndarray) -> list[np.ndarray]:
        image = np.asarray(image, np.float32)
        image_fft = fft.rfft2(np.pad(image, self._pad, mode="reflect"),
                              s=(self._fft_side, self._fft_side))
        maps = []
        n_orientation = len(self.config["orientations_degrees"])
        for scale_index, size in enumerate(self.config["gabor_sizes"]):
            mean = ndimage.uniform_filter(image, size=size, mode="reflect")
            mean_square = ndimage.uniform_filter(image * image, size=size, mode="reflect")
            local_norm = np.sqrt(np.maximum((mean_square - mean * mean) * size**2, 1e-8))
            responses = []
            start = self._pad + (size - 1) // 2
            for orientation in range(n_orientation):
                index = scale_index * n_orientation + orientation
                conv = fft.irfft2(image_fft * self._spectra[index], s=(self._fft_side, self._fft_side))
                conv = conv[start:start+image.shape[0], start:start+image.shape[1]]
                responses.append(np.clip(np.abs(conv) / local_norm, 0, 1))
            maps.append(np.asarray(responses, dtype=np.float32))
        return maps

    def c1(self, image: np.ndarray) -> list[np.ndarray]:
        simple = self.s1(image)
        complex_maps = []
        for band, (pool, stride) in enumerate(zip(self.config["c1_pool_sizes"], self.config["c1_strides"])):
            scales = np.maximum(simple[2*band], simple[2*band+1])
            pooled = ndimage.maximum_filter(scales, size=(1, pool, pool), mode="constant")
            complex_maps.append(np.ascontiguousarray(pooled[:, ::stride, ::stride]))
        return complex_maps

    @staticmethod
    def patches(c1_map: np.ndarray, size: int) -> np.ndarray:
        windows = sliding_window_view(c1_map, (size, size), axis=(1, 2))
        patches = windows.transpose(1, 2, 0, 3, 4).reshape(-1, c1_map.shape[0] * size * size)
        patches = np.array(patches, dtype=np.float32, order="C", copy=True)
        patches /= np.maximum(np.linalg.norm(patches, axis=1, keepdims=True), 1e-8)
        return patches

    def imprint(self, image_rows, load_c1):
        rows = list(image_rows)
        if any(row["split"] != "fit" for row in rows):
            raise ValueError("Prototypes must be learned from the fit split only.")
        rng = np.random.default_rng(self.config["seed"])
        metadata = []
        for size in self.config["patch_sizes"]:
            prototypes = []
            for _ in range(self.config["prototypes_per_size"]):
                row = rows[int(rng.integers(len(rows)))]
                bands = load_c1(row)
                band = int(rng.integers(len(bands)))
                array = bands[band]
                top = int(rng.integers(array.shape[1] - size + 1))
                left = int(rng.integers(array.shape[2] - size + 1))
                patch = array[:, top:top+size, left:left+size].ravel().copy()
                patch /= max(np.linalg.norm(patch), 1e-8)
                prototypes.append(patch)
                metadata.append({"patch_size": size, "stimulus_id": row["stimulus_id"],
                                 "source_split": row["split"], "band": band,
                                 "top": top, "left": left})
            self.prototypes[size] = np.asarray(prototypes, dtype=np.float32)
        return metadata

    def c2(self, bands: list[np.ndarray]) -> np.ndarray:
        output = []
        for size in self.config["patch_sizes"]:
            prototypes = self.prototypes[size]
            min_distance = np.full(len(prototypes), np.inf, np.float32)
            p_norm = np.sum(prototypes**2, axis=1)
            for band in bands:
                patches = self.patches(band, size)
                # This evaluates every local S2 match without storing all S2 maps.
                x_norm = np.sum(patches**2, axis=1)
                distance = x_norm[:, None] + p_norm[None, :] - 2 * (patches @ prototypes.T)
                min_distance = np.minimum(min_distance, np.maximum(distance.min(axis=0), 0))
            output.extend(np.exp(-min_distance / (2 * self.config["rbf_sigma"]**2)))
        return np.asarray(output, dtype=np.float32)

    def save(self, path: Path):
        np.savez_compressed(path, **{f"p{size}": proto for size, proto in self.prototypes.items()})

    def load(self, path: Path):
        with np.load(path, allow_pickle=False) as data:
            self.prototypes = {size: data[f"p{size}"] for size in self.config["patch_sizes"]}

