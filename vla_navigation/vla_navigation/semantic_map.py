"""
VLMaps-inspired semantic map — stores CLIP visual features at spatial grid cells.

As the robot explores, camera CLIP embeddings are accumulated on a 2D grid.
Language queries are matched against stored features via cosine similarity
to find semantic locations ("where is the blue cylinder?").

Reference: Huang et al., "Visual Language Maps for Robot Navigation", ICRA 2023.
"""

import numpy as np
from typing import Optional, Tuple


class SemanticMap:
    """Grid-based semantic feature map (VLMaps-lite)."""

    def __init__(
        self,
        resolution: float = 0.2,
        width: int = 100,
        height: int = 100,
        feature_dim: int = 512,
    ):
        self.resolution = resolution  # m / cell
        self.width = width
        self.height = height
        self.feature_dim = feature_dim

        # Centre of grid in world coordinates
        self.origin_x = -width * resolution / 2.0
        self.origin_y = -height * resolution / 2.0

        self.features = np.zeros((height, width, feature_dim), dtype=np.float32)
        self.counts = np.zeros((height, width), dtype=np.int32)

    # ---- coordinate helpers ----
    def world_to_grid(self, x: float, y: float) -> Tuple[int, int]:
        gx = int((x - self.origin_x) / self.resolution)
        gy = int((y - self.origin_y) / self.resolution)
        return (
            max(0, min(gx, self.width - 1)),
            max(0, min(gy, self.height - 1)),
        )

    def grid_to_world(self, gx: int, gy: int) -> Tuple[float, float]:
        x = gx * self.resolution + self.origin_x + self.resolution / 2.0
        y = gy * self.resolution + self.origin_y + self.resolution / 2.0
        return x, y

    # ---- map operations ----
    def update(self, world_x: float, world_y: float, features: np.ndarray):
        """Add / running-average CLIP features at a world position."""
        gx, gy = self.world_to_grid(world_x, world_y)
        n = self.counts[gy, gx]
        self.features[gy, gx] = (self.features[gy, gx] * n + features) / (n + 1)
        self.counts[gy, gx] = n + 1

    def query(
        self, text_features: np.ndarray, threshold: float = 0.15
    ) -> Optional[Tuple[float, float, float]]:
        """Find the cell most similar to *text_features*.

        Returns ``(x, y, score)`` or ``None`` if nothing exceeds *threshold*.
        """
        mask = self.counts > 0
        if not mask.any():
            return None

        norms = np.linalg.norm(self.features, axis=2, keepdims=True)
        norms = np.maximum(norms, 1e-8)
        normed = self.features / norms

        t_norm = text_features / max(np.linalg.norm(text_features), 1e-8)
        sim = np.dot(normed, t_norm)
        sim[~mask] = -1.0

        idx = np.unravel_index(np.argmax(sim), sim.shape)
        score = float(sim[idx])
        if score < threshold:
            return None

        x, y = self.grid_to_world(idx[1], idx[0])
        return x, y, score

    def mapped_fraction(self) -> float:
        return float((self.counts > 0).sum()) / (self.width * self.height)
