"""
CLIP model interface for visual grounding and semantic navigation.

Uses HuggingFace transformers CLIP (openai/clip-vit-base-patch32 by default).
Runs on CPU (~1-2s per query) or GPU (~50ms per query).
Model size: ~400MB.
"""

import numpy as np
from typing import List, Tuple


class CLIPInterface:
    """Lightweight CLIP wrapper for navigation-oriented vision-language tasks."""

    def __init__(self, model_name: str = "openai/clip-vit-base-patch32", device: str = "cpu"):
        self.device = device
        self.model_name = model_name
        self._model = None
        self._processor = None

    def _ensure_loaded(self):
        if self._model is not None:
            return
        import torch
        from transformers import CLIPModel, CLIPProcessor

        self._processor = CLIPProcessor.from_pretrained(self.model_name)
        self._model = CLIPModel.from_pretrained(self.model_name).to(self.device).eval()

    # ------------------------------------------------------------------
    def encode_image(self, image) -> np.ndarray:
        """Encode a PIL Image → L2-normalised CLIP feature vector (512-d)."""
        self._ensure_loaded()
        import torch

        inputs = self._processor(images=image, return_tensors="pt").to(self.device)
        with torch.no_grad():
            feat = self._model.get_image_features(**inputs)
        feat = feat / feat.norm(p=2, dim=-1, keepdim=True)
        return feat.cpu().numpy().flatten()

    def encode_text(self, text: str) -> np.ndarray:
        """Encode a text string → L2-normalised CLIP feature vector (512-d)."""
        self._ensure_loaded()
        import torch

        inputs = self._processor(text=[text], return_tensors="pt").to(self.device)
        with torch.no_grad():
            feat = self._model.get_text_features(**inputs)
        feat = feat / feat.norm(p=2, dim=-1, keepdim=True)
        return feat.cpu().numpy().flatten()

    def similarity(self, image, texts: List[str]) -> np.ndarray:
        """Cosine similarity between one image and N text queries → (N,) array."""
        self._ensure_loaded()
        import torch

        inputs = self._processor(
            text=texts, images=image, return_tensors="pt", padding=True
        ).to(self.device)
        with torch.no_grad():
            out = self._model(**inputs)
        return out.logits_per_image.softmax(dim=1).cpu().numpy().flatten()

    # ------------------------------------------------------------------
    def ground_object_in_image(
        self, image, query: str, grid_size: int = 5
    ) -> Tuple[int, int, float]:
        """Patch-level grounding: divide image into grid, find best-matching patch.

        Returns (row, col, cosine_score) of the winning patch.
        """
        from PIL import Image as PILImage

        if not isinstance(image, PILImage.Image):
            image = PILImage.fromarray(image)

        w, h = image.size
        pw, ph = w // grid_size, h // grid_size
        text_feat = self.encode_text(query)

        best_score, best_r, best_c = -1.0, grid_size // 2, grid_size // 2
        for r in range(grid_size):
            for c in range(grid_size):
                patch = image.crop((c * pw, r * ph, (c + 1) * pw, (r + 1) * ph))
                img_feat = self.encode_image(patch)
                score = float(np.dot(text_feat, img_feat))
                if score > best_score:
                    best_score = score
                    best_r, best_c = r, c

        return best_r, best_c, best_score
