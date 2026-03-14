"""
VLA Model Bridges — optional integration with large VLA foundation models.

Each bridge wraps one of the four analysed VLA projects and adapts its
manipulation-oriented action output into navigation-useful signals.

    ┌─────────────┬────────────────┬──────────────────────────────────────┐
    │ Bridge       │ Model          │ GPU requirement                     │
    ├─────────────┼────────────────┼──────────────────────────────────────┤
    │ OpenVLABridge│ openvla-7b     │ ≥16 GB VRAM (bfloat16)             │
    │ CogACTBridge │ CogACT-Base    │ ≥30 GB VRAM (fp32) / 16 GB (bf16) │
    │ OpenPIBridge │ π₀.5 / π₀-FAST│ ≥8 GB VRAM (server mode)           │
    │ OctoBridge   │ octo-base-1.5  │ ≥4 GB (JAX, 93M params)           │
    └─────────────┴────────────────┴──────────────────────────────────────┘

Default navigation uses CLIP only (no GPU required).
These bridges are for advanced users who want richer scene understanding.

Usage in the VLA nav node:
    from vla_navigation.vla_bridge import create_vla_bridge
    bridge = create_vla_bridge("openvla", device="cuda:0")
    bridge.load()
    result = bridge.predict(image, "go to the red chair")
    # result["nav_hint"] → (dx, dy) direction
"""

from abc import ABC, abstractmethod
from typing import Any, Dict

import numpy as np


class VLABridge(ABC):
    """Abstract base for VLA model integration."""

    @abstractmethod
    def load(self):
        """Download / load model weights."""

    @abstractmethod
    def predict(self, image, prompt: str) -> Dict[str, Any]:
        """Run VLA inference.

        Returns
        -------
        dict with keys:
            description : str
            action_vector : np.ndarray  — raw VLA action output
            confidence : float
            nav_hint : tuple[float, float]  — (dx, dy) direction in robot frame
        """


# =====================================================================
# OpenVLA  (openvla/openvla-7b)
# Paper: Kim et al., "OpenVLA", arXiv:2406.09246
# Repo:  https://github.com/openvla/openvla
# =====================================================================
class OpenVLABridge(VLABridge):
    """7B VLA. Outputs 7-DoF manipulation deltas; we read dx,dy as nav hint."""

    def __init__(self, model_id: str = "openvla/openvla-7b", device: str = "cuda:0"):
        self.model_id = model_id
        self.device = device
        self._model = None
        self._proc = None

    def load(self):
        import torch
        from transformers import AutoModelForVision2Seq, AutoProcessor

        self._proc = AutoProcessor.from_pretrained(
            self.model_id, trust_remote_code=True
        )
        self._model = (
            AutoModelForVision2Seq.from_pretrained(
                self.model_id,
                torch_dtype=torch.bfloat16,
                low_cpu_mem_usage=True,
                trust_remote_code=True,
            )
            .to(self.device)
            .eval()
        )

    def predict(self, image, prompt: str) -> Dict[str, Any]:
        import torch
        from PIL import Image as PILImage

        if not isinstance(image, PILImage.Image):
            image = PILImage.fromarray(image)

        full = f"In: What action should the robot take to {prompt}?\nOut:"
        inputs = self._proc(full, image).to(self.device, dtype=torch.bfloat16)
        action = self._model.predict_action(**inputs, do_sample=False)

        return {
            "description": prompt,
            "action_vector": np.array(action),
            "confidence": 0.80,
            "nav_hint": (float(action[0]), float(action[1])),
        }


# =====================================================================
# CogACT  (microsoft/CogACT)
# Paper: Li et al., "CogACT", arXiv:2411.19650
# Repo:  https://github.com/microsoft/CogACT
# =====================================================================
class CogACTBridge(VLABridge):
    """Diffusion-head VLA with action chunking (16-step predictions)."""

    def __init__(self, model_id: str = "CogACT/CogACT-Base", device: str = "cuda:0"):
        self.model_id = model_id
        self.device = device
        self._model = None

    def load(self):
        import torch
        from vla import load_vla  # from CogACT repo

        self._model = load_vla(
            self.model_id,
            load_for_training=False,
            action_model_type="DiT-B",
            future_action_window_size=15,
        )
        self._model.to(self.device).eval()

    def predict(self, image, prompt: str) -> Dict[str, Any]:
        from PIL import Image as PILImage

        if not isinstance(image, PILImage.Image):
            image = PILImage.fromarray(image)

        actions, _ = self._model.predict_action(
            image, prompt, cfg_scale=1.5, use_ddim=True, num_ddim_steps=10
        )
        first = actions[0]

        return {
            "description": prompt,
            "action_vector": np.array(actions),
            "confidence": 0.85,
            "nav_hint": (float(first[0]), float(first[1])),
        }


# =====================================================================
# OpenPI  (Physical-Intelligence π₀ / π₀.₅)
# Paper: Black et al., "π₀", physicalintelligence.company
# Repo:  https://github.com/Physical-Intelligence/openpi
# =====================================================================
class OpenPIBridge(VLABridge):
    """Communicates with a running OpenPI policy server over HTTP."""

    def __init__(self, server_url: str = "http://localhost:8000"):
        self.url = server_url

    def load(self):
        import requests

        try:
            r = requests.get(f"{self.url}/health", timeout=5)
            if r.status_code != 200:
                raise ConnectionError("OpenPI server unhealthy")
        except Exception:
            raise RuntimeError(
                "OpenPI server not reachable. Start with:\n"
                "  uv run scripts/serve_policy.py policy:checkpoint "
                "--policy.config=pi05_droid"
            )

    def predict(self, image, prompt: str) -> Dict[str, Any]:
        import io
        import json
        import requests
        from PIL import Image as PILImage

        if not isinstance(image, PILImage.Image):
            image = PILImage.fromarray(image)

        buf = io.BytesIO()
        image.save(buf, format="PNG")
        buf.seek(0)

        data = {"task_description": prompt}
        files = {
            "images": ("img.png", buf, "image/png"),
            "json": ("data.json", json.dumps(data), "application/json"),
        }
        resp = requests.post(f"{self.url}/api/inference", files=files, timeout=30)
        result = resp.json()
        actions = result.get("actions", [[0.0, 0.0]])

        return {
            "description": prompt,
            "action_vector": np.array(actions),
            "confidence": 0.80,
            "nav_hint": (float(actions[0][0]), float(actions[0][1])),
        }


# =====================================================================
# Octo  (octo-models/octo)
# Paper: Octo Team, "Octo", RSS 2024
# Repo:  https://github.com/octo-models/octo
# =====================================================================
class OctoBridge(VLABridge):
    """Lightweight generalist policy (27–93M params, JAX)."""

    def __init__(
        self, model_id: str = "hf://rail-berkeley/octo-base-1.5", device=None
    ):
        self.model_id = model_id
        self._model = None

    def load(self):
        from octo.model.octo_model import OctoModel

        self._model = OctoModel.load_pretrained(self.model_id)

    def predict(self, image, prompt: str) -> Dict[str, Any]:
        import jax

        obs = {
            "image_primary": np.array(image)[None, None, ...],
            "timestep_pad_mask": np.array([[True]]),
        }
        task = self._model.create_tasks(texts=[prompt])
        action = self._model.sample_actions(
            obs, task, rng=jax.random.PRNGKey(0)
        )
        a = np.array(action[0, 0])

        return {
            "description": prompt,
            "action_vector": a,
            "confidence": 0.75,
            "nav_hint": (float(a[0]), float(a[1])),
        }


# =====================================================================
# Factory
# =====================================================================
VLA_REGISTRY: Dict[str, type] = {
    "openvla": OpenVLABridge,
    "cogact": CogACTBridge,
    "openpi": OpenPIBridge,
    "octo": OctoBridge,
}


def create_vla_bridge(name: str, **kwargs) -> VLABridge:
    """Instantiate a VLA bridge by name.

    >>> bridge = create_vla_bridge("openvla", device="cuda:0")
    >>> bridge.load()
    >>> out = bridge.predict(img, "go to the red cup")
    """
    if name not in VLA_REGISTRY:
        raise ValueError(
            f"Unknown VLA '{name}'. Available: {sorted(VLA_REGISTRY.keys())}"
        )
    return VLA_REGISTRY[name](**kwargs)
