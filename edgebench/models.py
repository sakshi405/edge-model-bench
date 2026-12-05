"""Model zoo: load a TorchVision classifier by name."""
from __future__ import annotations

import torch
import torchvision.models as tvm

# Small, mobile-friendly classifiers that convert cleanly to ONNX and TFLite.
SUPPORTED = {
    "mobilenet_v3_small": tvm.mobilenet_v3_small,
    "mobilenet_v2": tvm.mobilenet_v2,
    "resnet18": tvm.resnet18,
    "efficientnet_b0": tvm.efficientnet_b0,
}


def load_model(name: str, pretrained: bool = True) -> torch.nn.Module:
    """Return the model in eval mode.

    pretrained=False uses random weights. That is enough for latency and
    parity checks and needs no download, which keeps CI fast and offline.
    """
    if name not in SUPPORTED:
        raise ValueError(f"Unknown model '{name}'. Choose from: {sorted(SUPPORTED)}")
    weights = "DEFAULT" if pretrained else None
    model = SUPPORTED[name](weights=weights)
    return model.eval()


def sample_inputs(batch: int = 1, size: int = 224, n: int = 1, seed: int = 0) -> list[torch.Tensor]:
    """Deterministic ImageNet-normalised random inputs (NCHW, float32)."""
    g = torch.Generator().manual_seed(seed)
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    return [((torch.rand(batch, 3, size, size, generator=g) - mean) / std) for _ in range(n)]
