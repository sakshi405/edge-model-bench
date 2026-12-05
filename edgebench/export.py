"""Export a PyTorch model to ONNX (FP32 + INT8) and TFLite (FP32)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch


def export_onnx(model: torch.nn.Module, sample: torch.Tensor, path: Path, opset: int = 17) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        (sample,),
        str(path),
        input_names=["input"],
        output_names=["logits"],
        opset_version=opset,
        dynamo=False,  # classic TorchScript exporter: stable for CNNs
    )
    import onnx

    onnx.checker.check_model(str(path))
    return path


class _CalibReader:
    """Feeds calibration batches to ONNX Runtime's static quantizer."""

    def __init__(self, batches: list[np.ndarray]):
        self._it = iter([{"input": b} for b in batches])

    def get_next(self):
        return next(self._it, None)


def quantize_onnx_int8(fp32_path: Path, int8_path: Path, calib: list[np.ndarray]) -> Path:
    """Static INT8 quantization (QDQ format), the same idea NPUs rely on."""
    from onnxruntime.quantization import QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process

    prep = int8_path.with_suffix(".prep.onnx")
    quant_pre_process(str(fp32_path), str(prep))
    quantize_static(
        str(prep),
        str(int8_path),
        _CalibReader(calib),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=True,
    )
    prep.unlink(missing_ok=True)
    return int8_path


def export_tflite(model: torch.nn.Module, sample: torch.Tensor, path: Path) -> Path:
    """PyTorch -> TFLite via Google's litert-torch converter (formerly ai-edge-torch)."""
    import litert_torch

    path.parent.mkdir(parents=True, exist_ok=True)
    edge_model = litert_torch.convert(model, (sample,))
    edge_model.export(str(path))
    return path
