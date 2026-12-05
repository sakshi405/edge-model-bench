"""One small wrapper per inference runtime, all with the same .run(x) API."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch


class Runner:
    name: str = "base"

    def run(self, x: np.ndarray) -> np.ndarray:  # pragma: no cover - interface
        raise NotImplementedError


class TorchRunner(Runner):
    name = "pytorch"

    def __init__(self, model: torch.nn.Module, threads: int):
        torch.set_num_threads(threads)
        self.model = model.eval()

    @torch.inference_mode()
    def run(self, x: np.ndarray) -> np.ndarray:
        return self.model(torch.from_numpy(x)).numpy()


class OnnxRunner(Runner):
    def __init__(self, path: Path, threads: int, name: str = "onnxruntime"):
        import onnxruntime as ort

        self.name = name
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        self.sess = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
        self.input_name = self.sess.get_inputs()[0].name

    def run(self, x: np.ndarray) -> np.ndarray:
        return self.sess.run(None, {self.input_name: x})[0]


class TFLiteRunner(Runner):
    name = "tflite"

    def __init__(self, path: Path, threads: int):
        from ai_edge_litert.interpreter import Interpreter

        self.interp = Interpreter(model_path=str(path), num_threads=threads)
        self.interp.allocate_tensors()
        self.inp = self.interp.get_input_details()[0]["index"]
        self.out = self.interp.get_output_details()[0]["index"]

    def run(self, x: np.ndarray) -> np.ndarray:
        self.interp.set_tensor(self.inp, x)
        self.interp.invoke()
        return self.interp.get_tensor(self.out).copy()
