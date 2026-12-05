"""Generación de mapas de explicabilidad Grad-CAM sobre espectrogramas Log-Mel."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class SpectrogramGradCAM:
    """Grad-CAM ligero y sin dependencias externas sobre capas Conv2d de modelos espectrales."""

    def __init__(self, model: nn.Module, target_layer: nn.Module) -> None:
        self.model = model
        self.target_layer = target_layer
        self._activations: torch.Tensor | None = None
        self._gradients: torch.Tensor | None = None
        self._fwd_handle = target_layer.register_forward_hook(self._save_activation)
        self._bwd_handle = target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, _module, _inputs, output: torch.Tensor) -> None:
        self._activations = output.detach()

    def _save_gradient(self, _module, _grad_in, grad_out: tuple[torch.Tensor, ...]) -> None:
        self._gradients = grad_out[0].detach()

    def close(self) -> None:
        self._fwd_handle.remove()
        self._bwd_handle.remove()

    def __call__(
        self,
        spec_tensor: torch.Tensor,
        target_class: int | None = None,
    ) -> tuple[np.ndarray, int, float, np.ndarray]:
        """Calcula el mapa Grad-CAM normalizado [0, 1] con forma (F, T).

        Args:
            spec_tensor: Tensor de entrada (1, C, F, T) ya normalizado en el dispositivo del modelo.
            target_class: Índice de clase objetivo; si es None usa la clase predicha (argmax).

        Returns:
            (cam_2d, pred_class, pred_prob, probs_50)
        """
        self.model.eval()
        self.model.zero_grad(set_to_none=True)

        x = spec_tensor.detach().clone().requires_grad_(True)
        logits = self.model(x)
        probs = torch.softmax(logits.float(), dim=1)[0]
        pred_class = int(torch.argmax(probs).item())
        pred_prob = float(probs[pred_class].item())
        cls_idx = pred_class if target_class is None else int(target_class)

        score = logits[0, cls_idx]
        score.backward()

        assert self._activations is not None and self._gradients is not None
        # Pesos globales por canal: promedio espacial de los gradientes
        weights = self._gradients.mean(dim=(2, 3), keepdim=True)  # (1, K, 1, 1)
        cam = F.relu((weights * self._activations).sum(dim=1, keepdim=True))  # (1, 1, h, w)
        cam = F.interpolate(
            cam,
            size=(spec_tensor.shape[2], spec_tensor.shape[3]),
            mode="bilinear",
            align_corners=False,
        )[0, 0]

        cam_np = cam.float().cpu().numpy()
        c_min, c_max = float(cam_np.min()), float(cam_np.max())
        if c_max - c_min > 1e-8:
            cam_np = (cam_np - c_min) / (c_max - c_min)
        else:
            cam_np = np.zeros_like(cam_np)

        return cam_np.astype(np.float32), pred_class, pred_prob, probs.detach().cpu().numpy()
