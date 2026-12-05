"""Arquitecturas Deep Learning para Exp 2–3 (CNN propia), Exp 4 (EfficientNet) y Exp 5 (AST+LoRA)."""

from __future__ import annotations

import timm
import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    """Bloque convolucional doble con BatchNorm, ReLU, MaxPool y Dropout espacial."""

    def __init__(self, in_ch: int, out_ch: int, dropout: float = 0.0) -> None:
        super().__init__()
        layers: list[nn.Module] = [
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        ]
        if dropout > 0.0:
            layers.append(nn.Dropout2d(p=dropout))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class AudioCNN2D(nn.Module):
    """CNN 2D desde cero sobre espectrogramas Log-Mel (Exp 2 y Exp 3).

    Combina Global Average Pooling (texturas estacionarias) + Global Max Pooling
    (eventos impulsivos breves como golpes y clics) antes del clasificador lineal.
    """

    def __init__(
        self,
        in_chans: int = 1,
        num_classes: int = 50,
        dropout_head: float = 0.35,
    ) -> None:
        super().__init__()
        self.block1 = ConvBlock(in_chans, 32, dropout=0.05)
        self.block2 = ConvBlock(32, 64, dropout=0.10)
        self.block3 = ConvBlock(64, 128, dropout=0.15)
        self.block4 = ConvBlock(128, 256, dropout=0.20)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.head = nn.Sequential(
            nn.Dropout(p=dropout_head),
            nn.Linear(256 * 2, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        feat_avg = self.avg_pool(x).flatten(1)
        feat_max = self.max_pool(x).flatten(1)
        feat = torch.cat([feat_avg, feat_max], dim=1)
        return self.head(feat)


class EfficientNetAudio(nn.Module):
    """Wrapper de Transfer Learning desde ImageNet (EfficientNet-B0) sobre Log-Mel 3 canales."""

    def __init__(
        self,
        model_name: str = "efficientnet_b0",
        num_classes: int = 50,
        pretrained: bool = True,
        freeze_backbone: bool = False,
        drop_rate: float = 0.3,
    ) -> None:
        super().__init__()
        self.freeze_backbone = freeze_backbone
        self.backbone = timm.create_model(
            model_name,
            pretrained=pretrained,
            in_chans=3,
            num_classes=num_classes,
            drop_rate=drop_rate,
        )
        if freeze_backbone:
            for name, param in self.backbone.named_parameters():
                if not name.startswith("classifier"):
                    param.requires_grad = False

    def param_groups(self, lr_backbone: float, lr_head: float, weight_decay: float = 1e-2):
        """Devuelve grupos de parámetros con LR diferenciado (o solo cabeza si está congelado)."""
        if self.freeze_backbone:
            return [
                {
                    "params": [p for p in self.backbone.parameters() if p.requires_grad],
                    "lr": lr_head,
                    "weight_decay": weight_decay,
                }
            ]
        head_params = []
        body_params = []
        for name, param in self.backbone.named_parameters():
            if not param.requires_grad:
                continue
            if name.startswith("classifier"):
                head_params.append(param)
            else:
                body_params.append(param)
        return [
            {"params": body_params, "lr": lr_backbone, "weight_decay": weight_decay},
            {"params": head_params, "lr": lr_head, "weight_decay": weight_decay},
        ]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


def count_parameters(model: nn.Module) -> tuple[int, int]:
    """Devuelve (parámetros entrenables, parámetros totales)."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return int(trainable), int(total)
