from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import lightning as L
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split
from torchinfo import summary


# 하이퍼파라미터
N_CLASSES    = 10
BATCH_SIZE   = 32
LR           = 0.001
EPOCHS       = 10
DATA_DIR     = "/var/home/cho/Desktop/my_ai_implementation/cnn/data"


# ── 모델 정의 (nn.Module, 변경 없음) ─────────────────────────────────────────

class InvertedResidualBlock(nn.Module):
    """Inverted Residual Block: Expand → Depthwise → Project.

    in_ch  : 입력 채널
    out_ch : 출력 채널
    t      : expansion factor (내부 채널 = in_ch × t)
    stride : depthwise conv stride (1 또는 2)
    """

    def __init__(self, in_ch: int, out_ch: int, t: int, stride: int = 1) -> None:
        super().__init__()
        mid_ch = in_ch * t
        self.use_residual = (stride == 1 and in_ch == out_ch)

        layers: list[nn.Module] = []
        if t != 1:
            # Expand: 채널 확장 (첫 번째 IRB는 t=1이라 생략)
            layers += [
                nn.Conv2d(in_ch, mid_ch, kernel_size=1, bias=False),
                nn.BatchNorm2d(mid_ch),
                nn.ReLU6(inplace=True),
            ]
        layers += [
            # Depthwise: groups=mid_ch로 채널별 독립 conv
            nn.Conv2d(mid_ch, mid_ch, kernel_size=3, stride=stride, padding=1, groups=mid_ch, bias=False),
            nn.BatchNorm2d(mid_ch),
            nn.ReLU6(inplace=True),
            # Project: 활성화 없이 채널 축소 (linear bottleneck)
            nn.Conv2d(mid_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
        ]
        self.conv = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_residual:
            return x + self.conv(x)
        return self.conv(x)


def _make_stage(in_ch: int, out_ch: int, t: int, n: int, stride: int) -> nn.Sequential:
    """동일한 출력 채널의 IRB를 n개 쌓은 스테이지. 첫 번째 블록만 stride 적용."""
    layers: list[nn.Module] = [InvertedResidualBlock(in_ch, out_ch, t, stride)]
    for _ in range(1, n):
        layers.append(InvertedResidualBlock(out_ch, out_ch, t, stride=1))
    return nn.Sequential(*layers)


class MobileNetV2(nn.Module):
    """CIFAR-10 (32×32) MobileNetV2.

    논문 Table 2의 설정을 CIFAR-10에 맞게 조정 (stride 2 → 1):
      t | c   | n | s(원본→적용)
      - |  16 | 1 | 1→1
      6 |  24 | 2 | 2→1   (32×32 유지)
      6 |  32 | 3 | 2→2   (16×16)
      6 |  64 | 4 | 2→2   ( 8× 8)
      6 |  96 | 3 | 1→1
      6 | 160 | 3 | 2→1   ( 8× 8 유지)
      6 | 320 | 1 | 1→1
    """

    def __init__(self) -> None:
        super().__init__()
        self.stem   = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
        )
        self.stage1 = _make_stage(32,   16, t=1, n=1, stride=1)
        self.stage2 = _make_stage(16,   24, t=6, n=2, stride=1)
        self.stage3 = _make_stage(24,   32, t=6, n=3, stride=2)
        self.stage4 = _make_stage(32,   64, t=6, n=4, stride=2)
        self.stage5 = _make_stage(64,   96, t=6, n=3, stride=1)
        self.stage6 = _make_stage(96,  160, t=6, n=3, stride=1)
        self.stage7 = _make_stage(160, 320, t=6, n=1, stride=1)
        self.head   = nn.Sequential(
            nn.Conv2d(320, 1280, kernel_size=1, bias=False),
            nn.BatchNorm2d(1280),
            nn.ReLU6(inplace=True),
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.2),
            nn.Linear(1280, N_CLASSES),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x); x = self.stage2(x); x = self.stage3(x)
        x = self.stage4(x); x = self.stage5(x); x = self.stage6(x)
        x = self.stage7(x)
        return self.classifier(self.head(x))


# ── Lightning 래퍼 ────────────────────────────────────────────────────────────
# .to(device), optimizer.zero_grad/backward/step, model.train/eval,
# @torch.no_grad 평가 루프 — 모두 Lightning이 자동 처리

class LitMobileNetV2(L.LightningModule):
    def __init__(self, lr: float = LR) -> None:
        super().__init__()
        self.save_hyperparameters()
        self.model = MobileNetV2()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

    def training_step(self, batch: tuple, batch_idx: int) -> torch.Tensor:
        x, y = batch
        loss = F.cross_entropy(self(x), y)
        self.log("train_loss", loss, prog_bar=True)
        return loss

    def validation_step(self, batch: tuple, batch_idx: int) -> None:
        x, y = batch
        acc = (self(x).argmax(dim=1) == y).float().mean()
        self.log("val_acc", acc, prog_bar=True)

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.hparams.lr)


# ── DataModule ────────────────────────────────────────────────────────────────

class CIFAR10DataModule(L.LightningDataModule):
    _transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    ])

    def __init__(self, data_dir: str = DATA_DIR, batch_size: int = BATCH_SIZE) -> None:
        super().__init__()
        self.data_dir   = data_dir
        self.batch_size = batch_size

    def setup(self, stage: str) -> None:
        self.train_ds = datasets.CIFAR10(self.data_dir, train=True,  download=True, transform=self._transform)
        self.val_ds   = datasets.CIFAR10(self.data_dir, train=False, download=True, transform=self._transform)

    def train_dataloader(self) -> DataLoader:
        return DataLoader(self.train_ds, batch_size=self.batch_size, shuffle=True)

    def val_dataloader(self) -> DataLoader:
        return DataLoader(self.val_ds,   batch_size=self.batch_size)


# ── 실행 ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    summary(MobileNetV2(), input_size=(BATCH_SIZE, 3, 32, 32))

    trainer = L.Trainer(max_epochs=EPOCHS)
    trainer.fit(LitMobileNetV2(), datamodule=CIFAR10DataModule())
