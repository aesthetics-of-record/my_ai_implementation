from __future__ import annotations

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from torchinfo import summary


# 하이퍼파라미터
N_CLASSES = 10

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 32
LEARNING_RATE = 0.001
EPOCHS = 10

DATA_DIR = "/var/home/cho/Desktop/my_ai_implementation/cnn/data"
MODEL_DIR = "/var/home/cho/Desktop/my_ai_implementation/cnn/model"
MODEL_FILE = "mobilenetv2_cifar10.pth"


def cifar10_transform() -> transforms.Compose:
    """CIFAR-10 학습/검증 공통 전처리."""
    return transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(
                (0.4914, 0.4822, 0.4465),
                (0.2470, 0.2435, 0.2616),
            ),
        ]
    )


# 1. 데이터 로드
def get_cifar10_train_loader(data_dir: str, batch_size: int) -> DataLoader:
    """CIFAR-10 학습용 DataLoader."""
    dataset = datasets.CIFAR10(root=data_dir, train=True, download=True, transform=cifar10_transform())
    return DataLoader(dataset, batch_size=batch_size, shuffle=True)


def get_cifar10_test_loader(data_dir: str, batch_size: int) -> DataLoader:
    """CIFAR-10 테스트용 DataLoader."""
    dataset = datasets.CIFAR10(root=data_dir, train=False, download=True, transform=cifar10_transform())
    return DataLoader(dataset, batch_size=batch_size, shuffle=False)


# 2. 모델 정의 — MobileNetV2 for CIFAR-10
# 원본(Sandler et al. 2018): 경량 모바일 모델, 입력 224×224
# 핵심 아이디어: Inverted Residual Block (IRB)
#   - Expand:    1×1 conv로 채널을 t배 확장 (t: expansion factor)
#   - Depthwise: 3×3 depthwise conv (채널 수 유지, 파라미터 절감)
#   - Project:   1×1 conv로 채널 축소 (활성화 함수 없음 — 정보 보존)
#   - Residual:  stride=1이고 in_ch==out_ch일 때만 skip connection
# CIFAR-10 적용: stride=2인 IRB를 stride=1로 변경해 공간 정보 보존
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
    """동일한 출력 채널의 IRB를 n개 쌓은 스테이지.

    첫 번째 블록만 stride 적용, 이후는 stride=1.
    """
    layers: list[nn.Module] = [InvertedResidualBlock(in_ch, out_ch, t, stride)]
    for _ in range(1, n):
        layers.append(InvertedResidualBlock(out_ch, out_ch, t, stride=1))
    return nn.Sequential(*layers)


class MobileNetV2(nn.Module):
    """CIFAR-10 (32×32) MobileNetV2.

    논문 Table 2의 설정을 CIFAR-10에 맞게 조정 (stride 2 → 1):
      t : expansion factor
      c : output channels
      n : block 반복 수
      s : stride (32×32 이미지이므로 원본 stride=2를 1로 변경)

    t | c   | n | s(원본→적용)
    - |  16 | 1 | 1→1
    6 |  24 | 2 | 2→1   (16×16 유지)
    6 |  32 | 3 | 2→2   (16→8)
    6 |  64 | 4 | 2→2   ( 8→4)
    6 |  96 | 3 | 1→1
    6 | 160 | 3 | 2→1   (4×4 유지)
    6 | 320 | 1 | 1→1
    """

    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(                          # 32×32, 3ch → 32ch
            nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
        )
        self.stage1  = _make_stage(32,   16, t=1, n=1, stride=1)   # 32×32, 16ch
        self.stage2  = _make_stage(16,   24, t=6, n=2, stride=1)   # 32×32, 24ch
        self.stage3  = _make_stage(24,   32, t=6, n=3, stride=2)   # 16×16, 32ch
        self.stage4  = _make_stage(32,   64, t=6, n=4, stride=2)   #  8×8,  64ch
        self.stage5  = _make_stage(64,   96, t=6, n=3, stride=1)   #  8×8,  96ch
        self.stage6  = _make_stage(96,  160, t=6, n=3, stride=1)   #  8×8, 160ch
        self.stage7  = _make_stage(160, 320, t=6, n=1, stride=1)   #  8×8, 320ch
        self.head = nn.Sequential(                          # 8×8, 320ch → 1280ch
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
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.stage5(x)
        x = self.stage6(x)
        x = self.stage7(x)
        x = self.head(x)
        return self.classifier(x)


@torch.no_grad()
def evaluate(model: nn.Module, device: torch.device, loader: DataLoader) -> float:
    """테스트 로더에 대한 분류 정확도 (0~1)."""
    model.eval()
    correct = 0
    total = 0
    for data, target in loader:
        data, target = data.to(device), target.to(device)
        pred = model(data).argmax(dim=1)
        correct += (pred == target).sum().item()
        total += target.size(0)
    return correct / total if total > 0 else 0.0


# 3. 학습 루틴
def train(
    model: MobileNetV2,
    device: torch.device,
    learning_rate: float,
    epochs: int,
    train_loader: DataLoader,
) -> MobileNetV2:
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    model.train()
    for epoch in range(epochs):
        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(device), target.to(device)

            optimizer.zero_grad()
            loss = criterion(model(data), target)
            loss.backward()
            optimizer.step()

            if batch_idx % 100 == 99:
                print(
                    f"Epoch [{epoch + 1}/{epochs}], "
                    f"Step [{batch_idx + 1}/{len(train_loader)}], "
                    f"Loss: {loss.item():.4f}"
                )

    print("학습 완료!")
    torch.save(model.state_dict(), MODEL_DIR + "/" + MODEL_FILE)
    return model


if __name__ == "__main__":
    model = MobileNetV2().to(DEVICE)
    summary(model, input_size=(BATCH_SIZE, 3, 32, 32), device=DEVICE)

    train_loader = get_cifar10_train_loader(DATA_DIR, BATCH_SIZE)
    test_loader  = get_cifar10_test_loader(DATA_DIR, BATCH_SIZE)

    model = train(model, DEVICE, LEARNING_RATE, EPOCHS, train_loader)
    test_acc = evaluate(model, DEVICE, test_loader)
    print(f"테스트 정확도: {test_acc * 100:.2f}%")
