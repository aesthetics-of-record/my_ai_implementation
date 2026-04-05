from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from torchinfo import summary


# 하이퍼파라미터
N_CLASSES = 10

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 32
LEARNING_RATE = 0.001
EPOCHS = 5

DATA_DIR = "/var/home/cho/Desktop/my_ai_implementation/cnn/data"
MODEL_DIR = "/var/home/cho/Desktop/my_ai_implementation/cnn/model"
MODEL_FILE = "densenet121_cifar10.pth"

GROWTH_RATE = 32        # 각 DenseLayer가 추가하는 채널 수 (k)
COMPRESSION  = 0.5      # Transition layer에서 채널 압축 비율 (θ)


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


# 2. 모델 정의 — DenseNet-121 for CIFAR-10
# 원본(Huang et al. 2017): 4개의 Dense Block, 블록당 [6,12,24,16]층, 입력 224×224
# 핵심 아이디어: 각 레이어가 이전 모든 레이어의 출력을 concat → 특징 재사용, 기울기 소실 완화
# CIFAR-10 적용: stem에서 7×7 stride=2 + MaxPool 제거, 3×3 conv stride=1 사용
class DenseLayer(nn.Module):
    """Bottleneck DenseLayer: BN→ReLU→1×1→BN→ReLU→3×3, 출력 k채널.

    in_ch  : 입력 채널 (이전 모든 레이어 concat)
    k      : growth rate — 이 레이어가 새로 추가하는 채널 수
    4×k    : 1×1 conv의 중간 채널 (bottleneck 비율)
    """

    def __init__(self, in_ch: int, k: int) -> None:
        super().__init__()
        mid_ch = 4 * k
        self.layer = nn.Sequential(
            nn.BatchNorm2d(in_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_ch, mid_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(mid_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_ch, k, kernel_size=3, padding=1, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat([x, self.layer(x)], dim=1)    # 채널 방향 concat (dense connection)


class DenseBlock(nn.Module):
    """n_layers개의 DenseLayer를 쌓은 블록.

    입력 채널: in_ch
    출력 채널: in_ch + k × n_layers  (레이어마다 k채널씩 누적)
    """

    def __init__(self, in_ch: int, n_layers: int, k: int) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        for i in range(n_layers):
            layers.append(DenseLayer(in_ch + k * i, k))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class TransitionLayer(nn.Module):
    """Dense Block 사이의 전환 레이어: 채널 압축(θ) + 해상도 절반.

    BN → ReLU → 1×1 conv(채널 × θ) → AvgPool(2×2)
    """

    def __init__(self, in_ch: int, theta: float = 0.5) -> None:
        super().__init__()
        out_ch = int(in_ch * theta)
        self.layer = nn.Sequential(
            nn.BatchNorm2d(in_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
            nn.AvgPool2d(kernel_size=2, stride=2),
        )
        self.out_ch = out_ch

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layer(x)


class DenseNet121(nn.Module):
    """CIFAR-10 (32×32) DenseNet-121.

    블록당 레이어 수: [6, 12, 24, 16]  (총 121층)
    채널 흐름 (k=32, θ=0.5, init=64):
      stem:   64ch,  32×32
      block1: 64+6×32=256ch,  32×32 → transition → 128ch, 16×16
      block2: 128+12×32=512ch, 16×16 → transition → 256ch,  8×8
      block3: 256+24×32=1024ch, 8×8 → transition → 512ch,  4×4
      block4: 512+16×32=1024ch, 4×4 → GAP → Linear
    """

    def __init__(self, k: int = GROWTH_RATE, theta: float = COMPRESSION) -> None:
        super().__init__()
        init_ch = 64
        self.stem = nn.Sequential(                          # 32×32, 3ch → 64ch
            nn.Conv2d(3, init_ch, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(init_ch),
            nn.ReLU(inplace=True),
        )
        # Dense Block 1
        self.block1 = DenseBlock(init_ch, n_layers=6, k=k)             # → 256ch
        ch = init_ch + 6 * k
        self.trans1 = TransitionLayer(ch, theta)                        # → 128ch, 16×16
        ch = self.trans1.out_ch

        # Dense Block 2
        self.block2 = DenseBlock(ch, n_layers=12, k=k)                 # → 512ch
        ch = ch + 12 * k
        self.trans2 = TransitionLayer(ch, theta)                        # → 256ch, 8×8
        ch = self.trans2.out_ch

        # Dense Block 3
        self.block3 = DenseBlock(ch, n_layers=24, k=k)                 # → 1024ch
        ch = ch + 24 * k
        self.trans3 = TransitionLayer(ch, theta)                        # → 512ch, 4×4
        ch = self.trans3.out_ch

        # Dense Block 4
        self.block4 = DenseBlock(ch, n_layers=16, k=k)                 # → 1024ch
        ch = ch + 16 * k

        self.classifier = nn.Sequential(
            nn.BatchNorm2d(ch),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(ch, N_CLASSES),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.trans1(self.block1(x))
        x = self.trans2(self.block2(x))
        x = self.trans3(self.block3(x))
        x = self.block4(x)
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
    model: DenseNet121,
    device: torch.device,
    learning_rate: float,
    epochs: int,
    train_loader: DataLoader,
) -> DenseNet121:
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
    model = DenseNet121().to(DEVICE)
    summary(model, input_size=(BATCH_SIZE, 3, 32, 32), device=DEVICE)

    train_loader = get_cifar10_train_loader(DATA_DIR, BATCH_SIZE)
    test_loader  = get_cifar10_test_loader(DATA_DIR, BATCH_SIZE)

    model = train(model, DEVICE, LEARNING_RATE, EPOCHS, train_loader)
    test_acc = evaluate(model, DEVICE, test_loader)
    print(f"테스트 정확도: {test_acc * 100:.2f}%")
