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
EPOCHS = 3

DATA_DIR = "/var/home/cho/Desktop/my_ai_implementation/cnn/data"
MODEL_DIR = "/var/home/cho/Desktop/my_ai_implementation/cnn/model"
MODEL_FILE = "resnet50_cifar10.pth"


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


# 2. 모델 정의 — ResNet-50 for CIFAR-10
# ResNet-34와 달리 Bottleneck 블록 사용: 1×1(축소) → 3×3 → 1×1(확장)
# 출력 채널 = mid_ch × 4  (64→256, 128→512, 256→1024, 512→2048)
class Bottleneck(nn.Module):
    """병목 블록: 1×1 conv(채널 축소) → 3×3 conv → 1×1 conv(채널 확장), 잔차 연결.

    in_ch  : 입력 채널
    mid_ch : 병목(3×3) 채널  — 출력은 mid_ch × 4
    out_ch : 출력 채널  (= mid_ch × 4)
    """

    def __init__(self, in_ch: int, mid_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch,  mid_ch, kernel_size=1, bias=False)
        self.bn1   = nn.BatchNorm2d(mid_ch)
        self.conv2 = nn.Conv2d(mid_ch, mid_ch, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2   = nn.BatchNorm2d(mid_ch)
        self.conv3 = nn.Conv2d(mid_ch, out_ch, kernel_size=1, bias=False)
        self.bn3   = nn.BatchNorm2d(out_ch)

        # 채널/해상도가 달라질 때만 shortcut에 1×1 conv 적용
        if stride == 1 and in_ch == out_ch:
            self.shortcut = nn.Identity()
        else:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = F.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        return F.relu(out + self.shortcut(x))


class ResNet50(nn.Module):
    """CIFAR-10 (32×32) ResNet-50: stem → stage1~4 → GAP → Linear.

    Bottleneck 블록으로 채널이 4배씩 확장: 256 → 512 → 1024 → 2048
    스테이지당 블록 수: [3, 4, 6, 3]
    """

    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(                          # 32×32, 3ch → 64ch
            nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.stage1 = nn.Sequential(                        # 32×32, 256ch  (×3, 첫 블록: 64→256 shortcut)
            Bottleneck(64,   64,  256),
            Bottleneck(256,  64,  256),
            Bottleneck(256,  64,  256),
        )
        self.stage2 = nn.Sequential(                        # 16×16, 512ch  (×4, stride=2 다운샘플)
            Bottleneck(256,  128, 512, stride=2),
            Bottleneck(512,  128, 512),
            Bottleneck(512,  128, 512),
            Bottleneck(512,  128, 512),
        )
        self.stage3 = nn.Sequential(                        # 8×8, 1024ch   (×6, stride=2 다운샘플)
            Bottleneck(512,  256, 1024, stride=2),
            Bottleneck(1024, 256, 1024),
            Bottleneck(1024, 256, 1024),
            Bottleneck(1024, 256, 1024),
            Bottleneck(1024, 256, 1024),
            Bottleneck(1024, 256, 1024),
        )
        self.stage4 = nn.Sequential(                        # 4×4, 2048ch   (×3, stride=2 다운샘플)
            Bottleneck(1024, 512, 2048, stride=2),
            Bottleneck(2048, 512, 2048),
            Bottleneck(2048, 512, 2048),
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(2048, N_CLASSES),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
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
    model: ResNet50,
    device: torch.device,
    learning_rate: float,
    epochs: int,
    train_loader: DataLoader,
) -> ResNet50:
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
    model = ResNet50().to(DEVICE)
    summary(model, input_size=(BATCH_SIZE, 3, 32, 32), device=DEVICE)

    train_loader = get_cifar10_train_loader(DATA_DIR, BATCH_SIZE)
    test_loader  = get_cifar10_test_loader(DATA_DIR, BATCH_SIZE)

    model = train(model, DEVICE, LEARNING_RATE, EPOCHS, train_loader)
    test_acc = evaluate(model, DEVICE, test_loader)
    print(f"테스트 정확도: {test_acc * 100:.2f}%")
