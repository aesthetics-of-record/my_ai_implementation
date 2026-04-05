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
BATCH_SIZE = 64
LEARNING_RATE = 0.001
EPOCHS = 5

DATA_DIR = "/var/home/cho/Desktop/my_ai_implementation/cnn/data"
MODEL_DIR = "/var/home/cho/Desktop/my_ai_implementation/cnn/model"
MODEL_FILE = "googlenet_cifar10.pth"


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


# 2. 모델 정의 — GoogLeNet (Inception v1) for CIFAR-10
# 원본(Szegedy et al. 2014): 22층, 입력 224×224, auxiliary classifier 2개
# 핵심 아이디어: 서로 다른 크기의 conv를 병렬로 적용 후 채널 방향으로 concat
# CIFAR-10 적용: stem에서 MaxPool 제거, auxiliary classifier 생략
class InceptionModule(nn.Module):
    """Inception 모듈: 4개의 병렬 경로를 채널 방향으로 concat.

    경로 구성:
      branch1: 1×1 conv                              → ch_1x1
      branch2: 1×1 conv(채널 축소) → 3×3 conv        → ch_3x3
      branch3: 1×1 conv(채널 축소) → 5×5 conv        → ch_5x5
      branch4: 3×3 MaxPool        → 1×1 conv         → ch_pool
    출력 채널 = ch_1x1 + ch_3x3 + ch_5x5 + ch_pool
    """

    def __init__(
        self,
        in_ch: int,
        ch_1x1: int,
        ch_3x3_red: int,    # 3×3 conv 앞의 1×1 축소 채널
        ch_3x3: int,
        ch_5x5_red: int,    # 5×5 conv 앞의 1×1 축소 채널
        ch_5x5: int,
        ch_pool: int,       # MaxPool 경로의 1×1 conv 출력 채널
    ) -> None:
        super().__init__()
        self.branch1 = nn.Sequential(
            nn.Conv2d(in_ch, ch_1x1, kernel_size=1),
            nn.BatchNorm2d(ch_1x1),
            nn.ReLU(inplace=True),
        )
        self.branch2 = nn.Sequential(
            nn.Conv2d(in_ch, ch_3x3_red, kernel_size=1),
            nn.BatchNorm2d(ch_3x3_red),
            nn.ReLU(inplace=True),
            nn.Conv2d(ch_3x3_red, ch_3x3, kernel_size=3, padding=1),
            nn.BatchNorm2d(ch_3x3),
            nn.ReLU(inplace=True),
        )
        self.branch3 = nn.Sequential(
            nn.Conv2d(in_ch, ch_5x5_red, kernel_size=1),
            nn.BatchNorm2d(ch_5x5_red),
            nn.ReLU(inplace=True),
            nn.Conv2d(ch_5x5_red, ch_5x5, kernel_size=5, padding=2),
            nn.BatchNorm2d(ch_5x5),
            nn.ReLU(inplace=True),
        )
        self.branch4 = nn.Sequential(
            nn.MaxPool2d(kernel_size=3, stride=1, padding=1),
            nn.Conv2d(in_ch, ch_pool, kernel_size=1),
            nn.BatchNorm2d(ch_pool),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b1 = self.branch1(x)
        b2 = self.branch2(x)
        b3 = self.branch3(x)
        b4 = self.branch4(x)
        return torch.cat([b1, b2, b3, b4], dim=1)   # 채널 방향 concat


class GoogLeNet(nn.Module):
    """CIFAR-10 (32×32) GoogLeNet (Inception v1).

    원본과 동일한 9개의 Inception 모듈, auxiliary classifier 생략:
      stem       → MaxPool              32→16
      Inception 3a, 3b → MaxPool        16→8
      Inception 4a~4e  → MaxPool         8→4
      Inception 5a, 5b → GAP → Linear
    """

    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(                          # 32×32, 3ch → 64ch
            nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),          # 32→16
        )

        # in=64, out=64+128+32+32=256
        self.inception3a = InceptionModule(64,  64,  96, 128, 16,  32,  32)
        # in=256, out=128+192+96+64=480
        self.inception3b = InceptionModule(256, 128, 128, 192, 32,  96,  64)
        self.pool3       = nn.MaxPool2d(kernel_size=2, stride=2)    # 16→8

        # in=480, out=192+208+48+64=512
        self.inception4a = InceptionModule(480, 192,  96, 208, 16,  48,  64)
        # in=512, out=160+224+64+64=512
        self.inception4b = InceptionModule(512, 160, 112, 224, 24,  64,  64)
        # in=512, out=128+256+64+64=512
        self.inception4c = InceptionModule(512, 128, 128, 256, 24,  64,  64)
        # in=512, out=112+288+64+64=528
        self.inception4d = InceptionModule(512, 112, 144, 288, 32,  64,  64)
        # in=528, out=256+320+128+128=832
        self.inception4e = InceptionModule(528, 256, 160, 320, 32, 128, 128)
        self.pool4       = nn.MaxPool2d(kernel_size=2, stride=2)    # 8→4

        # in=832, out=256+320+128+128=832
        self.inception5a = InceptionModule(832, 256, 160, 320, 32, 128, 128)
        # in=832, out=384+384+128+128=1024
        self.inception5b = InceptionModule(832, 384, 192, 384, 48, 128, 128)

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.4),
            nn.Linear(1024, N_CLASSES),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)

        x = self.inception3a(x)
        x = self.inception3b(x)
        x = self.pool3(x)

        x = self.inception4a(x)
        x = self.inception4b(x)
        x = self.inception4c(x)
        x = self.inception4d(x)
        x = self.inception4e(x)
        x = self.pool4(x)

        x = self.inception5a(x)
        x = self.inception5b(x)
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
    model: GoogLeNet,
    device: torch.device,
    learning_rate: float,
    epochs: int,
    train_loader: DataLoader,
) -> GoogLeNet:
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
    model = GoogLeNet().to(DEVICE)
    summary(model, input_size=(BATCH_SIZE, 3, 32, 32), device=DEVICE)

    train_loader = get_cifar10_train_loader(DATA_DIR, BATCH_SIZE)
    test_loader  = get_cifar10_test_loader(DATA_DIR, BATCH_SIZE)

    model = train(model, DEVICE, LEARNING_RATE, EPOCHS, train_loader)
    test_acc = evaluate(model, DEVICE, test_loader)
    print(f"테스트 정확도: {test_acc * 100:.2f}%")
