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
BATCH_SIZE = 64
LEARNING_RATE = 0.001
EPOCHS = 5

DATA_DIR = "/var/home/cho/Desktop/my_ai_implementation/cnn/data"
MODEL_DIR = "/var/home/cho/Desktop/my_ai_implementation/cnn/model"
MODEL_FILE = "vgg16_cifar10.pth"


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


# 2. 모델 정의 — VGG-16 for CIFAR-10
# 원본(Simonyan & Zisserman 2014): 13 conv + 3 FC, 입력 224×224
# 핵심 아이디어: 3×3 conv를 깊게 쌓아 큰 receptive field를 작은 파라미터로 대체
# CIFAR-10 적용: MaxPool 5회 → 32÷2^5 = 1, FC는 512→10으로 단순화
def make_conv_block(in_ch: int, out_ch: int, n_convs: int) -> nn.Sequential:
    """n_convs 개의 3×3 Conv-BN-ReLU를 쌓고 마지막에 MaxPool 추가.

    VGG 원본에는 BN이 없지만, 소형 데이터셋 학습 안정성을 위해 추가.
    """
    layers: list[nn.Module] = []
    for i in range(n_convs):
        layers += [
            nn.Conv2d(in_ch if i == 0 else out_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        ]
    layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
    return nn.Sequential(*layers)


class VGG16(nn.Module):
    """CIFAR-10 (32×32) VGG-16.

    5개의 conv 블록으로 32→1로 줄이고, GAP 대신 Flatten 후 FC 1층만 사용.
      Block1: 2× Conv( 3→ 64) + MaxPool  32→16
      Block2: 2× Conv(64→128) + MaxPool  16→8
      Block3: 3× Conv(128→256) + MaxPool   8→4
      Block4: 3× Conv(256→512) + MaxPool   4→2
      Block5: 3× Conv(512→512) + MaxPool   2→1
    """

    def __init__(self) -> None:
        super().__init__()
        self.block1 = make_conv_block(3,   64,  2)   # 32→16, 64ch
        self.block2 = make_conv_block(64,  128, 2)   # 16→8,  128ch
        self.block3 = make_conv_block(128, 256, 3)   #  8→4,  256ch
        self.block4 = make_conv_block(256, 512, 3)   #  4→2,  512ch
        self.block5 = make_conv_block(512, 512, 3)   #  2→1,  512ch
        self.classifier = nn.Sequential(
            nn.Flatten(),                   # 512×1×1 = 512
            nn.Dropout(0.5),
            nn.Linear(512, N_CLASSES),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.block5(x)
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
    model: VGG16,
    device: torch.device,
    learning_rate: float,
    epochs: int,
    train_loader: DataLoader,
) -> VGG16:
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
    model = VGG16().to(DEVICE)
    summary(model, input_size=(BATCH_SIZE, 3, 32, 32), device=DEVICE)

    train_loader = get_cifar10_train_loader(DATA_DIR, BATCH_SIZE)
    test_loader  = get_cifar10_test_loader(DATA_DIR, BATCH_SIZE)

    model = train(model, DEVICE, LEARNING_RATE, EPOCHS, train_loader)
    test_acc = evaluate(model, DEVICE, test_loader)
    print(f"테스트 정확도: {test_acc * 100:.2f}%")
