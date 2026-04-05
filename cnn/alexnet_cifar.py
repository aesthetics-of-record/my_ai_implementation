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
EPOCHS = 5

DATA_DIR = "/var/home/cho/Desktop/my_ai_implementation/cnn/data"
MODEL_DIR = "/var/home/cho/Desktop/my_ai_implementation/cnn/model"
MODEL_FILE = "alexnet_cifar10.pth"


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


# 2. 모델 정의 — AlexNet for CIFAR-10
# 원본(Krizhevsky 2012): 입력 224×224, 11×11 stride=4 Conv + 2개의 대형 FC(4096)
# CIFAR-10 적용: 32×32 이미지에 맞게 첫 Conv stride·kernel 축소, MaxPool 3회, FC 단순화
class AlexNet(nn.Module):
    """CIFAR-10 (32×32) AlexNet.

    원본 5-conv + 3-FC 구조를 소형 이미지에 맞게 조정:
      - Conv1: 11×11 stride=4 → 3×3 stride=1 (공간 정보 보존)
      - MaxPool 3회로 32→16→8→4 축소
      - FC: 4096→4096 → 512 (파라미터 절감, 과적합 방지)
    """

    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            # Conv1: 32×32 → 32×32, 64ch
            nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),              # 32→16

            # Conv2: 16×16 → 16×16, 192ch
            nn.Conv2d(64, 192, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),              # 16→8

            # Conv3: 8×8 → 8×8, 384ch
            nn.Conv2d(192, 384, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),

            # Conv4: 8×8 → 8×8, 256ch
            nn.Conv2d(384, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),

            # Conv5: 8×8 → 8×8, 256ch
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),              # 8→4
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),                   # 256×4×4 = 4096
            nn.Dropout(0.5),
            nn.Linear(256 * 4 * 4, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, N_CLASSES),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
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
    model: AlexNet,
    device: torch.device,
    learning_rate: float,
    epochs: int,
    train_loader: DataLoader,
) -> AlexNet:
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
    model = AlexNet().to(DEVICE)
    summary(model, input_size=(BATCH_SIZE, 3, 32, 32), device=DEVICE)

    train_loader = get_cifar10_train_loader(DATA_DIR, BATCH_SIZE)
    test_loader  = get_cifar10_test_loader(DATA_DIR, BATCH_SIZE)

    model = train(model, DEVICE, LEARNING_RATE, EPOCHS, train_loader)
    test_acc = evaluate(model, DEVICE, test_loader)
    print(f"테스트 정확도: {test_acc * 100:.2f}%")
