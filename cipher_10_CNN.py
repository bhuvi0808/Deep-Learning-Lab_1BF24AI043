
# ============================================================
# DEEP LEARNING LAB: CIFAR-10 CLASSIFICATION USING CNN
# Hugging Face Hub, NumPy Convolution, Max-Pooling and CNN
# ============================================================

# INSTALLATION (run separately in Colab if required):
# !pip install -q numpy matplotlib torch torchvision datasets huggingface_hub pillow

import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim

from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from huggingface_hub import HfApi, model_info, dataset_info
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# ============================================================
# 1. HUGGING FACE HUB AND MODEL CARDS
# ============================================================

print("\n========== HUGGING FACE HUB ==========")

try:
    api = HfApi()

    print("\nCIFAR-10-related datasets:")
    for ds in api.list_datasets(search="cifar10", limit=5):
        print(ds.id)

    info = model_info("google/vit-base-patch16-224")
    print("\nModel ID:", info.id)
    print("Model card: https://huggingface.co/" + info.id)

    d_info = dataset_info("uoft-cs/cifar10")
    print("\nDataset ID:", d_info.id)
    print("Dataset card: https://huggingface.co/datasets/" + d_info.id)

except Exception as e:
    print("Hugging Face information unavailable:", e)


# ============================================================
# 2. NUMPY CONVOLUTION
# ============================================================

def convolution2d(image, kernel, stride=1, padding=0):
    image = np.asarray(image, dtype=float)
    kernel = np.asarray(kernel, dtype=float)

    image = np.pad(
        image,
        ((padding, padding), (padding, padding)),
        mode="constant"
    )

    h, w = image.shape
    kh, kw = kernel.shape

    oh = (h - kh) // stride + 1
    ow = (w - kw) // stride + 1

    output = np.zeros((oh, ow))

    for i in range(oh):
        for j in range(ow):
            region = image[
                i * stride:i * stride + kh,
                j * stride:j * stride + kw
            ]
            output[i, j] = np.sum(region * kernel)

    return output


image = np.array([
    [1, 2, 3, 0, 1],
    [4, 5, 6, 1, 2],
    [7, 8, 9, 2, 3],
    [1, 2, 3, 4, 5],
    [4, 5, 6, 7, 8]
])

kernel = np.array([
    [1, 0, -1],
    [1, 0, -1],
    [1, 0, -1]
])

print("\n========== NUMPY CONVOLUTION ==========")
print("Input:\n", image)
print("Kernel:\n", kernel)

conv_output = convolution2d(image, kernel)
print("Convolution output:\n", conv_output)
print("Output shape:", conv_output.shape)


# ============================================================
# 3. NUMPY MAX-POOLING
# ============================================================

def max_pool2d(image, pool_size=2, stride=2):
    image = np.asarray(image)
    h, w = image.shape

    oh = (h - pool_size) // stride + 1
    ow = (w - pool_size) // stride + 1

    output = np.zeros((oh, ow), dtype=image.dtype)

    for i in range(oh):
        for j in range(ow):
            region = image[
                i * stride:i * stride + pool_size,
                j * stride:j * stride + pool_size
            ]
            output[i, j] = np.max(region)

    return output


feature_map = np.array([
    [1, 3, 2, 4],
    [5, 6, 1, 2],
    [7, 2, 8, 9],
    [3, 4, 5, 6]
])

print("\n========== MAX-POOLING ==========")
print("Feature map:\n", feature_map)

pooled = max_pool2d(feature_map, pool_size=2, stride=2)
print("Max-pooling output:\n", pooled)
print("Output shape:", pooled.shape)


# ============================================================
# 4. KERNEL SIZE, STRIDE AND PADDING EXPERIMENT
# ============================================================

print("\n========== KERNEL / STRIDE / PADDING ==========")

test_image = np.arange(1, 26).reshape(5, 5)

experiments = [
    (3, 1, 0),
    (3, 1, 1),
    (3, 2, 0),
    (5, 1, 0)
]

for k, s, p in experiments:
    result = convolution2d(
        test_image,
        np.ones((k, k)),
        stride=s,
        padding=p
    )

    print(
        f"Kernel={k}x{k}, Stride={s}, Padding={p}, "
        f"Output shape={result.shape}"
    )


# ============================================================
# 5. LOAD CIFAR-10 DATASET
# ============================================================

print("\n========== LOADING CIFAR-10 ==========")

transform = transforms.ToTensor()

train_full = datasets.CIFAR10(
    root="./data",
    train=True,
    download=True,
    transform=transform
)

test_full = datasets.CIFAR10(
    root="./data",
    train=False,
    download=True,
    transform=transform
)

# 10,000 training images and 2,000 validation images
train_ds = Subset(train_full, range(10000))
val_ds = Subset(train_full, range(10000, 12000))

# 2,000 separate test images
test_ds = Subset(test_full, range(2000))

classes = train_full.classes

print("Training images:", len(train_ds))
print("Validation images:", len(val_ds))
print("Test images:", len(test_ds))
print("Classes:", classes)


# Display sample images
fig, axes = plt.subplots(2, 5, figsize=(12, 5))

for i, ax in enumerate(axes.flat):
    img, label = train_ds[i]
    ax.imshow(img.permute(1, 2, 0))
    ax.set_title(classes[label])
    ax.axis("off")

plt.suptitle("Sample CIFAR-10 Images")
plt.tight_layout()
plt.show()


# ============================================================
# 6. CREATE DATA LOADERS
# ============================================================

train_loader = DataLoader(
    train_ds, batch_size=64, shuffle=True, num_workers=0
)

val_loader = DataLoader(
    val_ds, batch_size=64, shuffle=False, num_workers=0
)

test_loader = DataLoader(
    test_ds, batch_size=64, shuffle=False, num_workers=0
)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("\nTraining device:", device)


# ============================================================
# 7. BUILD THE CNN MODEL
# ============================================================

class CNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 8 * 8, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


model = CNN().to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

print("\n========== CNN ARCHITECTURE ==========")
print(model)


# ============================================================
# 8. TRAINING AND VALIDATION
# ============================================================

epochs = 5

train_losses = []
val_losses = []
train_accuracies = []
val_accuracies = []


def evaluate(loader):
    model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            total_loss += loss.item() * labels.size(0)
            correct += (
                outputs.argmax(1) == labels
            ).sum().item()
            total += labels.size(0)

    return total_loss / total, 100.0 * correct / total


print("\n========== CNN TRAINING ==========")

for epoch in range(epochs):
    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in train_loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        running_loss += loss.item() * labels.size(0)
        correct += (
            outputs.argmax(1) == labels
        ).sum().item()
        total += labels.size(0)

    train_loss = running_loss / total
    train_acc = 100.0 * correct / total

    val_loss, val_acc = evaluate(val_loader)

    train_losses.append(train_loss)
    val_losses.append(val_loss)
    train_accuracies.append(train_acc)
    val_accuracies.append(val_acc)

    print(
        f"Epoch {epoch + 1}/{epochs} | "
        f"Train Loss: {train_loss:.4f} | "
        f"Train Accuracy: {train_acc:.2f}% | "
        f"Validation Loss: {val_loss:.4f} | "
        f"Validation Accuracy: {val_acc:.2f}%"
    )


# ============================================================
# 9. TEST THE TRAINED MODEL
# ============================================================

test_loss, test_acc = evaluate(test_loader)

print("\n========== TEST RESULTS ==========")
print(f"Test Loss: {test_loss:.4f}")
print(f"Test Accuracy: {test_acc:.2f}%")


# ============================================================
# 10. PLOT LEARNING CURVES
# ============================================================

plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(train_losses, marker="o", label="Training Loss")
plt.plot(val_losses, marker="o", label="Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Learning Curve - Loss")
plt.legend()
plt.grid(True)

plt.subplot(1, 2, 2)
plt.plot(train_accuracies, marker="o", label="Training Accuracy")
plt.plot(val_accuracies, marker="o", label="Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy (%)")
plt.title("Learning Curve - Accuracy")
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()


# ============================================================
# 11. CONFUSION MATRIX
# ============================================================

model.eval()

y_true = []
y_pred = []

with torch.no_grad():
    for images, labels in test_loader:
        outputs = model(images.to(device))
        predictions = outputs.argmax(dim=1).cpu().numpy()

        y_true.extend(labels.numpy())
        y_pred.extend(predictions)

cm = confusion_matrix(y_true, y_pred, labels=range(10))

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=classes
)

fig, ax = plt.subplots(figsize=(10, 8))
disp.plot(
    ax=ax,
    cmap="Blues",
    xticks_rotation=45,
    values_format="d"
)
plt.title("CIFAR-10 Confusion Matrix")
plt.tight_layout()
plt.show()


# ============================================================
# 12. DISPLAY EXAMPLE PREDICTIONS
# ============================================================

images, labels = next(iter(test_loader))
images_device = images.to(device)

model.eval()

with torch.no_grad():
    predictions = model(images_device).argmax(1).cpu()

fig, axes = plt.subplots(2, 5, figsize=(13, 6))

for i, ax in enumerate(axes.flat):
    img = images[i].permute(1, 2, 0).numpy()

    actual = classes[labels[i].item()]
    predicted = classes[predictions[i].item()]

    ax.imshow(img)
    ax.set_title(
        f"Actual: {actual}\nPredicted: {predicted}"
    )
    ax.axis("off")

plt.suptitle("CIFAR-10 Example Predictions")
plt.tight_layout()
plt.show()


# ============================================================
# 13. SAVE THE TRAINED MODEL
# ============================================================

torch.save(model.state_dict(), "cifar10_cnn.pth")

print("\nModel saved as cifar10_cnn.pth")
print("DEEP LEARNING LAB COMPLETED SUCCESSFULLY!")
