import os
import glob
import random
from typing import List, Tuple

import cv2
import numpy as np
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns


# =========================
#  CONFIG
# =========================

# Path to CelebDF split with 300 real/fake for train and 80 real/fake for val
DATA_ROOT = os.path.join(os.getcwd(), "data/celebdf")

TRAIN_DIR_REAL = os.path.join(DATA_ROOT, "train", "real")
TRAIN_DIR_FAKE = os.path.join(DATA_ROOT, "train", "fake")
TEST_DIR_REAL  = os.path.join(DATA_ROOT, "val", "real")
TEST_DIR_FAKE  = os.path.join(DATA_ROOT, "val", "fake")

SEQ_LEN = 15           # Reduced from 20 to prevent overfitting
BATCH_SIZE = 16        # Increased from 8 for better stability
NUM_EPOCHS = 30
LEARNING_RATE = 5e-5
NUM_CLASSES = 2
IMG_SIZE = 112

# Device: prefer Apple MPS, then CUDA, then CPU
if torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
elif torch.cuda.is_available():
    DEVICE = torch.device("cuda")
else:
    DEVICE = torch.device("cpu")

print(f"Using device: {DEVICE}")
print("Train real dir :", TRAIN_DIR_REAL)
print("Train fake dir :", TRAIN_DIR_FAKE)
print("Val   real dir :", TEST_DIR_REAL)
print("Val   fake dir :", TEST_DIR_FAKE)


# =========================
#  VIDEO DATASET
# =========================

def list_videos(real_dir: str, fake_dir: str) -> Tuple[List[str], List[int]]:
    """Return list of video paths and labels (0 = fake, 1 = real)."""
    real_paths = sorted(glob.glob(os.path.join(real_dir, "*.mp4")))
    fake_paths = sorted(glob.glob(os.path.join(fake_dir, "*.mp4")))

    print(f"Found {len(real_paths)} real and {len(fake_paths)} fake videos in:")
    print(f"  {real_dir}")
    print(f"  {fake_dir}")

    paths = real_paths + fake_paths
    labels = [1] * len(real_paths) + [0] * len(fake_paths)

    combined = list(zip(paths, labels))
    random.shuffle(combined)
    paths, labels = zip(*combined)
    return list(paths), list(labels)


def read_video_uniform(path: str, seq_len: int) -> List[np.ndarray]:
    """Read seq_len frames uniformly spaced from the video."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {path}")

    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if frame_count <= 0:
        raise RuntimeError(f"Video has no frames: {path}")

    # choose indices uniformly
    indices = np.linspace(0, frame_count - 1, seq_len, dtype=int)
    frames = []
    idx_set = set(indices.tolist())

    cur_idx = 0
    grabbed_frames = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if cur_idx in idx_set:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame_rgb)
            grabbed_frames += 1
            if grabbed_frames == seq_len:
                break
        cur_idx += 1

    cap.release()

    # In case video is shorter, pad by repeating last frame
    if len(frames) == 0:
        raise RuntimeError(f"No frames read from video: {path}")

    while len(frames) < seq_len:
        frames.append(frames[-1])

    return frames


class VideoDataset(Dataset):
    def __init__(self, video_paths: List[str], labels: List[int], seq_len: int, transform=None):
        self.video_paths = video_paths
        self.labels = labels
        self.seq_len = seq_len
        self.transform = transform

    def __len__(self):
        return len(self.video_paths)

    def __getitem__(self, idx):
        path = self.video_paths[idx]
        label = self.labels[idx]

        frames_np = read_video_uniform(path, self.seq_len)

        frames_t = []
        for frame in frames_np:
            if self.transform is not None:
                frame = self.transform(frame)
            frames_t.append(frame)

        frames_t = torch.stack(frames_t, dim=0)  # [T, C, H, W]

        return frames_t, torch.tensor(label, dtype=torch.long)


# =========================
#  MODEL: ResNeXt + LSTM (LIGHTER VERSION)
# =========================

class ResNeXtLSTM(nn.Module):
    def __init__(self,
                 num_classes: int,
                 latent_dim: int = 2048,
                 hidden_dim: int = 512,      # REDUCED from 2048 to 512
                 lstm_layers: int = 1,
                 bidirectional: bool = False,
                 freeze_backbone: bool = True):
        super().__init__()

        # ResNeXt backbone
        resnext = models.resnext50_32x4d(weights=models.ResNeXt50_32X4D_Weights.DEFAULT)
        # remove avgpool & fc
        self.backbone = nn.Sequential(*list(resnext.children())[:-2])

        # Freeze backbone initially for transfer learning
        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False
            print("Backbone frozen - will unfreeze after epoch 5")

        self.avgpool = nn.AdaptiveAvgPool2d(1)

        self.lstm = nn.LSTM(
            input_size=latent_dim,
            hidden_size=hidden_dim,
            num_layers=lstm_layers,
            batch_first=True,
            bidirectional=bidirectional,
        )

        lstm_out_dim = hidden_dim * (2 if bidirectional else 1)
        self.dropout = nn.Dropout(0.6)  # INCREASED from 0.5 to 0.6
        self.fc = nn.Linear(lstm_out_dim, num_classes)

    def forward(self, x):
        # x: [B, T, C, H, W]
        b, t, c, h, w = x.shape
        x = x.view(b * t, c, h, w)

        feat_map = self.backbone(x)            # [B*T, 2048, H', W']
        x = self.avgpool(feat_map)             # [B*T, 2048, 1, 1]
        x = x.view(b, t, -1)                   # [B, T, 2048]

        lstm_out, _ = self.lstm(x)             # [B, T, hidden]
        video_feat = lstm_out.mean(dim=1)      # temporal avg, [B, hidden]

        logits = self.fc(self.dropout(video_feat))
        return logits

    def unfreeze_backbone(self):
        """Unfreeze the backbone for fine-tuning"""
        for param in self.backbone.parameters():
            param.requires_grad = True
        print("Backbone unfrozen for fine-tuning")


# =========================
#  TRAIN / EVAL UTILITIES
# =========================

class AverageMeter:
    def __init__(self):
        self.reset()

    def reset(self):
        self.sum = 0.0
        self.count = 0
        self.avg = 0.0

    def update(self, val, n=1):
        self.sum += float(val) * n
        self.count += n
        self.avg = self.sum / self.count


def accuracy(outputs, targets):
    preds = outputs.argmax(dim=1)
    correct = (preds == targets).sum().item()
    return 100.0 * correct / targets.size(0)


def train_one_epoch(model, loader, criterion, optimizer, epoch, num_epochs):
    model.train()
    loss_meter = AverageMeter()
    acc_meter = AverageMeter()

    for i, (videos, labels) in enumerate(loader):
        videos = videos.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()
        logits = model(videos)
        loss = criterion(logits, labels)
        loss.backward()
        
        # Gradient clipping to prevent exploding gradients
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()

        acc = accuracy(logits, labels)
        loss_meter.update(loss.item(), videos.size(0))
        acc_meter.update(acc, videos.size(0))

        if (i + 1) % 5 == 0 or (i + 1) == len(loader):
            print(
                f"\r[Epoch {epoch}/{num_epochs}] "
                f"[Batch {i+1}/{len(loader)}] "
                f"Loss: {loss_meter.avg:.4f}  Acc: {acc_meter.avg:.2f}%",
                end="",
            )

    print()
    return loss_meter.avg, acc_meter.avg


@torch.no_grad()
def evaluate(model, loader, criterion):
    model.eval()
    loss_meter = AverageMeter()
    acc_meter = AverageMeter()

    all_true = []
    all_pred = []

    for videos, labels in loader:
        videos = videos.to(DEVICE)
        labels = labels.to(DEVICE)

        logits = model(videos)
        loss = criterion(logits, labels)

        acc = accuracy(logits, labels)
        loss_meter.update(loss.item(), videos.size(0))
        acc_meter.update(acc, videos.size(0))

        preds = logits.argmax(dim=1)
        all_true.extend(labels.cpu().numpy().tolist())
        all_pred.extend(preds.cpu().numpy().tolist())

    return loss_meter.avg, acc_meter.avg, all_true, all_pred


def plot_curves(train_vals, val_vals, ylabel, filename):
    epochs = range(1, len(train_vals) + 1)
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, train_vals, label=f"Train {ylabel}", marker='o', linewidth=2)
    plt.plot(epochs, val_vals, label=f"Val {ylabel}", marker='s', linewidth=2)
    plt.xlabel("Epoch", fontsize=12)
    plt.ylabel(ylabel, fontsize=12)
    plt.title(f"{ylabel} over Epochs", fontsize=14)
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    plt.savefig(filename, bbox_inches="tight", dpi=150)
    plt.close()


def plot_confusion_matrix(y_true, y_pred, filename):
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])  # 0=fake, 1=real
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        xticklabels=["Fake", "Real"],
        yticklabels=["Fake", "Real"],
        cmap="Blues",
        cbar_kws={'label': 'Count'}
    )
    plt.xlabel("Predicted", fontsize=12)
    plt.ylabel("True", fontsize=12)
    plt.title("Confusion Matrix", fontsize=14)
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    plt.savefig(filename, bbox_inches="tight", dpi=150)
    plt.close()


# =========================
#  MAIN
# =========================

def main():
    # Set random seeds for reproducibility
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)

    # 1. list videos
    train_paths, train_labels = list_videos(TRAIN_DIR_REAL, TRAIN_DIR_FAKE)
    test_paths, test_labels = list_videos(TEST_DIR_REAL, TEST_DIR_FAKE)

    print(f"\nTrain videos: {len(train_paths)}  (real+fake)")
    print(f"Val videos:   {len(test_paths)}  (real+fake)")
    
    # Check class balance
    print(f"\nTrain - Real: {train_labels.count(1)}, Fake: {train_labels.count(0)}")
    print(f"Val   - Real: {test_labels.count(1)}, Fake: {test_labels.count(0)}")

    # 2. transforms with MORE aggressive data augmentation for training
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]

    train_transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),  # More aggressive
        transforms.RandomRotation(10),  # Increased from 5
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),  # Added translation
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    val_transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    # 3. datasets & loaders
    train_ds = VideoDataset(train_paths, train_labels, SEQ_LEN, train_transform)
    test_ds = VideoDataset(test_paths, test_labels, SEQ_LEN, val_transform)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

    # 4. model, loss, optimizer with HIGHER weight decay
    # Calculate class weights for balanced loss
    real_count = train_labels.count(1)
    fake_count = train_labels.count(0)
    total = real_count + fake_count
    
    weight_fake = total / (2.0 * fake_count)
    weight_real = total / (2.0 * real_count)
    
    class_weights = torch.tensor([weight_fake, weight_real]).to(DEVICE)
    print(f"\nClass weights - Fake: {weight_fake:.3f}, Real: {weight_real:.3f}")
    
    model = ResNeXtLSTM(num_classes=NUM_CLASSES, freeze_backbone=True).to(DEVICE)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.Adam(
        model.parameters(), 
        lr=LEARNING_RATE, 
        weight_decay=5e-4  # INCREASED from 1e-4
    )
    
    # Learning rate scheduler
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=3
    )

    # 5. training loop with early stopping
    train_losses, val_losses = [], []
    train_accs, val_accs = [], []

    best_val_loss = float('inf')
    best_val_acc = 0.0
    best_model_path = "checkpoints/best_celebdf_v2.pt"
    os.makedirs("checkpoints", exist_ok=True)
    
    patience = 8  # Increased from 7
    patience_counter = 0

    print("\n" + "="*60)
    print("Starting Training with Reduced Overfitting...")
    print(f"Model params - LSTM hidden: 512 (reduced), Dropout: 0.6")
    print(f"SEQ_LEN: {SEQ_LEN}, BATCH_SIZE: {BATCH_SIZE}")
    print("="*60 + "\n")

    for epoch in range(1, NUM_EPOCHS + 1):
        # Unfreeze backbone after epoch 5
        if epoch == 6:
            print("\n" + "="*60)
            model.unfreeze_backbone()
            # Lower learning rate for fine-tuning
            for param_group in optimizer.param_groups:
                param_group['lr'] = LEARNING_RATE * 0.1
            print(f"Reduced learning rate to {LEARNING_RATE * 0.1}")
            print("="*60 + "\n")
        
        tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion, optimizer, epoch, NUM_EPOCHS)
        val_loss, val_acc, _, _ = evaluate(model, test_loader, criterion)

        train_losses.append(tr_loss)
        val_losses.append(val_loss)
        train_accs.append(tr_acc)
        val_accs.append(val_acc)

        # Calculate train-val gap
        acc_gap = tr_acc - val_acc
        
        print(f"Epoch {epoch}: "
              f"Train Loss {tr_loss:.4f} | Train Acc {tr_acc:.2f}% | "
              f"Val Loss {val_loss:.4f} | Val Acc {val_acc:.2f}% | "
              f"Gap: {acc_gap:.2f}%")

        # Update learning rate scheduler
        scheduler.step(val_loss)

        # Save best model based on validation loss
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_val_acc = val_acc
            patience_counter = 0
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
                'val_acc': val_acc,
            }, best_model_path)
            print(f"✓ Saved new best model (Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%)")
        else:
            patience_counter += 1
            print(f"  No improvement for {patience_counter} epoch(s)")
            
            if patience_counter >= patience:
                print(f"\n⚠ Early stopping triggered after {epoch} epochs!")
                print(f"Best Val Acc: {best_val_acc:.2f}% at Val Loss: {best_val_loss:.4f}")
                break

        # Also save checkpoint every 5 epochs
        if epoch % 5 == 0:
            torch.save(model.state_dict(), f"checkpoints/epoch_{epoch}_v2.pt")

        print()

    # 6. final eval on val/test with best model
    print("\n" + "="*60)
    print("Loading best model for final evaluation...")
    checkpoint = torch.load(best_model_path, map_location=DEVICE)
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"Best model from epoch {checkpoint['epoch']}")
    print("="*60 + "\n")

    final_loss, final_acc, y_true, y_pred = evaluate(model, test_loader, criterion)
    print(f"Final Val Loss: {final_loss:.4f}, Final Val Acc: {final_acc:.2f}%")

    print("\nClassification Report (0 = fake, 1 = real):")
    print(classification_report(y_true, y_pred, target_names=["fake", "real"], digits=3))

    # 7. save plots
    os.makedirs("results", exist_ok=True)
    plot_curves(train_losses, val_losses, "Loss", "results/loss_curve_v2.png")
    plot_curves(train_accs, val_accs, "Accuracy", "results/accuracy_curve_v2.png")
    plot_confusion_matrix(y_true, y_pred, "results/confusion_matrix_v2.png")
    
    print("\n" + "="*60)
    print("✓ Training complete!")
    print("✓ Saved curves to results/loss_curve_v2.png, results/accuracy_curve_v2.png")
    print("✓ Saved confusion matrix to results/confusion_matrix_v2.png")
    print("✓ Best model saved to", best_model_path)
    print("="*60)


if __name__ == "__main__":
    main()