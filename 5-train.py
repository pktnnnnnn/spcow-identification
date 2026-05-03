# %%
import random
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import roc_auc_score, roc_curve

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms

from pytorch_metric_learning.losses import TripletMarginLoss
from pytorch_metric_learning.miners import BatchHardMiner

from spcow.datasets import CowTripletDataset, CowPairDataset
from spcow.samplers import PKSampler
from spcow.models import EmbeddingNet

import sys

# %%
# fold
FOLD = int(sys.argv[1])

# Paths
FOLD_DIR = Path(f"dataset/metadata/fold-{FOLD}")

TRAIN_CSV = FOLD_DIR / "train.csv"
VAL_PAIRS_CSV = FOLD_DIR / "val_pairs.csv"
TEST_PAIRS_CSV = FOLD_DIR / "test_pairs.csv"

# Reproducibility
SEED = 42

# Device
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Model
BACKBONE = "resnet18" # "convnext_tiny"   # or "resnet18"
EMBEDDING_DIM = 128
PRETRAINED = True
DROPOUT = 0.1

# Sampler / batch
P = 8
K = 4
STEPS_PER_EPOCH = 100

# Optimization
LR = 1e-5
WEIGHT_DECAY = 1e-4
MARGIN = 0.2
EPOCHS = 20

# Data loading
NUM_WORKERS = 4
PIN_MEMORY = True

print("DEVICE =", DEVICE)


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

set_seed(SEED)

# %% [markdown]
# Define train and eval transforms.

# %%
train_tf = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.ColorJitter(
        brightness=0.2,
        contrast=0.2,
        saturation=0.2,
        hue=0.05,
    ),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])

eval_tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])

# %% [markdown]
# Create train and validation datasets.

# %%
train_ds = CowTripletDataset(
    csv_path=TRAIN_CSV,
    transform=train_tf,
    min_images_per_identity=2,
)

val_pair_ds = CowPairDataset(
    csv_path=VAL_PAIRS_CSV,
    transform=eval_tf,
)

print("train samples:", len(train_ds))
print("train identities:", train_ds.num_classes)
print("val pairs:", len(val_pair_ds))

# %%
identity_sizes = train_ds.get_identity_sizes()
sizes = list(identity_sizes.values())

print("num identities:", len(sizes))
print("min imgs / cow:", min(sizes))
print("max imgs / cow:", max(sizes))
print("mean imgs / cow:", sum(sizes) / len(sizes))

Counter(sizes)

# %% [markdown]
# Build the PK batch loader.

# %%
train_sampler = PKSampler(
    dataset=train_ds,
    p=P,
    k=K,
    steps_per_epoch=STEPS_PER_EPOCH,
    seed=SEED,
)

train_loader = DataLoader(
    train_ds,
    batch_sampler=train_sampler,
    num_workers=NUM_WORKERS,
    pin_memory=PIN_MEMORY,
)

val_pair_loader = DataLoader(
    val_pair_ds,
    batch_size=64,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=PIN_MEMORY,
)

# %%
images, labels, meta = next(iter(train_loader))

print("images shape:", images.shape)
print("labels shape:", labels.shape)
print("label counts:", Counter(labels.tolist()))

# %% [markdown]
# MODEL

# %%
model = EmbeddingNet(
    backbone_name=BACKBONE,
    embedding_dim=EMBEDDING_DIM,
    pretrained=PRETRAINED,
    dropout=DROPOUT,
).to(DEVICE)

model

# %% [markdown]
# Loss and Optimizer

# %%
miner = BatchHardMiner()
loss_fn = TripletMarginLoss(margin=MARGIN)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LR,
    weight_decay=WEIGHT_DECAY,
)

# %% [markdown]
# Test one pass to see if things work so far

# %%
model.train()

images, labels, meta = next(iter(train_loader))
images = images.to(DEVICE, non_blocking=True)
labels = labels.to(DEVICE, non_blocking=True)

embeddings = model(images)
mined = miner(embeddings, labels)
loss = loss_fn(embeddings, labels, mined)

print("embeddings shape:", embeddings.shape)
print("norms:", torch.norm(embeddings, dim=1)[:5])
print("loss:", float(loss.item()))

# %%
optimizer.zero_grad()
loss.backward()
optimizer.step()

print("one optimization step done")

# %% [markdown]
# Helper functions

# %%
def train_one_epoch(model, loader, optimizer, miner, loss_fn, device):
    model.train()

    running_loss = 0.0
    num_batches = 0

    for images, labels, meta in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad()

        embeddings = model(images)
        mined = miner(embeddings, labels)
        loss = loss_fn(embeddings, labels, mined)

        loss.backward()
        optimizer.step()

        running_loss += float(loss.item())
        num_batches += 1

    return {
        "loss": running_loss / max(1, num_batches),
    }


@torch.no_grad()
def compute_embedding_cache(model, pair_dataset, device):
    model.eval()

    unique_paths = set()
    for sample in pair_dataset.samples:
        unique_paths.add(sample.img1)
        unique_paths.add(sample.img2)

    cache = {}
    tf = pair_dataset.transform
    loader = pair_dataset.loader

    for path in unique_paths:
        img = loader(path)
        img = tf(img).unsqueeze(0).to(device)
        emb = model(img)
        cache[path] = emb.squeeze(0).cpu()

    return cache


@torch.no_grad()
def score_pair_dataset(model, pair_dataset, device):
    cache = compute_embedding_cache(model, pair_dataset, device)

    rows = []
    for sample in pair_dataset.samples:
        e1 = cache[sample.img1]
        e2 = cache[sample.img2]

        score = F.cosine_similarity(
            e1.unsqueeze(0),
            e2.unsqueeze(0),
            dim=1,
        ).item()

        rows.append({
            "img1": sample.img1,
            "img2": sample.img2,
            "label": sample.label,
            "score": score,
            "camera_pair": sample.camera_pair,
            "same_camera": sample.same_camera,
        })

    return pd.DataFrame(rows)


def find_best_threshold(df: pd.DataFrame):
    y_true = df["label"].to_numpy()
    scores = df["score"].to_numpy()

    thresholds = np.linspace(scores.min(), scores.max(), 200)

    best_thr = None
    best_acc = -1.0

    for thr in thresholds:
        y_pred = (scores >= thr).astype(int)
        acc = (y_pred == y_true).mean()
        if acc > best_acc:
            best_acc = acc
            best_thr = thr

    return {
        "best_threshold": float(best_thr),
        "best_accuracy": float(best_acc),
    }

# %% [markdown]
# Check validation works

# %%
val_df = score_pair_dataset(model, val_pair_ds, DEVICE)
val_result = find_best_threshold(val_df)

val_result

# %% [markdown]
# ## TRAINING LOOP. THIS TAKES LONG!!!

# %%
history = []

for epoch in range(1, EPOCHS + 1):
    train_metrics = train_one_epoch(
        model=model,
        loader=train_loader,
        optimizer=optimizer,
        miner=miner,
        loss_fn=loss_fn,
        device=DEVICE,
    )

    val_df = score_pair_dataset(model, val_pair_ds, DEVICE)
    val_result = find_best_threshold(val_df)

    row = {
        "epoch": epoch,
        "train_loss": train_metrics["loss"],
        "val_acc": val_result["best_accuracy"],
        "val_thr": val_result["best_threshold"],
    }
    history.append(row)

    print(row)

# %%
history_df = pd.DataFrame(history)
history_df

# %%
best_idx = history_df["val_acc"].idxmax()
best_row = history_df.iloc[best_idx]

best_threshold = float(best_row["val_thr"])
print("best epoch info:", best_row.to_dict())
print("best threshold:", best_threshold)

# %%
torch.save(model.state_dict(), f"best_fold{FOLD}_model.pt")

# %% [markdown]
# ## TEST

# %%
test_pair_ds = CowPairDataset(
    csv_path=TEST_PAIRS_CSV,
    transform=eval_tf,
)

print("test pairs:", len(test_pair_ds))

# %%
test_df = score_pair_dataset(model, test_pair_ds, DEVICE)

test_df.head()

# %%
from sklearn.metrics import roc_auc_score

y_true = test_df["label"].to_numpy()
scores = test_df["score"].to_numpy()

test_auc = roc_auc_score(y_true, scores)
print("Test ROC-AUC:", test_auc)

# %%
y_pred = (scores >= best_threshold).astype(int)
test_acc = (y_pred == y_true).mean()

print("Test accuracy (val threshold):", test_acc)

# %%
from sklearn.metrics import roc_curve
import matplotlib.pyplot as plt

fpr, tpr, thresholds = roc_curve(y_true, scores)

plt.figure(figsize=(5, 5))
plt.plot(fpr, tpr, label=f"AUC = {test_auc:.4f}")
plt.plot([0, 1], [0, 1], linestyle="--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Test ROC Curve")
plt.legend()
plt.grid(True)
plt.show()

# %%
import numpy as np

fnr = 1 - tpr
eer_idx = np.nanargmin(np.abs(fpr - fnr))
eer = fpr[eer_idx]

print("Test EER:", eer)
print("Threshold at EER:", thresholds[eer_idx])

# %%
for name, subset in [
    ("same_camera", test_df[test_df["same_camera"] == 1]),
    ("cross_camera", test_df[test_df["same_camera"] == 0]),
]:
    y = subset["label"].to_numpy()
    s = subset["score"].to_numpy()

    if len(np.unique(y)) > 1:
        auc = roc_auc_score(y, s)
        print(f"{name} AUC:", auc)
    else:
        print(f"{name} AUC: skipped (only one class)")



import json
from pathlib import Path
from sklearn.metrics import roc_auc_score, roc_curve

RUN_DIR = Path(f"runs/fold-{FOLD}")
RUN_DIR.mkdir(parents=True, exist_ok=True)


def evaluate_pairs_df(df, threshold: float):
    y_true = df["label"].to_numpy()
    scores = df["score"].to_numpy()

    auc = roc_auc_score(y_true, scores)
    y_pred = (scores >= threshold).astype(int)
    acc = (y_pred == y_true).mean()

    fpr, tpr, thresholds = roc_curve(y_true, scores)
    fnr = 1 - tpr
    eer_idx = np.nanargmin(np.abs(fpr - fnr))
    eer = float(fpr[eer_idx])
    eer_threshold = float(thresholds[eer_idx])

    return {
        "auc": float(auc),
        "accuracy_at_threshold": float(acc),
        "threshold_used": float(threshold),
        "eer": eer,
        "eer_threshold": eer_threshold,
        "num_pairs": int(len(df)),
    }


# Final scoring
val_df = score_pair_dataset(model, val_pair_ds, DEVICE)
test_df = score_pair_dataset(model, test_pair_ds, DEVICE)

val_df["pred"] = (val_df["score"] >= best_threshold).astype(int)
test_df["pred"] = (test_df["score"] >= best_threshold).astype(int)

val_metrics = evaluate_pairs_df(val_df, best_threshold)
test_metrics = evaluate_pairs_df(test_df, best_threshold)

# Save predictions
val_df.to_csv(RUN_DIR / "val_predictions.csv", index=False)
test_df.to_csv(RUN_DIR / "test_predictions.csv", index=False)

# Save history
history_df = pd.DataFrame(history)
history_df.to_csv(RUN_DIR / "history.csv", index=False)

# Save checkpoint
torch.save(
    {
        "model_state_dict": model.state_dict(),
        "backbone": BACKBONE,
        "embedding_dim": EMBEDDING_DIM,
        "best_threshold": float(best_threshold),
    },
    RUN_DIR / "checkpoint.pt",
)

# Save metrics
metrics = {
    "config": {
        "backbone": BACKBONE,
        "embedding_dim": EMBEDDING_DIM,
        "seed": SEED,
        "p": P,
        "k": K,
        "steps_per_epoch": STEPS_PER_EPOCH,
        "epochs": EPOCHS,
        "lr": LR,
        "weight_decay": WEIGHT_DECAY,
        "margin": MARGIN,
    },
    "best_threshold": float(best_threshold),
    "validation": val_metrics,
    "test": test_metrics,
}

with open(RUN_DIR / "metrics.json", "w", encoding="utf-8") as f:
    json.dump(metrics, f, indent=2)

print("Saved results to:", RUN_DIR)
print("Validation metrics:", val_metrics)
print("Test metrics:", test_metrics)
