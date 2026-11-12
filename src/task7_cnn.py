"""Task 7-1: CNN character classifier (data, model, training, evaluation).

Used by
    src/train_cnn.py              train the final model  -> models/task7_cnn.pt
    src/run_cnn_experiments.py    preprocessing / hyperparameter sensitivity study
    src/predict_cnn.py            classify the Task 6 chip characters
    notebooks/task7_cnn.ipynb     figures for the report

Pipeline
    split.csv --> normalize_char (src/char_preprocess.py) --> uint8 arrays
              --> CharDataset (+ optional augmentation) --> CharCNN --> 7 classes
"""

import random
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2

from char_preprocess import load_chip_char, load_dataset_char

CLASSES = ["0", "4", "7", "8", "A", "D", "H"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
REPO_ROOT = Path(__file__).resolve().parents[1]


# ----------------------------------------------------------------- utilities
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device():
    if torch.backends.mps.is_available():   # Apple silicon GPU
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


# ---------------------------------------------------------------------- data
def load_split(repo_root=REPO_ROOT, val_frac=0.1, seed=42):
    """Read the shared split and carve a validation set out of TRAIN.

    The test set is only used for the final number. Hyperparameters are chosen
    on the validation set, otherwise the test accuracy would be optimistic.
    The validation carve-out is stratified and seeded, so it is reproducible,
    and it does not change the shared train/test split used by the non-CNN part.
    """
    df = pd.read_csv(Path(repo_root) / "data" / "splits" / "split.csv")
    df["role"] = df["split"]
    rng = np.random.RandomState(seed)
    for label in CLASSES:
        idx = df.index[(df.split == "train") & (df.label == label)].to_numpy()
        val_idx = rng.choice(idx, size=int(round(len(idx) * val_frac)), replace=False)
        df.loc[val_idx, "role"] = "val"
    return df


def build_arrays(df, repo_root=REPO_ROOT, **prep):
    """Load + normalise every image once. Returns X (N,H,W) uint8 and y (N,)."""
    X = np.stack([load_dataset_char(Path(repo_root) / p, **prep) for p in df.path])
    y = df.label.map(CLASS_TO_IDX).to_numpy()
    return X, y


def load_chip_chars(repo_root=REPO_ROOT, kind="binary", task6_dir="data/processed/task6", **prep):
    """Task 6 output -> X (n,H,W) uint8, reference labels (str) in reading order.

    task6_dir is relative to repo_root: data/processed/task6 (HD44780A00, default)
    or data/processed/task6_7M2 (the upper line 7M2).
    """
    task6 = Path(repo_root) / task6_dir
    idx = pd.read_csv(task6 / "index.csv").sort_values("index")
    col = "binary_path" if kind == "binary" else "gray_foreground_path"
    X = np.stack([load_chip_char(Path(repo_root) / p, **prep) for p in idx[col]])
    return X, idx.reference_character.astype(str).tolist()


def random_stroke_width(img, max_k=3):
    """Augmentation: randomly thicken (dilate) or thin (erode) the strokes.

    Motivation: the chip characters are printed with thick, rounded strokes,
    while many dataset fonts are thin. Varying stroke width during training
    makes the CNN rely on shape rather than on line thickness.
    """
    k = random.randint(0, max_k)
    if k == 0:
        return img
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))
    op = cv2.dilate if random.random() < 0.7 else cv2.erode   # mostly thicken
    out = op(img, kernel)
    return out if out.max() > 0 else img                       # never erase a glyph


class CharDataset(Dataset):
    def __init__(self, X, y, augment=False, stroke_aug=False, stroke_max_k=3):
        self.X, self.y = X, torch.tensor(np.array(y), dtype=torch.long)
        self.stroke_aug, self.stroke_max_k = stroke_aug, stroke_max_k
        self.geo = v2.RandomAffine(degrees=8, translate=(0.06, 0.06),
                                   scale=(0.9, 1.1), shear=6) if augment else None

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        img = self.X[i]
        if self.stroke_aug:
            img = random_stroke_width(img, self.stroke_max_k)
        x = torch.from_numpy(img).float().div(255.0).unsqueeze(0)   # (1,H,W) in [0,1]
        if self.geo is not None:
            x = self.geo(x)
        return x, self.y[i]


def make_loader(X, y, batch_size=64, shuffle=False, **ds_kw):
    return DataLoader(CharDataset(X, y, **ds_kw), batch_size=batch_size, shuffle=shuffle)


# --------------------------------------------------------------------- model
class CharCNN(nn.Module):
    """Small VGG-style CNN.

    Each block: Conv3x3 -> BatchNorm -> ReLU -> MaxPool(2)  (halves H and W).
    With 3 blocks a 32x32 input becomes a 4x4 feature map (64x64 -> 8x8).

    head = "gap"     : global average pooling -> one value per channel.
                       Few parameters, but WHERE a feature occurs is lost.
    head = "flatten" : the feature map is brought to 4x4 (AdaptiveAvgPool2d(4): identity for a
                       32x32 input, 2x2 averaging for 64x64, upsampling for 16x16) and flattened,
                       so the classifier still knows the spatial layout of the strokes.
    """

    def __init__(self, n_classes=len(CLASSES), channels=(32, 64, 128), dropout=0.3,
                 head="flatten", hidden=128):
        super().__init__()
        layers, c_in = [], 1
        for c_out in channels:
            layers += [nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
                       nn.BatchNorm2d(c_out), nn.ReLU(inplace=True), nn.MaxPool2d(2)]
            c_in = c_out
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1 if head == "gap" else 4)
        n_feat = c_in if head == "gap" else c_in * 16
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(dropout),
                                  nn.Linear(n_feat, hidden), nn.ReLU(inplace=True),
                                  nn.Dropout(dropout), nn.Linear(hidden, n_classes))

    def forward(self, x):
        return self.head(self.pool(self.features(x)))


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ----------------------------------------------------------------- training
@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    probs = [torch.softmax(model(x.to(device)), 1).cpu() for x, _ in loader]
    return torch.cat(probs).numpy()


def train(model, train_loader, val_loader, device, epochs=15, lr=1e-3,
          weight_decay=1e-4, verbose=True):
    """Adam + cosine learning-rate decay. Keeps the weights with the best val accuracy."""
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.CrossEntropyLoss()
    y_val = val_loader.dataset.y.numpy()
    hist = {"train_loss": [], "train_acc": [], "val_acc": [], "epoch_time": []}
    best_acc, best_state = -1.0, None

    for ep in range(epochs):
        t0 = time.perf_counter()
        model.train()
        tot, correct, loss_sum = 0, 0, 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            out = model(x)
            loss = loss_fn(out, y)
            loss.backward()
            opt.step()
            loss_sum += loss.item() * len(y)
            correct += (out.argmax(1) == y).sum().item()
            tot += len(y)
        sched.step()
        val_acc = (predict(model, val_loader, device).argmax(1) == y_val).mean()
        hist["train_loss"].append(loss_sum / tot)
        hist["train_acc"].append(correct / tot)
        hist["val_acc"].append(float(val_acc))
        hist["epoch_time"].append(time.perf_counter() - t0)
        if val_acc > best_acc:
            best_acc = val_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if verbose:
            print(f"epoch {ep + 1:2d}/{epochs}  loss {hist['train_loss'][-1]:.4f}  "
                  f"train {hist['train_acc'][-1]:.4f}  val {val_acc:.4f}  "
                  f"({hist['epoch_time'][-1]:.1f}s)")

    model.load_state_dict(best_state)
    hist["best_val_acc"] = float(best_acc)
    return hist


def _sync(device):
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def time_inference(model, X, device, batch_size=256, repeats=3, n_single=256):
    """Inference speed for the efficiency comparison (7-3).

    Returns ms per image for
      batched : X in batches of `batch_size` (throughput)
      single  : one image at a time, first `n_single` images (latency)
    Preprocessing time is not included (it is the same for every model).
    """
    model.eval()
    x = torch.from_numpy(X).float().div(255.0).unsqueeze(1).to(device)
    with torch.no_grad():
        for i in range(0, min(len(x), 2 * batch_size), batch_size):   # warm-up
            model(x[i:i + batch_size])
        _sync(device)
        t0 = time.perf_counter()
        for _ in range(repeats):
            for i in range(0, len(x), batch_size):
                model(x[i:i + batch_size])
        _sync(device)
        batched = (time.perf_counter() - t0) / repeats / len(x) * 1000

        xs = x[:n_single]
        t0 = time.perf_counter()
        for i in range(len(xs)):
            model(xs[i:i + 1])
        _sync(device)
        single = (time.perf_counter() - t0) / len(xs) * 1000
    return {"batched_ms_per_img": batched, "single_ms_per_img": single}


# ------------------------------------------------------- experiment / checkpoint
# Final configuration: fixed after the development stage (GAP head -> flatten head, 64 -> 32 px);
# the sensitivity study (results/task7_cnn/) varies one setting at a time around it, and no variant
# exceeded it on validation accuracy.
DEFAULT_CONFIG = dict(
    # preprocessing (identical for dataset and chip characters)
    out_size=32, crop=True, keep_aspect=True, binarize=False, margin=0.12,
    # augmentation (training set only)
    augment=False, stroke_aug=False,
    # model
    head="flatten", channels=(32, 64, 128), hidden=128, dropout=0.3,
    # training
    epochs=15, lr=1e-3, weight_decay=1e-4, batch=64, seed=42,
)
PREP_KEYS = ("out_size", "crop", "keep_aspect", "binarize", "margin")


def prep_kwargs(cfg):
    return {k: cfg[k] for k in PREP_KEYS}


def build_model(cfg):
    return CharCNN(channels=tuple(cfg["channels"]), dropout=cfg["dropout"],
                   head=cfg["head"], hidden=cfg["hidden"])


def run_experiment(cfg, repo_root=REPO_ROOT, device=None, chip_kind="binary", verbose=True):
    """Train one CNN with `cfg` and evaluate it on validation, test and chip characters.

    The order of operations (seed -> data -> loaders -> model -> train) is fixed so a
    run is reproducible on the same machine. Returns (model, result dict).
    """
    cfg = {**DEFAULT_CONFIG, **cfg}
    device = device or get_device()
    set_seed(cfg["seed"])
    prep = prep_kwargs(cfg)
    df = load_split(repo_root)
    t0 = time.perf_counter()
    X_tr, y_tr = build_arrays(df[df.role == "train"], repo_root, **prep)
    X_va, y_va = build_arrays(df[df.role == "val"], repo_root, **prep)
    X_te, y_te = build_arrays(df[df.role == "test"], repo_root, **prep)
    prep_time = time.perf_counter() - t0
    X_chip, chip_ref = load_chip_chars(repo_root, kind=chip_kind, **prep)

    train_loader = make_loader(X_tr, y_tr, cfg["batch"], shuffle=True,
                               augment=cfg["augment"], stroke_aug=cfg["stroke_aug"])
    val_loader = make_loader(X_va, y_va, 256)
    model = build_model(cfg)
    t0 = time.perf_counter()
    hist = train(model, train_loader, val_loader, device, epochs=cfg["epochs"], lr=cfg["lr"],
                 weight_decay=cfg["weight_decay"], verbose=verbose)
    train_time = time.perf_counter() - t0

    p_te = predict(model, make_loader(X_te, y_te, 256), device)
    y_chip = np.array([CLASS_TO_IDX[c] for c in chip_ref])
    p_chip = predict(model, make_loader(X_chip, y_chip, 16), device)
    chip_pred = "".join(CLASSES[i] for i in p_chip.argmax(1))
    res = dict(
        config={k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg.items()},
        device=str(device), torch=torch.__version__, params=count_params(model),
        n_train=len(y_tr), n_val=len(y_va), n_test=len(y_te),
        preprocess_time_s=round(prep_time, 2), train_time_s=round(train_time, 2),
        epoch_time_s=round(float(np.mean(hist["epoch_time"])), 3),
        final_train_acc=hist["train_acc"][-1], best_val_acc=hist["best_val_acc"],
        best_epoch=int(np.argmax(hist["val_acc"]) + 1),
        test_acc=float((p_te.argmax(1) == y_te).mean()),
        test_errors=int((p_te.argmax(1) != y_te).sum()),
        chip_kind=chip_kind, chip_ref="".join(chip_ref), chip_pred=chip_pred,
        chip_correct=int(sum(a == b for a, b in zip(chip_pred, chip_ref))),
        chip_conf=[round(float(p.max()), 4) for p in p_chip],
        chip_probs=np.round(p_chip, 4).tolist(),
        history={k: v for k, v in hist.items() if isinstance(v, list)},
    )
    res["_arrays"] = dict(X_te=X_te, y_te=y_te, p_te=p_te, X_chip=X_chip, p_chip=p_chip)
    return model, res


def save_checkpoint(model, cfg, path):
    """Weights + the preprocessing/architecture config needed to use them."""
    cfg = {k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg.items()}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "config": cfg, "classes": CLASSES}, path)


def load_checkpoint(path, device=None):
    device = device or get_device()
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = {**DEFAULT_CONFIG, **ckpt["config"]}
    model = build_model(cfg)
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), cfg
