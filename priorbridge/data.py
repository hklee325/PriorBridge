"""Local CODEBRIM inputs for the official fixed-split experiment."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, Sampler
from torchvision import transforms


CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"
CLASS_ORDER = ["Crack", "Spallation", "Efflorescence", "ExposedBars", "Corrosion", "Background"]
SPLITS = {"train": "train", "validation": "val", "test": "test"}


def fingerprint(items):
    raw = json.dumps(items, ensure_ascii=False, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def data_identity():
    return json.loads((CONFIG_DIR / "data_identity.json").read_text(encoding="utf-8"))


def build_transform(role, image_size=224):
    if role not in SPLITS:
        raise ValueError(f"Unknown role: {role}")
    steps = [transforms.Resize(image_size)]
    if role == "train":
        steps.extend([transforms.RandomCrop(image_size), transforms.RandomHorizontalFlip(0.5)])
    else:
        steps.append(transforms.CenterCrop(image_size))
    return transforms.Compose([*steps, transforms.ToTensor()])


class PatchDataset(Dataset):
    def __init__(self, data_root, prepared_dir, role):
        self.root = Path(data_root)
        self.transform = build_transform(role)
        split = SPLITS[role]
        self.rows = json.loads((Path(prepared_dir) / f"{split}.json").read_text(encoding="utf-8"))
        if not self.rows or any(row["split"] != split for row in self.rows):
            raise ValueError(f"Empty or incorrectly bound {role} partition")
        fields = [[r["sample_id"], r["relative_path"], r["sha256"], r["labels"], r.get("occurrences")]
                  for r in self.rows]
        if fingerprint(fields) != data_identity()["prepared_split_fingerprints"][split]:
            raise ValueError(f"Prepared {role} index differs from the paper protocol")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with Image.open(self.root / row["relative_path"]) as image:
            tensor = self.transform(image.convert("RGB"))
        return tensor, torch.tensor(row["labels"], dtype=torch.float32), row["sample_id"]


class MultiplicitySampler(Sampler):
    """Shuffle the archive-derived fixed multiset in its canonical order."""
    def __init__(self, rows, seed):
        if [r["sample_id"] for r in rows] != sorted({r["sample_id"] for r in rows}):
            raise ValueError("Unique training rows must be sorted by sample ID")
        counts = [r["occurrences"] for r in rows]
        if any(type(k) is not int or k < 1 for k in counts):
            raise ValueError("Each training image needs a positive archive multiplicity")
        self.indices = np.repeat(np.arange(len(rows)), counts)
        self.seed, self.epoch = seed, 0

    def __len__(self):
        return len(self.indices)

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __iter__(self):
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, self.epoch, len(self)]))
        return iter(self.indices[rng.permutation(len(self))].tolist())


def conditional_prior(labels):
    """P(j | i) on unique training patches; the graph head replaces the diagonal."""
    y = np.asarray(labels, dtype=np.float64)
    if y.ndim != 2 or not len(y) or not np.isin(y, [0, 1]).all():
        raise ValueError("Expected a nonempty binary label matrix")
    n = y.sum(0)[:, None]
    counts = y.T @ y
    return np.divide(counts, n, out=np.zeros_like(counts), where=(n != 0))


def read_prior(prepared_dir):
    record = json.loads((Path(prepared_dir) / "prior.json").read_text(encoding="utf-8"))
    matrix = np.asarray(record["matrix"], dtype=np.float32)
    if record["class_order"] != CLASS_ORDER or matrix.shape != (6, 6):
        raise ValueError("Prepared prior is incompatible with the paper's label order")
    if fingerprint(record["matrix"]) != data_identity()["prior_fingerprint"]:
        raise ValueError("Prepared train prior differs from the paper protocol")
    return matrix
