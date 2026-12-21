"""Fixed, prepared ColonDB split; no splitting or modification of source files."""
import hashlib
import random
from pathlib import Path

import numpy as np
from PIL import Image

EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
MEAN = np.array([.485, .456, .406], dtype=np.float32)
STD = np.array([.229, .224, .225], dtype=np.float32)


def index_files(path):
    files = {}
    for f in sorted(path.iterdir()):
        if f.is_file() and f.suffix.lower() in EXTENSIONS:
            key = f.stem.casefold()
            if key in files:
                raise ValueError(f"Duplicate stem: {files[key]} and {f}")
            files[key] = f
    if not files:
        raise ValueError(f"No images: {path}")
    return files


class ColonDBDataset:
    def __init__(self, root, split, size=224, augmentation=False):
        if split not in ("train", "val", "test"):
            raise ValueError(f"Invalid split: {split}")
        self.root = Path(root).resolve()
        self.split = split
        self.size = size
        self.augmentation = augmentation and split == "train"
        images = index_files(self.root / split / "images")
        masks = index_files(self.root / split / "masks")
        if images.keys() != masks.keys():
            raise ValueError(f"{split}: unmatched images={sorted(images.keys()-masks.keys())[:10]}, "
                             f"unmatched masks={sorted(masks.keys()-images.keys())[:10]}")
        self.samples = [(images[k], masks[k]) for k in sorted(images)]
        self.stems = set(images)
        self.manifest = hashlib.sha256(
            "".join(f"{i.name}\t{m.name}\n" for i, m in self.samples).encode()
        ).hexdigest()

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        image_path, mask_path = self.samples[index]
        with Image.open(image_path) as source:
            image = source.convert("RGB")
        with Image.open(mask_path) as source:
            if source.mode == "P":
                source = source.convert("RGB")
            mask = np.array(source)
        if mask.ndim == 3:
            if mask.shape[2] < 3:
                raise ValueError(f"Unsupported mask: {mask_path}")
            mask = mask[:, :, :3].max(2)
            threshold = 128 if mask.max() > 10 else 1
        elif mask.ndim == 2:
            threshold = 128 if mask.max() > 10 else 1
        else:
            raise ValueError(f"Unsupported mask: {mask_path}")
        if mask.shape != (image.height, image.width):
            raise ValueError(f"Image/mask size mismatch: {image_path}, {mask_path}")
        mask = (mask >= threshold).astype(np.uint8)
        if self.split == "train":
            mask = Image.fromarray(mask)
            if self.augmentation:
                if random.random() < .5:
                    angle = random.uniform(-90, 90)
                    image = image.rotate(angle, resample=Image.BILINEAR)
                    mask = mask.rotate(angle, resample=Image.NEAREST)
                for direction in (Image.FLIP_TOP_BOTTOM, Image.FLIP_LEFT_RIGHT):
                    if random.random() < .5:
                        image = image.transpose(direction)
                        mask = mask.transpose(direction)
            mask = np.array(mask.resize((self.size, self.size), Image.NEAREST))
        image = np.asarray(image.resize((self.size, self.size), Image.BILINEAR), dtype=np.float32) / 255.
        image = ((image - MEAN) / STD).transpose(2, 0, 1).copy()
        return image, mask.astype(np.int64), image_path.stem + ".png"


def check_disjoint(*datasets):
    for i, first in enumerate(datasets):
        for second in datasets[i+1:]:
            overlap = first.stems & second.stems
            if overlap:
                raise ValueError(f"Overlapping {first.split}/{second.split} stems: {sorted(overlap)[:10]}")


def binary_scores(prediction, target):
    prediction = np.asarray(prediction, dtype=bool)
    target = np.asarray(target, dtype=bool)
    if prediction.shape != target.shape:
        raise ValueError("Metric shape mismatch")
    tp = np.count_nonzero(prediction & target)
    fp = np.count_nonzero(prediction & ~target)
    fn = np.count_nonzero(~prediction & target)
    return (2*tp/(2*tp+fp+fn) if tp+fp+fn else 1.,
            tp/(tp+fp+fn) if tp+fp+fn else 1.)
