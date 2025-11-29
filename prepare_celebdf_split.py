# prepare_celebdf_split.py

import random
import shutil
from pathlib import Path

RAW_ROOT = Path("data/celebdf_raw")
TARGET_ROOT = Path("data/celebdf")

REAL_SRC = RAW_ROOT / "Celeb-real"
FAKE_SRC = RAW_ROOT / "Celeb-synthesis"

if not REAL_SRC.exists() or not FAKE_SRC.exists():
    raise RuntimeError(
        f"Expected folders not found.\n"
        f"REAL_SRC: {REAL_SRC} (exists={REAL_SRC.exists()})\n"
        f"FAKE_SRC: {FAKE_SRC} (exists={FAKE_SRC.exists()})\n"
        f"Check your data/celebdf_raw directory."
    )

print("Using REAL_SRC:", REAL_SRC)
print("Using FAKE_SRC:", FAKE_SRC)

# Make target folders
for sub in ["train/real", "train/fake", "val/real", "val/fake"]:
    (TARGET_ROOT / sub).mkdir(parents=True, exist_ok=True)

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv"}

real_videos = [p for p in REAL_SRC.iterdir() if p.suffix.lower() in VIDEO_EXTS]
fake_videos = [p for p in FAKE_SRC.iterdir() if p.suffix.lower() in VIDEO_EXTS]

print("Total real videos found :", len(real_videos))
print("Total fake videos found :", len(fake_videos))

random.seed(42)
random.shuffle(real_videos)
random.shuffle(fake_videos)

# You said you want 300 train, 80 val per class
N_TRAIN = 300
N_VAL = 80

def safe_slice(lst, n):
    return lst[: min(len(lst), n)]

real_train = safe_slice(real_videos, N_TRAIN)
real_val   = safe_slice(real_videos[N_TRAIN:], N_VAL)

fake_train = safe_slice(fake_videos, N_TRAIN)
fake_val   = safe_slice(fake_videos[N_TRAIN:], N_VAL)

print(f"Real: {len(real_train)} train, {len(real_val)} val")
print(f"Fake: {len(fake_train)} train, {len(fake_val)} val")

def copy_list(file_list, dst_dir: Path):
    dst_dir.mkdir(parents=True, exist_ok=True)
    for src in file_list:
        dst = dst_dir / src.name
        if not dst.exists():
            shutil.copy(src, dst)

copy_list(real_train, TARGET_ROOT / "train" / "real")
copy_list(fake_train, TARGET_ROOT / "train" / "fake")
copy_list(real_val,   TARGET_ROOT / "val"   / "real")
copy_list(fake_val,   TARGET_ROOT / "val"   / "fake")

print("Finished creating split in:", TARGET_ROOT.resolve())
