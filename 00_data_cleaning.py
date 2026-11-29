import hashlib
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
from PIL import Image

BASE = Path(__file__).resolve().parent
SOURCE = BASE / "data" / "brain_mri"
DESTINATION = BASE / "data" / "brain_mri_clean"
CLASSES = ("glioma_tumor", "meningioma_tumor", "no_tumor", "pituitary_tumor")
SPLITS = ("Training", "Testing")
OUTPUT_SPLITS = ("Training", "Validation", "Testing")
VALIDATION_FRACTION = 0.20
RANDOM_SEED = 2021


def find_split_folders(root, splits=SPLITS):
    folders = {}
    for split in splits:
        folder = next((p for p in (root / split, root / split.lower()) if p.is_dir()), None)
        if folder is None:
            raise ValueError(f"Missing {split} folder in {root}")
        names = {p.name for p in folder.iterdir() if p.is_dir()}
        if names != set(CLASSES):
            raise ValueError(f"Expected exactly these class folders in {folder}: {CLASSES}")
        if any(p.is_file() for p in folder.iterdir()):
            raise ValueError(f"Files outside class folders found in {folder}; check the layout first.")
        folders[split] = folder
    return folders


def pixel_hash(path):
    with Image.open(path) as image:
        image.verify()
    with Image.open(path) as image:
        image.load()
        # Match the EDA definition: original pixels, mode, dimensions and palette.
        digest = hashlib.sha256(f"{image.mode}:{image.size}:".encode())
        digest.update(image.tobytes())
        if image.mode == "P":
            digest.update(bytes(image.getpalette() or []))
        digest.update(repr(image.info.get("transparency")).encode())
        return digest.hexdigest()


def scan_dataset(root, folders):
    records = []
    for split, folder in folders.items():
        for class_name in CLASSES:
            for path in sorted((folder / class_name).rglob("*")):
                if not path.is_file():
                    continue
                record = {"path": path.relative_to(root), "split": split,
                          "class": class_name, "hash": None, "error": ""}
                try:
                    record["hash"] = pixel_hash(path)
                except Exception as exc:
                    record["error"] = f"{type(exc).__name__}: {exc}"
                records.append(record)
    return records


def group_by_hash(records):
    groups = defaultdict(list)
    for record in records:
        if record["hash"] is not None:
            groups[record["hash"]].append(record)
    return groups


def check_label_conflicts(records):
    conflicts = [group for group in group_by_hash(records).values()
                 if len({record["class"] for record in group}) > 1]
    if conflicts:
        print(f"\nConflicting labels: {len(conflicts)} pixel-hash group(s).")
        for number, group in enumerate(conflicts, start=1):
            print(f"Group {number}:")
            for record in group:
                print(f"  {record['split']} | {record['class']} | {record['path']}")
        raise ValueError("Cleaning stopped: resolve label conflicts before creating a cleaned dataset.")


def select_images(records):
    testing_hashes = {r["hash"] for r in records
                      if r["split"] == "Testing" and r["hash"] is not None}
    seen = {split: set() for split in SPLITS}
    kept, removed = [], []
    for record in records:
        digest = record["hash"]
        split = record["split"]
        if digest is None:
            reason = "Unreadable/corrupted"
        elif split == "Training" and digest in testing_hashes:
            reason = "Train/test overlap (Testing kept)"
        elif digest in seen[split]:
            reason = "Duplicate within split"
        else:
            seen[split].add(digest)
            kept.append(record)
            continue
        # One reason per excluded file; overlap takes priority over within-split duplication.
        removed.append({**record, "reason": reason})
    return kept, removed


def print_counts(original, kept, removed):
    original_counts = Counter((r["split"], r["class"]) for r in original)
    kept_counts = Counter((r["split"], r["class"]) for r in kept)
    reasons = ("Unreadable/corrupted", "Train/test overlap (Testing kept)",
               "Duplicate within split")
    removal_counts = Counter((r["split"], r["class"], r["reason"]) for r in removed)
    rows = []
    for split in SPLITS:
        for name in CLASSES:
            before, after = original_counts[split, name], kept_counts[split, name]
            rows.append({"Split": split, "Class": name, "Original": before,
                         "Removed": before - after, "Remaining": after,
                         **{reason: removal_counts[split, name, reason] for reason in reasons}})
    table = pd.DataFrame(rows)
    print("\nImage counts and exclusive removal reasons\n" + "=" * 72)
    print(table.to_string(index=False))
    print(f"\nTotal: {len(original)} original | {len(removed)} removed | {len(kept)} remaining")
    print("Each removed file is counted once. Train/test overlap takes priority over within-split duplicates.")


def verify_records(records):
    if not records:
        raise ValueError("No readable images remain; a cleaned dataset cannot be created.")
    if any(r["hash"] is None for r in records):
        raise ValueError("Verification failed: unreadable files remain.")
    groups = group_by_hash(records)
    within = sum(len({r["split"] for r in group}) < len(group) for group in groups.values())
    overlap = sum(len({r["split"] for r in group}) > 1 for group in groups.values())
    if within or overlap:
        raise ValueError(f"Verification failed: {within} within-split duplicate groups; {overlap} overlapping groups.")


def split_validation(kept, fraction=VALIDATION_FRACTION, seed=RANDOM_SEED):
    if not 0 < fraction < 1:
        raise ValueError("Validation fraction must be between 0 and 1.")
    rng = random.Random(seed)
    validation_paths = set()
    for name in CLASSES:
        training = sorted((r for r in kept if r["split"] == "Training" and r["class"] == name),
                          key=lambda r: str(r["path"]))
        if len(training) < 2:
            raise ValueError(f"At least two cleaned training images are required for class {name}.")
        count = min(len(training) - 1, max(1, round(len(training) * fraction)))
        validation_paths.update(r["path"] for r in rng.sample(training, count))
    records = []
    for record in kept:
        split = "Validation" if record["path"] in validation_paths else record["split"]
        # Keep the original source path separate from the output location.
        destination_path = Path(split, *record["path"].parts[1:])
        records.append({**record, "split": split, "destination_path": destination_path})
    return records


def print_split_counts(records):
    counts = Counter((r["class"], r["split"]) for r in records)
    rows = [{"Class": name, **{split: counts[name, split] for split in OUTPUT_SPLITS}}
            for name in CLASSES]
    table = pd.DataFrame(rows).set_index("Class")
    table.loc["Total"] = table.sum()
    print(f"\nFinal split counts (approximately {VALIDATION_FRACTION:.0%} of cleaned Training "
          f"reserved per class; seed={RANDOM_SEED})")
    print(table.to_string())
    print("Validation images are reassigned from Training, not removed. Testing is unchanged.")


def copy_images(kept):
    if DESTINATION.is_symlink() or (DESTINATION.exists() and
                                   (not DESTINATION.is_dir() or any(DESTINATION.iterdir()))):
        raise ValueError(f"Destination must be absent or an empty directory: {DESTINATION}")
    for split in OUTPUT_SPLITS:
        for name in CLASSES:
            (DESTINATION / split / name).mkdir(parents=True, exist_ok=True)
    for record in kept:
        target = DESTINATION / record["destination_path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(SOURCE / record["path"], target)


def verify_cleaned_dataset(kept):
    copied = scan_dataset(DESTINATION, find_split_folders(DESTINATION, OUTPUT_SPLITS))
    verify_records(copied)
    expected = {r["destination_path"]: r["hash"] for r in kept}
    actual = {r["path"]: r["hash"] for r in copied}
    if actual != expected:
        raise ValueError("Verification failed: copied files differ from the selected originals.")
    print("\nVerification passed: all copied images are readable and match their originals.")
    print("Within-split duplicates: 0 | Overlaps between any splits: 0 | Conflicting labels: 0")


def main():
    print("Brain MRI dataset cleaning (original images remain unchanged)")
    folders = find_split_folders(SOURCE)
    original = scan_dataset(SOURCE, folders)
    check_label_conflicts(original)
    kept, removed = select_images(original)
    print_counts(original, kept, removed)
    verify_records(kept)
    kept = split_validation(kept)
    print_split_counts(kept)
    verify_records(kept)
    copy_images(kept)
    verify_cleaned_dataset(kept)
    print(f"Cleaned dataset: {DESTINATION}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as exc:
        print(f"\n{exc}")
        raise SystemExit(1)
