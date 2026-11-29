import argparse
import hashlib
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

BASE = Path(__file__).resolve().parent
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".gif", ".webp"}


def show_plot(fig):
    fig.tight_layout()
    plt.show()
    plt.close(fig)


def print_section(title, table, index=False):
    print(f"\n{'=' * 72}\n{title}\n{'=' * 72}")
    print("No records found." if table.empty else table.to_string(index=index))


def plot_counts(table, title, xlabel):
    fig, ax = plt.subplots(figsize=(max(10, len(table) * 1.5), 6))
    table.plot.bar(ax=ax)
    ax.set(title=title, xlabel=xlabel, ylabel="Number of images")
    ax.tick_params(axis="x", labelrotation=25)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.0f", padding=3, fontsize=9)
    ax.margins(y=0.2)
    show_plot(fig)


def inspect_image(path, root, split, class_name):
    row = {"path": str(path.relative_to(root)), "split": split,
           "class": class_name, "extension": path.suffix.lower(),
           "bytes": None, "width": None, "height": None, "format": None,
           "mode": None, "sha256": None, "pixel_sha256": None,
           "valid": False, "error": ""}
    try:
        row["bytes"] = path.stat().st_size
        row["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            image.load()
            row.update(width=image.width, height=image.height,
                       format=image.format, mode=image.mode)
            digest = hashlib.sha256(f"{image.mode}:{image.size}:".encode())
            digest.update(image.tobytes())
            if image.mode == "P":
                digest.update(bytes(image.getpalette() or []))
            digest.update(repr(image.info.get("transparency")).encode())
            row.update(pixel_sha256=digest.hexdigest(), valid=True)
    except Exception as exc:
        row["error"] = f"{type(exc).__name__}: {exc}"
    return row


def scan_dataset(root):
    records, issues, class_keys = [], [], []
    for split in ("Training", "Testing"):
        folder = next((p for p in (root / split, root / split.lower()) if p.is_dir()), None)
        if folder is None:
            raise FileNotFoundError(f"Missing {split} directory under {root}")
        classes = sorted(p for p in folder.iterdir() if p.is_dir())
        if not classes:
            raise ValueError(f"No class directories in {folder}")
        for path in sorted(p for p in folder.iterdir() if p.is_file()):
            issues.append({"path": str(path.relative_to(root)), "issue": "File outside class folder"})
        for class_dir in classes:
            class_keys.append((split, class_dir.name))
            for path in sorted(p for p in class_dir.rglob("*") if p.is_file()):
                row = inspect_image(path, root, split, class_dir.name)
                if path.suffix.lower() not in EXTENSIONS:
                    issues.append({"path": row["path"], "issue": "Unexpected file extension"})
                if row["error"]:
                    issues.append({"path": row["path"], "issue": row["error"]})
                records.append(row)
    if not records:
        raise ValueError("No files found in MRI class directories")
    return pd.DataFrame(records), issues, class_keys


def report_inventory(data, issues):
    overview = data.groupby("split").agg(
        classes=("class", "nunique"), total_files=("path", "size"),
        readable_images=("valid", "sum"))
    overview["corrupted_or_unreadable"] = overview.total_files - overview.readable_images
    print_section("Dataset overview by split", overview, index=True)
    print(f"Total: {len(data):,} files | {data['class'].nunique()} classes | "
          f"{int(data.valid.sum()):,} readable | {int((~data.valid).sum()):,} corrupted/unreadable")
    print(f"File/folder issue flags: {len(issues):,}")


def report_class_counts(data, class_keys):
    counts = data.groupby(["split", "class"]).agg(
        total_files=("path", "size"), readable_images=("valid", "sum"))
    counts = counts.reindex(pd.MultiIndex.from_tuples(class_keys, names=["split", "class"]), fill_value=0)
    counts["unreadable_files"] = counts.total_files - counts.readable_images
    print_section("Image counts by split and class", counts, index=True)
    plot_counts(counts.readable_images.unstack("split").fillna(0),
                "Brain MRI: readable images per class and split", "Class")
    return counts


def report_duplicates(data):
    for key, name in (("sha256", "file"), ("pixel_sha256", "pixel")):
        candidates = data.loc[data[key].notna()]
        duplicates = candidates.loc[candidates.duplicated(key, keep=False)].copy()
        duplicates["cross_split"] = duplicates.groupby(key)["split"].transform("nunique") > 1
        duplicates["conflicting_labels"] = duplicates.groupby(key)["class"].transform("nunique") > 1
        summary = []
        for split in ("Training", "Testing"):
            subset = candidates.loc[candidates.split == split]
            repeated = subset.loc[subset.duplicated(key, keep=False)]
            groups = repeated[key].nunique()
            summary.append({"scope": f"Within {split}", "groups": groups,
                            "images": len(repeated), "extra_copies": len(repeated) - groups})
        for scope, mask in (("Train/test overlap", duplicates.cross_split),
                            ("Conflicting labels (all splits)", duplicates.conflicting_labels)):
            subset = duplicates.loc[mask]
            summary.append({"scope": scope, "groups": subset[key].nunique(),
                            "images": len(subset), "extra_copies": None})
        table = pd.DataFrame(summary).astype(object).fillna("-")
        print_section(f"Exact {name} duplicate summary", table)
    print("Groups = distinct repeated contents; images = all files in those groups.")
    print("Extra copies = images beyond one per group within a split. File/pixel counts may overlap.")


def report_image_properties(valid):
    for key in ("format", "mode"):
        table = valid.groupby([key, "split"]).size().unstack("split", fill_value=0)
        print_section(f"Image {key} counts", table, index=True)
        if not table.empty:
            plot_counts(table, f"Brain MRI: image {key} distribution", key.capitalize())
    dimensions = valid.groupby("split")[["width", "height"]].agg(["min", "max", "mean"])
    dimensions.loc["Overall"] = valid[["width", "height"]].agg(["min", "max", "mean"]).T.stack()
    print_section("Image dimensions in pixels (readable images only)", dimensions.round(2), index=True)
    plot_dimensions(valid)


def plot_dimensions(valid):
    fig, ax = plt.subplots(figsize=(9, 6))
    for split, group in valid.groupby("split"):
        ax.scatter(group.width, group.height, alpha=0.35, label=f"{split} (n={len(group):,})")
    ax.set(title="Brain MRI: original image dimensions", xlabel="Width (pixels)", ylabel="Height (pixels)")
    if not valid.empty:
        ax.legend()
    show_plot(fig)


def plot_samples(valid, root, class_keys):
    classes = sorted({name for _, name in class_keys})
    fig, axes = plt.subplots(len(classes), 4, figsize=(14, 3 * len(classes)), squeeze=False)
    for row_index, name in enumerate(classes):
        for split_index, split in enumerate(("Training", "Testing")):
            samples = valid.loc[(valid["class"] == name) & (valid.split == split)].head(2)
            for index in range(2):
                ax = axes[row_index, split_index * 2 + index]
                ax.axis("off")
                ax.set_title(f"{name}\n{split}: sample {index + 1}", fontsize=10)
                if index < len(samples):
                    with Image.open(root / samples.iloc[index].path) as image:
                        ax.imshow(image, cmap="gray" if image.mode in ("1", "L", "I", "F", "I;16") else None)
                else:
                    ax.text(0.5, 0.5, "No readable image", ha="center", va="center")
    fig.suptitle("Brain MRI: sample images by class and split", fontsize=15)
    show_plot(fig)


def find_duplicate_pairs(valid, case, limit=2):
    pairs, seen = [], set()
    keys = ("pixel_sha256",) if case == "different_files" else ("sha256", "pixel_sha256")
    if case in ("Training", "Testing"):
        valid = valid.loc[valid.split == case]
    for key in keys:
        candidates = valid.loc[valid[key].notna()]
        repeated = candidates.loc[candidates.duplicated(key, keep=False)]
        for _, group in repeated.groupby(key, sort=False):
            for left, right in combinations(group.to_dict("records"), 2):
                if case == "cross_split" and left["split"] == right["split"]:
                    continue
                if case == "different_files" and left["sha256"] == right["sha256"]:
                    continue
                identity = tuple(sorted((left["path"], right["path"])))
                if identity in seen:
                    continue
                seen.add(identity)
                pairs.append((left, right))
                if len(pairs) == limit:
                    return pairs
    return pairs


def plot_duplicate_pair(left, right, root, title):
    file_match = left["sha256"] == right["sha256"]
    pixel_match = left["pixel_sha256"] == right["pixel_sha256"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    for ax, record in zip(axes, (left, right)):
        with Image.open(root / record["path"]) as image:
            ax.imshow(image, cmap="gray" if image.mode in ("1", "L", "I", "F", "I;16") else None)
        ax.set_title(f"{Path(record['path']).name}\n"
                     f"Class: {record['class']} | Split: {record['split']}", fontsize=10)
        ax.axis("off")
    fig.suptitle(f"{title}\nFile Hash match: {'Yes' if file_match else 'No'} | "
                 f"Pixel Hash match: {'Yes' if pixel_match else 'No'}", fontsize=12)
    show_plot(fig)


def plot_duplicate_examples(valid, root):
    cases = (("Training", "Duplicates within Training"),
             ("Testing", "Duplicates within Testing"),
             ("cross_split", "Duplicates between Training and Testing"),
             ("different_files", "Identical Pixel Hash, different File Hash"))
    for case, title in cases:
        pairs = find_duplicate_pairs(valid, case)
        print(f"{title}: showing {len(pairs)} pair(s).")
        for number, (left, right) in enumerate(pairs, start=1):
            plot_duplicate_pair(left, right, root, f"{title} — pair {number}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mri-root", type=Path, default=BASE / "data" / "brain_mri")
    args = parser.parse_args()
    print("Brain MRI exploratory data analysis")
    print("Close each plot window to continue to the next section.")
    data, issues, class_keys = scan_dataset(args.mri_root)
    report_inventory(data, issues)
    report_class_counts(data, class_keys)
    report_duplicates(data)
    valid = data.loc[data.valid]
    report_image_properties(valid)
    plot_samples(valid, args.mri_root, class_keys)
    plot_duplicate_examples(valid, args.mri_root)
    print("\nEDA complete. Exact duplicate checks cannot establish patient independence without patient identifiers.")


if __name__ == "__main__":
    main()
