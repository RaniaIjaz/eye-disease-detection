"""External test of the saved eye-disease CNN on APTOS 2019.

The model, its preprocessing and its decision rule are used unchanged:

* model: models/best_eye_disease_cnn.keras (SHA-256 checked against the README)
* preprocessing: the same TensorFlow ops as train_eye_cnn.decode_and_resize
* decision: an image counts as diabetic retinopathy (DR) only when the model's
  top class is diabetic_retinopathy

Before anything is measured on APTOS, the script reproduces the original
631-image test accuracy (476 correct) and stops if it does not match.

APTOS images are read straight from the parquet file into memory; nothing is
extracted to disk. label_code 0 is "no DR" and 1-4 is "DR".
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
from PIL import Image
from scipy.fft import dct
from sklearn.metrics import roc_auc_score, roc_curve
from tensorflow import keras

from train_eye_cnn import (
    IMAGE_EXTENSIONS,
    collect_predictions,
    decode_and_resize,
    find_dataset_root,
    json_ready,
    make_dataset,
    safe_extract,
    sha256_file,
)

EXPECTED_MODEL_SHA256 = "97cda9d242a8de288f62530ee448ebbf974b8ac33f9f3ca98c7e941d5b5673f2"
EXPECTED_TEST_IMAGES = 631
EXPECTED_TEST_CORRECT = 476
DR_CLASS = "diabetic_retinopathy"
NORMAL_CLASS = "normal"
METRIC_NAMES = ("recall", "specificity", "precision", "f1", "roc_auc")
GRADES = (1, 2, 3, 4)
# First rule, fixed in the plan: whole-image 64-bit pHash within 8 bits. The 12
# closest pairs it found were all different eyes, so it is reported but not used.
FIRST_RULE_MAX_DISTANCE = 8
# Rule used: 256-bit pHash of the retina crop, cut-off set by positive controls.
CROP_HASH_SIZE = 16
POSITIVE_CONTROLS = 200
RETINA_THRESHOLD = 20
# Ellipse-fit ratios outside this range are treated as failed fits.
SHAPE_RATIO_BOUNDS = (0.67, 1.5)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", type=Path, default=Path("models/best_eye_disease_cnn.keras"))
    parser.add_argument("--class-names", type=Path, default=Path("models/class_names.json"))
    parser.add_argument("--manifest", type=Path, default=Path("runs/enhanced_cnn/dataset_manifest.csv"))
    parser.add_argument("--parquet", type=Path, default=Path("data/aptos2019/train-00000-of-00001.parquet"))
    parser.add_argument("--data-zip", type=Path, default=Path("archive (3).zip"))
    parser.add_argument("--cache-dir", type=Path, default=Path(".cache/eye_dataset"))
    parser.add_argument("--output-dir", type=Path, default=Path("docs/results/external_aptos"))
    parser.add_argument("--image-size", type=int, default=192)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--inspect-only",
        action="store_true",
        help="Only write the sample comparison, shape measurements and duplicate check.",
    )
    parser.add_argument(
        "--save-image-figures",
        action="store_true",
        help="Also save figures that show APTOS images (sample comparison, example grids, "
        "closest duplicate pairs). Off by default because APTOS images may not be shareable.",
    )
    parser.add_argument(
        "--shape-corrected",
        action="store_true",
        help="Also evaluate APTOS after making each retina circular again (for stretched images).",
    )
    return parser.parse_args()


def relative(path: Path | str) -> str:
    path = Path(path).resolve()
    try:
        return path.relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return path.as_posix()


# --------------------------------------------------------------------------- preprocessing


def preprocess_bytes(image_bytes: tf.Tensor, label: tf.Tensor, image_size: int):
    """train_eye_cnn.decode_and_resize without its tf.io.read_file step."""
    image = tf.io.decode_image(image_bytes, channels=3, expand_animations=False)
    image.set_shape([None, None, 3])
    image = tf.image.convert_image_dtype(image, tf.float32)
    image = tf.image.resize_with_pad(image, image_size, image_size, antialias=True)
    return image, label


def bytes_dataset(images: list[bytes], image_size: int, batch_size: int) -> tf.data.Dataset:
    labels = np.zeros(len(images), dtype=np.int32)
    dataset = tf.data.Dataset.from_tensor_slices((np.array(images, dtype=object), labels))
    dataset = dataset.map(
        lambda data, label: preprocess_bytes(data, label, image_size),
        num_parallel_calls=tf.data.AUTOTUNE,
        deterministic=True,
    )
    return dataset.batch(batch_size, drop_remainder=False).prefetch(tf.data.AUTOTUNE)


def check_bytes_preprocessing(paths: list[str], image_size: int) -> dict[str, object]:
    """Prove preprocess_bytes gives bit-identical tensors to decode_and_resize."""
    for path in paths:
        from_path, _ = decode_and_resize(tf.constant(path), tf.constant(0), image_size)
        from_bytes, _ = preprocess_bytes(
            tf.constant(Path(path).read_bytes()), tf.constant(0), image_size
        )
        if not np.array_equal(from_path.numpy(), from_bytes.numpy()):
            raise SystemExit(f"STOP: byte preprocessing differs from decode_and_resize for {path}")
    return {"images_compared": len(paths), "bit_identical": True}


# --------------------------------------------------------------------------- reproduction


def reproduce_original_test(
    model: keras.Model, manifest_path: Path, image_size: int, batch_size: int, seed: int
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, dict[str, object]]:
    manifest = pd.read_csv(manifest_path)
    test = manifest[manifest["split"] == "test"].copy()
    if len(test) != EXPECTED_TEST_IMAGES:
        raise SystemExit(f"STOP: manifest has {len(test)} test images, expected {EXPECTED_TEST_IMAGES}.")
    missing = [path for path in test["path"] if not Path(path).is_file()]
    if missing:
        raise SystemExit(f"STOP: {len(missing)} test images are missing, e.g. {missing[0]}")
    changed = [
        path for path, digest in zip(test["path"], test["sha256"]) if sha256_file(Path(path)) != digest
    ]
    if changed:
        raise SystemExit(f"STOP: {len(changed)} test images changed since training, e.g. {changed[0]}")

    dataset = make_dataset(test, image_size, batch_size, seed, training=False)
    y_true, y_pred, probabilities, _ = collect_predictions(model, dataset)
    ordered = test.sort_values("path").reset_index(drop=True)
    if not np.array_equal(y_true, ordered["class_index"].to_numpy()):
        raise SystemExit("STOP: label order from the dataset does not match the manifest order.")

    correct = int(np.sum(y_true == y_pred))
    result = {
        "test_images": int(len(y_true)),
        "correct": correct,
        "accuracy": correct / len(y_true),
        "expected_correct": EXPECTED_TEST_CORRECT,
        "expected_accuracy": EXPECTED_TEST_CORRECT / EXPECTED_TEST_IMAGES,
        "matches": correct == EXPECTED_TEST_CORRECT,
    }
    print(f"Reproduction: {correct}/{len(y_true)} correct = {result['accuracy']:.6f}", flush=True)
    if not result["matches"]:
        raise SystemExit(
            f"STOP: reproduced {correct}/{len(y_true)} correct, expected {EXPECTED_TEST_CORRECT}."
        )
    return ordered, y_pred, probabilities, result


# --------------------------------------------------------------------------- image features


def phash_bits(image: Image.Image, hash_size: int = 8) -> np.ndarray:
    """Perceptual hash, same algorithm as imagehash.phash (hash_size**2 bits)."""
    side = hash_size * 4
    gray = image.convert("L").resize((side, side), Image.Resampling.LANCZOS)
    coefficients = dct(dct(np.asarray(gray, dtype=np.float64), axis=0), axis=1)
    low = coefficients[:hash_size, :hash_size]
    return (low > np.median(low)).reshape(-1)


def retina_crop(image: Image.Image) -> Image.Image:
    """Crop to the bounding box of the retina (pixels brighter than the background)."""
    rgb = np.asarray(image)
    mask = rgb.max(axis=2) > RETINA_THRESHOLD
    rows = np.flatnonzero(mask.any(axis=1))
    cols = np.flatnonzero(mask.any(axis=0))
    if len(rows) < 10 or len(cols) < 10:
        return image
    return image.crop((int(cols[0]), int(rows[0]), int(cols[-1]) + 1, int(rows[-1]) + 1))


def crop_hash(image: Image.Image) -> np.ndarray:
    return phash_bits(retina_crop(image), CROP_HASH_SIZE)


def hamming_matrix(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    a = left.astype(np.float32)
    b = right.astype(np.float32)
    agreement = a @ b.T + (1 - a) @ (1 - b).T
    return np.rint(a.shape[1] - agreement).astype(int)


def simulate_aptos_copy(image: Image.Image) -> Image.Image:
    """Put an image in a 4:3 black frame and squash it to 224x224, like the HF copy."""
    width, height = image.size
    canvas = Image.new("RGB", (round(height * 4 / 3), height))
    canvas.paste(image, ((canvas.width - width) // 2, 0))
    squashed = canvas.resize((224, 224), Image.Resampling.BICUBIC)
    buffer = io.BytesIO()
    squashed.save(buffer, format="PNG")
    buffer.seek(0)
    with Image.open(buffer) as reloaded:
        return reloaded.convert("RGB")


def retina_shape(rgb: np.ndarray, threshold: int = RETINA_THRESHOLD) -> tuple[float | None, float | None]:
    """Return (ellipse_ratio, full_circle_bbox_ratio) as horizontal / vertical size.

    The retina is the area brighter than the dark background. An axis-aligned
    ellipse is fitted to its edge, ignoring edge points cut off by the image
    border. A round retina gives a ratio of 1.0. The bounding-box ratio is only
    given when the whole retina lies inside the image.
    """
    mask = rgb.max(axis=2) > threshold
    height, width = mask.shape
    rows = np.flatnonzero(mask.any(axis=1))
    cols = np.flatnonzero(mask.any(axis=0))
    if len(rows) < 10 or len(cols) < 10:
        return None, None

    left = mask[rows].argmax(axis=1)
    right = width - 1 - mask[rows, ::-1].argmax(axis=1)
    top = mask[:, cols].argmax(axis=0)
    bottom = height - 1 - mask[::-1, cols].argmax(axis=0)
    x = np.concatenate([left, right, cols, cols]).astype(float)
    y = np.concatenate([rows, rows, top, bottom]).astype(float)
    inside = (x > 1) & (x < width - 2) & (y > 1) & (y < height - 2)

    bbox_ratio = None
    if rows[0] > 1 and rows[-1] < height - 2 and cols[0] > 1 and cols[-1] < width - 2:
        bbox_ratio = float((cols[-1] - cols[0] + 1) / (rows[-1] - rows[0] + 1))

    if inside.sum() < 40:
        return None, bbox_ratio
    # Conic A x^2 + C y^2 + D x + E y + G = 0, fitted as the smallest singular
    # vector, in centred coordinates scaled equally on both axes.
    scale_xy = float(max(width, height))
    x = (x[inside] - width / 2) / scale_xy
    y = (y[inside] - height / 2) / scale_xy
    design = np.column_stack([x * x, y * y, x, y, np.ones_like(x)])
    a_coef, c_coef, d_coef, e_coef, g_coef = np.linalg.svd(design, full_matrices=False)[2][-1]
    if a_coef < 0:
        a_coef, c_coef, d_coef, e_coef, g_coef = -a_coef, -c_coef, -d_coef, -e_coef, -g_coef
    if a_coef <= 0 or c_coef <= 0:
        return None, bbox_ratio
    if d_coef**2 / (4 * a_coef) + e_coef**2 / (4 * c_coef) - g_coef <= 0:
        return None, bbox_ratio
    # Semi-axes are sqrt(F/A) (horizontal) and sqrt(F/C) (vertical).
    ratio = math.sqrt(c_coef / a_coef)
    if not SHAPE_RATIO_BOUNDS[0] <= ratio <= SHAPE_RATIO_BOUNDS[1]:
        return None, bbox_ratio
    return float(ratio), bbox_ratio


def image_features(image: Image.Image) -> dict[str, object]:
    rgb_image = image.convert("RGB")
    small = rgb_image.copy()
    small.thumbnail((512, 512))
    ratio, bbox_ratio = retina_shape(np.asarray(small))
    return {
        "whole_hash": phash_bits(rgb_image),
        "crop_hash": crop_hash(rgb_image),
        "ratio": ratio,
        "bbox_ratio": bbox_ratio,
    }


def shape_summary(ratios: list[float | None], bbox_ratios: list[float | None]) -> dict[str, object]:
    fitted = np.array([value for value in ratios if value is not None])
    full = np.array([value for value in bbox_ratios if value is not None])

    def describe(values: np.ndarray) -> dict[str, object]:
        if len(values) == 0:
            return {"count": 0}
        return {
            "count": int(len(values)),
            "median": float(np.median(values)),
            "q1": float(np.percentile(values, 25)),
            "q3": float(np.percentile(values, 75)),
            "share_off_by_more_than_5_percent": float(np.mean(np.abs(values - 1) > 0.05)),
        }

    return {
        "images": len(ratios),
        "ellipse_fit_failed": int(len(ratios) - len(fitted)),
        "ellipse_width_to_height": describe(fitted),
        "full_circle_bbox_width_to_height": describe(full),
    }


def circularize(image_bytes: bytes, ratio: float) -> bytes:
    """Resize so the fitted ellipse becomes a circle, enlarging the short axis."""
    with Image.open(io.BytesIO(image_bytes)) as image:
        image = image.convert("RGB")
        width, height = image.size
        size = (width, round(height * ratio)) if ratio > 1 else (round(width / ratio), height)
        resized = image.resize(size, Image.Resampling.BICUBIC)
    buffer = io.BytesIO()
    resized.save(buffer, format="PNG")
    return buffer.getvalue()


# --------------------------------------------------------------------------- data loading


def load_aptos(parquet_path: Path) -> tuple[pd.DataFrame, dict[str, object]]:
    frame = pd.read_parquet(parquet_path)
    frame["image_bytes"] = frame["image"].map(lambda value: value["bytes"])
    frame = frame.drop(columns=["image"]).reset_index(drop=True)
    formats: dict[str, int] = {}
    sizes: dict[str, int] = {}
    for data in frame["image_bytes"]:
        with Image.open(io.BytesIO(data)) as image:
            formats[str(image.format)] = formats.get(str(image.format), 0) + 1
            key = f"{image.width}x{image.height}"
            sizes[key] = sizes.get(key, 0) + 1
    info = {
        "file": relative(parquet_path),
        "sha256": sha256_file(parquet_path),
        "rows": int(len(frame)),
        "label_code_counts": {int(k): int(v) for k, v in frame["label_code"].value_counts().sort_index().items()},
        "label_names": {
            int(code): str(name)
            for code, name in frame.groupby("label_code")["label"].first().sort_index().items()
        },
        "image_formats": formats,
        "image_sizes": sizes,
    }
    return frame, info


def archive_image_paths(data_zip: Path, cache_dir: Path) -> tuple[Path, list[Path]]:
    extraction_dir = safe_extract(data_zip.resolve(), cache_dir.resolve() / "extracted")
    dataset_root = find_dataset_root(extraction_dir)
    paths = sorted(
        path
        for class_dir in dataset_root.iterdir()
        if class_dir.is_dir()
        for path in class_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    return dataset_root, paths


# --------------------------------------------------------------------------- metrics


def dr_metrics(positive: np.ndarray, predicted: np.ndarray, p_dr: np.ndarray) -> dict[str, float]:
    tp = int(np.sum(positive & predicted))
    fn = int(np.sum(positive & ~predicted))
    tn = int(np.sum(~positive & ~predicted))
    fp = int(np.sum(~positive & predicted))
    nan = float("nan")
    both = 0 < positive.sum() < len(positive)
    return {
        "recall": tp / (tp + fn) if tp + fn else nan,
        "specificity": tn / (tn + fp) if tn + fp else nan,
        "precision": tp / (tp + fp) if tp + fp else nan,
        "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else nan,
        "roc_auc": float(roc_auc_score(positive, p_dr)) if both else nan,
        "tp": tp,
        "fn": fn,
        "tn": tn,
        "fp": fp,
    }


def evaluate(
    positive: np.ndarray,
    predicted_class: np.ndarray,
    probabilities: np.ndarray,
    class_names: list[str],
    n_boot: int,
    seed: int,
    grades: np.ndarray | None = None,
    normal_mask: np.ndarray | None = None,
) -> dict[str, object]:
    """Point estimates plus 95% percentile bootstrap intervals (resampling images)."""
    dr_index = class_names.index(DR_CLASS)
    predicted = predicted_class == dr_index
    p_dr = probabilities[:, dr_index]
    n = len(positive)

    def extras(index: np.ndarray) -> dict[str, float]:
        values: dict[str, float] = {}
        if grades is not None:
            for grade in GRADES:
                selected = grades[index] == grade
                values[f"recall_grade_{grade}"] = (
                    float(predicted[index][selected].mean()) if selected.any() else float("nan")
                )
        if normal_mask is not None:
            selected = normal_mask[index]
            values["specificity_normal_only"] = (
                float(1 - predicted[index][selected].mean()) if selected.any() else float("nan")
            )
        return values

    everything = np.arange(n)
    point = {**dr_metrics(positive, predicted, p_dr), **extras(everything)}
    tracked = [*METRIC_NAMES, *extras(everything).keys()]

    rng = np.random.default_rng(seed)
    samples: dict[str, list[float]] = {name: [] for name in tracked}
    for _ in range(n_boot):
        index = rng.integers(0, n, n)
        values = {**dr_metrics(positive[index], predicted[index], p_dr[index]), **extras(index)}
        for name in tracked:
            samples[name].append(values[name])

    metrics = {
        name: {
            "value": float(point[name]),
            "ci95_low": float(np.nanpercentile(samples[name], 2.5)),
            "ci95_high": float(np.nanpercentile(samples[name], 97.5)),
        }
        for name in tracked
    }
    counts = np.bincount(predicted_class, minlength=len(class_names))
    result: dict[str, object] = {
        "images": int(n),
        "dr_positive": int(positive.sum()),
        "dr_negative": int((~positive).sum()),
        "confusion": {key: point[key] for key in ("tp", "fn", "tn", "fp")},
        "metrics": metrics,
        "predicted_class_counts": {name: int(counts[i]) for i, name in enumerate(class_names)},
    }
    if grades is not None:
        table = pd.crosstab(
            pd.Series(grades, name="label_code"),
            pd.Series([class_names[i] for i in predicted_class], name="predicted"),
        ).reindex(columns=class_names, fill_value=0)
        result["grade_by_predicted_class"] = {
            int(grade): {name: int(row[name]) for name in class_names} for grade, row in table.iterrows()
        }
        result["images_per_grade"] = {int(g): int(np.sum(grades == g)) for g in sorted(set(grades))}
    return result


# --------------------------------------------------------------------------- plots


def to_display(data: bytes) -> np.ndarray:
    with Image.open(io.BytesIO(data)) as image:
        return np.asarray(image.convert("RGB"))


def plot_sample_comparison(
    aptos: pd.DataFrame, own: pd.DataFrame, seed: int, output: Path
) -> None:
    rng = np.random.default_rng(seed)
    aptos_picks = []
    for grade, count in zip(range(5), (3, 3, 2, 2, 2)):
        candidates = np.flatnonzero(aptos["label_code"].to_numpy() == grade)
        aptos_picks.extend(rng.choice(candidates, size=count, replace=False))
    own_picks = own.groupby("class_name").sample(n=3, random_state=seed).reset_index(drop=True)
    figure, axes = plt.subplots(4, 6, figsize=(18, 13))
    for axis, index in zip(axes[:2].reshape(-1), aptos_picks):
        image = to_display(aptos.at[int(index), "image_bytes"])
        axis.imshow(image)
        axis.set_title(
            f"APTOS grade {aptos.at[int(index), 'label_code']}\n{image.shape[1]}x{image.shape[0]}",
            fontsize=10,
        )
        axis.axis("off")
    for axis, (_, row) in zip(axes[2:].reshape(-1), own_picks.iterrows()):
        with Image.open(row["path"]) as image:
            array = np.asarray(image.convert("RGB"))
        axis.imshow(array)
        axis.set_title(f"Own: {row['class_name']}\n{array.shape[1]}x{array.shape[0]}", fontsize=10)
        axis.axis("off")
    figure.suptitle("Top two rows: APTOS 2019 (Hugging Face copy). Bottom two rows: own test split.")
    figure.tight_layout()
    figure.savefig(output, dpi=110, bbox_inches="tight")
    plt.close(figure)


def plot_shape_histogram(aptos_ratios: list, archive_ratios: list, output: Path) -> None:
    figure, axis = plt.subplots(figsize=(9, 5))
    bins = np.linspace(SHAPE_RATIO_BOUNDS[0], SHAPE_RATIO_BOUNDS[1], 60)
    for values, label in ((archive_ratios, "Own dataset (archive)"), (aptos_ratios, "APTOS")):
        fitted = [value for value in values if value is not None]
        axis.hist(fitted, bins=bins, alpha=0.6, density=True, label=f"{label} (n={len(fitted)})")
    axis.axvline(1.0, color="black", linestyle="--", linewidth=1)
    axis.set(
        title="Retina width / height from an ellipse fit (1.0 = round)",
        xlabel="Width / height",
        ylabel="Density",
    )
    axis.legend()
    figure.tight_layout()
    figure.savefig(output, dpi=150, bbox_inches="tight")
    plt.close(figure)


def plot_duplicate_check(
    distributions: dict[str, np.ndarray],
    cutoff: int,
    closest: pd.DataFrame,
    aptos: pd.DataFrame,
    output_dir: Path,
    save_pairs: bool,
) -> None:
    bits = CROP_HASH_SIZE**2
    figure, axis = plt.subplots(figsize=(10, 5))
    bins = np.arange(0, bits // 2 + 2) - 0.5
    for label, values in distributions.items():
        axis.hist(values, bins=bins, alpha=0.6, density=True, label=f"{label} (n={len(values)})")
    axis.axvline(cutoff + 0.5, color="black", linestyle="--", label=f"Removal cut-off ({cutoff})")
    axis.set(
        title=f"Retina-crop pHash distances ({bits} bits)",
        xlabel="Hamming distance to the closest image",
        ylabel="Density",
    )
    axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(output_dir / "duplicate_check_distances.png", dpi=150, bbox_inches="tight")
    plt.close(figure)

    if not save_pairs:
        return
    figure, axes = plt.subplots(len(closest), 2, figsize=(6, 3 * len(closest)), squeeze=False)
    for row_index, row in closest.reset_index(drop=True).iterrows():
        axes[row_index, 0].imshow(to_display(aptos.at[int(row["aptos_index"]), "image_bytes"]))
        axes[row_index, 0].set_title(f"APTOS #{row['aptos_index']} grade {row['label_code']}", fontsize=9)
        with Image.open(row["archive_path_absolute"]) as image:
            axes[row_index, 1].imshow(np.asarray(image.convert("RGB")))
        status = "REMOVED" if row["removed"] else "kept"
        axes[row_index, 1].set_title(
            f"{row['archive_class']}/{row['archive_file']}\nd={row['distance']} ({status})", fontsize=9
        )
        for axis in axes[row_index]:
            axis.axis("off")
    figure.suptitle("12 closest APTOS / own-dataset pairs (left: APTOS, right: own)")
    figure.tight_layout()
    figure.savefig(output_dir / "duplicate_check_closest_pairs.png", dpi=110, bbox_inches="tight")
    plt.close(figure)


def plot_roc(curves: dict[str, tuple[np.ndarray, np.ndarray]], output: Path) -> None:
    figure, axis = plt.subplots(figsize=(7, 6))
    for label, (positive, score) in curves.items():
        fpr, tpr, _ = roc_curve(positive, score)
        axis.plot(fpr, tpr, label=f"{label} (AUC={roc_auc_score(positive, score):.3f})")
    axis.plot([0, 1], [0, 1], "--", color="gray")
    axis.set(
        title="Diabetic retinopathy vs not: ROC from P(diabetic_retinopathy)",
        xlabel="False positive rate (1 - specificity)",
        ylabel="True positive rate (recall)",
    )
    axis.legend(fontsize=9)
    axis.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(output, dpi=150, bbox_inches="tight")
    plt.close(figure)


def plot_recall_by_grade(results: dict[str, dict], output: Path) -> None:
    rows = []
    for label, result in results.items():
        for grade in GRADES:
            metric = result["metrics"][f"recall_grade_{grade}"]
            rows.append((label, grade, metric["value"], metric["ci95_low"], metric["ci95_high"]))
    frame = pd.DataFrame(rows, columns=["run", "grade", "value", "low", "high"])
    runs = list(results)
    width = 0.8 / len(runs)
    figure, axis = plt.subplots(figsize=(8, 5))
    for offset, run in enumerate(runs):
        part = frame[frame["run"] == run]
        x = np.arange(len(GRADES)) + (offset - (len(runs) - 1) / 2) * width
        bars = axis.bar(x, part["value"], width, label=run)
        axis.errorbar(
            x,
            part["value"],
            yerr=[part["value"] - part["low"], part["high"] - part["value"]],
            fmt="none",
            color="black",
            capsize=3,
        )
        axis.bar_label(bars, labels=[f"{v:.2f}" for v in part["value"]], fontsize=8, padding=2)
    axis.set_xticks(np.arange(len(GRADES)), [f"Grade {g}" for g in GRADES])
    axis.set(title="APTOS recall by DR grade (95% bootstrap CI)", ylabel="Recall", ylim=(0, 1.05))
    axis.legend()
    figure.tight_layout()
    figure.savefig(output, dpi=150, bbox_inches="tight")
    plt.close(figure)


def plot_grade_table(result: dict, class_names: list[str], title: str, output: Path) -> None:
    table = pd.DataFrame(result["grade_by_predicted_class"]).T.reindex(columns=class_names)
    figure, axis = plt.subplots(figsize=(8, 5))
    sns.heatmap(table, annot=True, fmt="d", cmap="Blues", ax=axis)
    axis.set(title=title, xlabel="Predicted class", ylabel="APTOS label_code (0 = no DR)")
    figure.tight_layout()
    figure.savefig(output, dpi=150, bbox_inches="tight")
    plt.close(figure)


def plot_examples(
    images: list[bytes],
    grades: np.ndarray,
    predicted_class: np.ndarray,
    probabilities: np.ndarray,
    class_names: list[str],
    image_size: int,
    seed: int,
    output: Path,
) -> None:
    """Show what the model actually received: the preprocessed 192x192 tensors."""
    dr_index = class_names.index(DR_CLASS)
    positive = grades > 0
    predicted = predicted_class == dr_index
    groups = {
        "Correct: DR found": positive & predicted,
        "Correct: no DR": ~positive & ~predicted,
        "Wrong: DR missed": positive & ~predicted,
        "Wrong: false DR": ~positive & predicted,
    }
    rng = np.random.default_rng(seed)
    figure, axes = plt.subplots(4, 4, figsize=(13, 14))
    for row, (label, mask) in enumerate(groups.items()):
        candidates = np.flatnonzero(mask)
        chosen = rng.choice(candidates, size=min(4, len(candidates)), replace=False)
        for column in range(4):
            axis = axes[row, column]
            axis.axis("off")
            if column >= len(chosen):
                continue
            index = int(chosen[column])
            tensor, _ = preprocess_bytes(tf.constant(images[index]), tf.constant(0), image_size)
            axis.imshow(tensor.numpy())
            top = int(predicted_class[index])
            axis.set_title(
                f"{label}\ngrade {grades[index]} -> {class_names[top]} ({probabilities[index, top]:.2f})",
                fontsize=8,
            )
    figure.suptitle("APTOS examples as fed to the model (192x192 after resize_with_pad)")
    figure.tight_layout()
    figure.savefig(output, dpi=110, bbox_inches="tight")
    plt.close(figure)


# --------------------------------------------------------------------------- main


def write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(json_ready(data), indent=2), encoding="utf-8")


def main() -> int:
    args = parse_args()
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    class_mapping = json.loads(args.class_names.read_text(encoding="utf-8"))
    class_names = [class_mapping[str(i)] for i in range(len(class_mapping))]
    if DR_CLASS not in class_names or NORMAL_CLASS not in class_names:
        raise SystemExit(f"STOP: unexpected class names {class_names}")
    report: dict[str, object] = {"class_names": class_names}

    # 1. Reproduce the original test result before touching APTOS.
    model_digest = sha256_file(args.model)
    report["model"] = {
        "file": relative(args.model),
        "sha256": model_digest,
        "matches_readme": model_digest == EXPECTED_MODEL_SHA256,
    }
    if model_digest != EXPECTED_MODEL_SHA256:
        raise SystemExit(f"STOP: model SHA-256 {model_digest} does not match the README.")
    manifest = pd.read_csv(args.manifest)
    own_test = manifest[manifest["split"] == "test"].sort_values("path").reset_index(drop=True)
    report["byte_preprocessing_check"] = check_bytes_preprocessing(
        own_test["path"].head(16).tolist(), args.image_size
    )
    model = None
    if not args.inspect_only:
        model = keras.models.load_model(args.model)
        own_test, own_pred, own_prob, report["reproduction"] = reproduce_original_test(
            model, args.manifest, args.image_size, args.batch_size, args.seed
        )

    # 2. Load APTOS from the parquet file and look at it next to the own dataset.
    aptos, report["aptos_source"] = load_aptos(args.parquet)
    print(f"APTOS rows: {len(aptos)}", flush=True)
    if args.save_image_figures:
        plot_sample_comparison(aptos, own_test, args.seed, output_dir / "sample_comparison.png")

    aptos_features = []
    for data in aptos["image_bytes"]:
        with Image.open(io.BytesIO(data)) as image:
            aptos_features.append(image_features(image))
    dataset_root, archive_paths = archive_image_paths(args.data_zip, args.cache_dir)
    archive_features = []
    for path in archive_paths:
        with Image.open(path) as image:
            archive_features.append(image_features(image))
    print(f"Own-dataset images hashed: {len(archive_paths)}", flush=True)

    def column(features: list[dict], key: str) -> list:
        return [item[key] for item in features]

    aptos_ratios = column(aptos_features, "ratio")
    report["shape_check"] = {
        "method": "axis-aligned ellipse fitted to the retina edge (pixels brighter than 20/255), "
        "ignoring edge points cut off by the image border; 1.0 means round. The bounding-box "
        "ratio uses only images whose whole retina is inside the frame.",
        "aptos": shape_summary(aptos_ratios, column(aptos_features, "bbox_ratio")),
        "own_dataset": shape_summary(
            column(archive_features, "ratio"), column(archive_features, "bbox_ratio")
        ),
    }
    plot_shape_histogram(
        aptos_ratios, column(archive_features, "ratio"), output_dir / "shape_ratio_histogram.png"
    )

    # 3. Remove APTOS images that also appear in the own dataset (perceptual hash).
    first_rule_min = hamming_matrix(
        np.array(column(aptos_features, "whole_hash")), np.array(column(archive_features, "whole_hash"))
    ).min(axis=1)
    aptos_crop = np.array(column(aptos_features, "crop_hash"))
    archive_crop = np.array(column(archive_features, "crop_hash"))

    # Positive controls: own images turned into fake "HF APTOS" copies.
    rng = np.random.default_rng(args.seed)
    control_index = rng.choice(len(archive_paths), size=POSITIVE_CONTROLS, replace=False)
    control_hashes = []
    for index in control_index:
        with Image.open(archive_paths[int(index)]) as image:
            control_hashes.append(crop_hash(simulate_aptos_copy(image.convert("RGB"))))
    control_distance = hamming_matrix(np.array(control_hashes), archive_crop)
    control_to_original = control_distance[np.arange(POSITIVE_CONTROLS), control_index]
    # The maximum was tried first; a few outlier controls pushed it to a value that
    # matched 86% of own images to another own image, so the 95th percentile is used.
    cutoff = int(np.quantile(control_to_original, 0.95, method="higher"))

    # False-match check: closest *other* image inside the own dataset.
    own_distance = hamming_matrix(archive_crop, archive_crop)
    np.fill_diagonal(own_distance, 10**6)
    own_nearest_other = own_distance.min(axis=1)
    del own_distance

    distance = hamming_matrix(aptos_crop, archive_crop)
    nearest = distance.argmin(axis=1)
    min_distance = distance[np.arange(len(aptos)), nearest]
    removed = min_distance <= cutoff
    pairs = pd.DataFrame(
        {
            "aptos_index": np.arange(len(aptos)),
            "label_code": aptos["label_code"].to_numpy(),
            "distance": min_distance,
            "removed": removed,
            "archive_class": [archive_paths[i].parent.name for i in nearest],
            "archive_file": [archive_paths[i].name for i in nearest],
            "archive_path_absolute": [str(archive_paths[i]) for i in nearest],
        }
    )
    pairs[removed].drop(columns=["archive_path_absolute", "removed"]).to_csv(
        output_dir / "removed_duplicates.csv", index=False
    )
    plot_duplicate_check(
        {
            "APTOS -> closest own image": min_distance,
            "Positive controls -> their original": control_to_original,
            "Own image -> closest other own image": own_nearest_other,
        },
        cutoff,
        pairs.sort_values("distance").head(12),
        aptos,
        output_dir,
        save_pairs=args.save_image_figures,
    )
    report["duplicate_check"] = {
        "first_rule_rejected": {
            "rule": f"whole-image 64-bit pHash within {FIRST_RULE_MAX_DISTANCE} bits",
            "would_remove": int(np.sum(first_rule_min <= FIRST_RULE_MAX_DISTANCE)),
            "why_rejected": "the 12 closest pairs it found were all different eyes; whole-image "
            "hashes of fundus photos mostly encode the round disc on black",
        },
        "second_cutoff_rejected": {
            "rule": "retina-crop pHash within the largest positive-control distance "
            f"({int(control_to_original.max())} bits)",
            "would_remove": int(np.sum(min_distance <= control_to_original.max())),
            "own_images_matching_another_own_image": float(
                np.mean(own_nearest_other <= control_to_original.max())
            ),
            "why_rejected": "a few outlier controls set the cut-off; at that distance most own "
            "images match some other own image, and the closest APTOS pairs are different eyes",
        },
        "rule": f"{CROP_HASH_SIZE**2}-bit pHash of the retina crop; an APTOS image is removed if "
        "any own-dataset image is within the cut-off",
        "cutoff_bits": cutoff,
        "cutoff_source": f"95th percentile of the distances between {POSITIVE_CONTROLS} positive "
        "controls (own images framed 4:3 and squashed to 224x224 PNG) and their originals",
        "positive_controls": {
            "count": POSITIVE_CONTROLS,
            "distance_to_original_median": float(np.median(control_to_original)),
            "distance_to_original_p95": cutoff,
            "distance_to_original_max": int(control_to_original.max()),
            "share_within_cutoff": float(np.mean(control_to_original <= cutoff)),
            "nearest_image_is_original": float(
                np.mean(control_distance.argmin(axis=1) == control_index)
            ),
        },
        "own_dataset_false_match_check": {
            "images": len(archive_paths),
            "closest_other_image_median": float(np.median(own_nearest_other)),
            "share_within_cutoff": float(np.mean(own_nearest_other <= cutoff)),
            "note": "includes 2 known exact-duplicate pairs and left/right eyes of one patient",
        },
        "own_dataset_images_compared": len(archive_paths),
        "own_dataset_root": relative(dataset_root),
        "aptos_images": int(len(aptos)),
        "removed": int(removed.sum()),
        "kept": int((~removed).sum()),
        "removed_by_label_code": {
            int(k): int(v)
            for k, v in pairs.loc[removed, "label_code"].value_counts().sort_index().items()
        },
        "aptos_closest_distance": {
            "min": int(min_distance.min()),
            "p1": float(np.percentile(min_distance, 1)),
            "median": float(np.median(min_distance)),
        },
    }
    print(f"Cut-off: {cutoff} bits. Removed as duplicates: {int(removed.sum())}", flush=True)

    if args.inspect_only:
        write_json(output_dir / "inspection.json", report)
        print(json.dumps(json_ready({k: report[k] for k in ("aptos_source", "shape_check", "duplicate_check")}), indent=2))
        return 0

    # 4. Evaluate. Original split: DR = positive, the other three classes = negative.
    dr_index = class_names.index(DR_CLASS)
    own_positive = own_test["class_index"].to_numpy() == dr_index
    own_normal = own_test["class_index"].to_numpy() == class_names.index(NORMAL_CLASS)
    results: dict[str, dict] = {
        "original_test_split": evaluate(
            own_positive, own_pred, own_prob, class_names, args.bootstrap, args.seed,
            normal_mask=own_normal,
        )
    }

    kept = aptos.loc[~removed].reset_index(drop=True)
    grades = kept["label_code"].to_numpy()
    aptos_positive = grades > 0
    variants = {"aptos": kept["image_bytes"].tolist()}
    if args.shape_corrected:
        kept_ratios = [ratio for ratio, drop in zip(aptos_ratios, removed) if not drop]
        variants["aptos_shape_corrected"] = [
            circularize(data, ratio) if ratio is not None else data
            for data, ratio in zip(variants["aptos"], kept_ratios)
        ]
        report["shape_correction"] = {
            "method": "each image resized (bicubic, short axis enlarged) so its fitted ellipse becomes "
            "a circle, then passed through the unchanged preprocessing",
            "images_corrected": int(sum(r is not None for r in kept_ratios)),
            "images_left_unchanged_fit_failed": int(sum(r is None for r in kept_ratios)),
        }

    curves = {"Original test split": (own_positive, own_prob[:, dr_index])}
    predictions = pd.DataFrame({"label_code": grades})
    outputs: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for name, images in variants.items():
        probabilities = model.predict(bytes_dataset(images, args.image_size, args.batch_size), verbose=0)
        predicted_class = probabilities.argmax(axis=1)
        outputs[name] = (predicted_class, probabilities)
        results[name] = evaluate(
            aptos_positive, predicted_class, probabilities, class_names, args.bootstrap, args.seed,
            grades=grades,
        )
        curves[name.replace("_", " ").replace("aptos", "APTOS")] = (aptos_positive, probabilities[:, dr_index])
        predictions[f"{name}_predicted"] = [class_names[i] for i in predicted_class]
        predictions[f"{name}_p_dr"] = probabilities[:, dr_index]
        plot_grade_table(
            results[name], class_names, f"{name}: predicted class by grade",
            output_dir / f"{name}_grade_by_class.png",
        )
        if args.save_image_figures:
            plot_examples(
                images, grades, predicted_class, probabilities, class_names, args.image_size,
                args.seed, output_dir / f"{name}_examples.png",
            )
        print(f"Evaluated {name}: {len(images)} images", flush=True)

    grade_runs = list(variants)
    if args.shape_corrected:
        # Same corrected predictions, scored only where the ellipse fit succeeded.
        fit_ok = np.array([ratio is not None for ratio in kept_ratios])
        predicted_class, probabilities = outputs["aptos_shape_corrected"]
        name = "aptos_shape_corrected_fit_ok"
        results[name] = evaluate(
            aptos_positive[fit_ok], predicted_class[fit_ok], probabilities[fit_ok], class_names,
            args.bootstrap, args.seed, grades=grades[fit_ok],
        )
        curves["APTOS shape corrected (fit OK only)"] = (
            aptos_positive[fit_ok], probabilities[fit_ok, dr_index]
        )
        plot_grade_table(
            results[name], class_names, f"{name}: predicted class by grade",
            output_dir / f"{name}_grade_by_class.png",
        )
        predictions["shape_fit_ok"] = fit_ok
        grade_runs.append(name)
        print(f"Evaluated {name}: {int(fit_ok.sum())} images", flush=True)

    predictions.insert(0, "aptos_index", np.flatnonzero(~removed))
    predictions.to_csv(output_dir / "aptos_predictions.csv", index=False)
    plot_roc(curves, output_dir / "roc_dr.png")
    plot_recall_by_grade(
        {name: results[name] for name in grade_runs}, output_dir / "recall_by_grade.png"
    )

    report["decision_rule"] = (
        "positive = top (argmax) class is diabetic_retinopathy; ROC-AUC uses P(diabetic_retinopathy)"
    )
    report["bootstrap"] = {
        "resamples": args.bootstrap,
        "seed": args.seed,
        "interval": "95% percentile, images resampled with replacement",
    }
    report["results"] = results
    write_json(output_dir / "metrics.json", report)
    print(json.dumps(json_ready(results), indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
