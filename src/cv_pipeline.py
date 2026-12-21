"""HW2 A2: data audit, visual analysis, reproducible YOLO experiments and final test.

Official AP metrics come from Ultralytics. Error categories below are a separate
diagnostic at a validation-selected confidence threshold, not a second AP implementation.
Importing this module never starts training, downloads weights or evaluates test.
"""
from __future__ import annotations

import copy
import hashlib
import importlib.metadata
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent/".mplconfig"))
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from PIL import Image, ImageOps
from matplotlib.patches import Rectangle

NAMES = ["pedestrian_crossing", "priority_road", "give_way", "speed_limit"]
COLORS = ["#0072B2", "#E69F00", "#009E73", "#CC79A7"]
ORIGINS = {"human_manual", "human_verified_preannotation", "existing"}
ULTRALYTICS_VERSION = "8.4.236"


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def file_hash(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()


def read_yolo(path, prediction=False):
    """Read strict GT or exported predictions, including zero-area predicted boxes.

    GT must exist, even for negatives. Missing prediction TXT means no detections.
    Keep degenerate predictions: at the operating threshold they are unmatched FPs,
    rather than grounds to reject a completed validation or silently improve its score.
    """
    path = Path(path)
    columns = 6 if prediction else 5
    if not path.exists():
        if prediction:
            return np.empty((0, columns), dtype=float)
        raise ValueError(f"Нет файла разметки: {path}. Пустой TXT и отсутствующий TXT имеют разный смысл.")
    rows = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != columns:
            raise ValueError(f"{path}:{line_number}: нужно {columns} чисел, получено {len(fields)}")
        values = list(map(float, fields))
        cls, cx, cy, width, height = values[:5]
        if not all(math.isfinite(x) for x in values):
            raise ValueError(f"{path}:{line_number}: NaN или бесконечность")
        if cls != int(cls) or not 0 <= int(cls) < len(NAMES):
            raise ValueError(f"{path}:{line_number}: неверный class_id")
        if prediction:
            # Clipping to image borders can produce zero-area predictions. Text
            # export can also round coordinates slightly outside [0, 1]. Neither
            # case should invalidate GT or discard a model's false positive.
            tolerance = 2e-6
            if not all(-tolerance <= x <= 1 + tolerance for x in values[1:5]):
                raise ValueError(f"{path}:{line_number}: неверные координаты предсказания: {values[1:5]}")
            values[1:5] = [min(1.0, max(0.0, x)) for x in values[1:5]]
        elif not (0 <= cx <= 1 and 0 <= cy <= 1 and 0 < width <= 1 and 0 < height <= 1):
            raise ValueError(f"{path}:{line_number}: неверные нормированные координаты: {values[1:5]}")
        if not prediction and (min(cx-width/2, cy-height/2) < -2e-6 or max(cx+width/2, cy+height/2) > 1+2e-6):
            raise ValueError(f"{path}:{line_number}: рамка выходит за изображение")
        if prediction and not 0 <= values[5] <= 1:
            raise ValueError(f"{path}:{line_number}: confidence вне [0,1]")
        rows.append(values)
    return np.asarray(rows, dtype=float).reshape(-1, columns)


def xywh_to_xyxy(rows):
    rows = np.asarray(rows, dtype=float).reshape(-1, 4)
    return np.column_stack((rows[:, 0]-rows[:, 2]/2, rows[:, 1]-rows[:, 3]/2,
                            rows[:, 0]+rows[:, 2]/2, rows[:, 1]+rows[:, 3]/2))


def iou_matrix(left, right):
    left = np.asarray(left, dtype=float).reshape(-1, 4)
    right = np.asarray(right, dtype=float).reshape(-1, 4)
    minimum = np.maximum(left[:, None, :2], right[None, :, :2])
    maximum = np.minimum(left[:, None, 2:], right[None, :, 2:])
    inter = np.maximum(maximum-minimum, 0).prod(axis=2)
    area_l = np.maximum(left[:, 2:]-left[:, :2], 0).prod(axis=1)
    area_r = np.maximum(right[:, 2:]-right[:, :2], 0).prod(axis=1)
    return inter / np.maximum(area_l[:, None]+area_r[None, :]-inter, 1e-12)


def _dhash(image):
    small = np.asarray(image.convert("L").resize((9, 8), Image.Resampling.LANCZOS))
    value = 0
    for bit in (small[:, :-1] > small[:, 1:]).ravel():
        value = (value << 1) | int(bit)
    return value


def resolve_dataset(data_dir=None, input_root="/kaggle/input", work_root="/kaggle/working/hw2"):
    if data_dir:
        root = Path(data_dir)
        if not (root / "data.yaml").exists():
            raise FileNotFoundError(f"Нет data.yaml в {root}")
        return root.resolve()
    candidates = sorted(Path(input_root).rglob("data.yaml"))
    if len(candidates) != 1:
        raise ValueError("Укажи DATA_DIR явно. Найденные data.yaml:\n" + "\n".join(map(str, candidates)))
    return candidates[0].parent.resolve()


def audit_dataset(root, out, imgsz=640, strict=True, allow_balance_warnings=False):
    """Validate integrity; optionally permit only balance deviations for baseline training.

    Missing classes, bad labels, leakage and provenance errors are always fatal.
    Assignment balance deviations remain visible with final evaluation results.
    """
    import cv2
    root, out = Path(root).resolve(), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    config = yaml.safe_load((root / "data.yaml").read_text(encoding="utf-8-sig"))
    raw_names = config.get("names")
    names = [raw_names[i] if i in raw_names else raw_names[str(i)] for i in range(len(raw_names))] if isinstance(raw_names, dict) else raw_names
    if names != NAMES:
        raise ValueError(f"Порядок классов должен быть {NAMES}; в YAML: {names}")
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {"items": []}
    items = manifest.get("items", [])
    if len({x["image"] for x in items}) != len(items):
        raise ValueError("В manifest повторяются пути изображений")
    metadata = {x["image"]: x for x in items}
    review_path = root / "duplicate_review.json"
    duplicate_reviews = json.loads(review_path.read_text(encoding="utf-8")).get("items", []) if review_path.exists() else []
    reviewed_distinct = {
        frozenset([x.get("sha256_a"), x.get("sha256_b")]): x.get("reason", "")
        for x in duplicate_reviews
        if x.get("decision") == "different_images" and x.get("reason", "").strip()
        and len(x.get("sha256_a", "")) == 64 and len(x.get("sha256_b", "")) == 64
        and x.get("sha256_a") != x.get("sha256_b")
    }
    issues, warnings, images, boxes, fingerprints = [], [], [], [], []
    if not metadata:
        issues.append("Нет manifest.json с происхождением, группами съёмок и режимом разметки.")
    extensions = {".jpg", ".jpeg", ".png", ".webp"}
    for split in ["train", "val", "test"]:
        paths = sorted(p for p in (root / "images" / split).glob("*") if p.suffix.lower() in extensions)
        if not paths:
            issues.append(f"Пустая часть: {split}")
        image_stems = {p.stem for p in paths}
        orphan = [p.name for p in (root / "labels" / split).glob("*.txt") if p.stem not in image_stems]
        if orphan:
            issues.append(f"{split}: TXT без изображения: {orphan[:5]}")
        for path in paths:
            rel = path.relative_to(root).as_posix()
            label = root / "labels" / split / (path.stem + ".txt")
            rows = read_yolo(label)
            try:
                with Image.open(path) as source:
                    orientation = source.getexif().get(274, 1)
                    if orientation in range(2, 9):
                        issues.append(f"EXIF-поворот не нормализован до разметки: {rel}")
                    elif orientation not in (None, 0, 1):
                        issues.append(f"Неизвестный EXIF Orientation={orientation}: {rel}")
                    image = source.convert("RGB")
                    image.load()
                    width, height = image.size
                    gray = np.asarray(image.convert("L"))
                    blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())
                    dhash = _dhash(image)
            except Exception as error:
                raise ValueError(f"Повреждено изображение {path}") from error
            meta = metadata.get(rel, {})
            origin = meta.get("annotation_origin", "unknown")
            group = meta.get("group_id", "")
            if not meta or not group:
                issues.append(f"Нет исходной группы в manifest: {rel}")
            if origin not in ORIGINS:
                issues.append(f"Неизвестный режим разметки {origin}: {rel}")
            if split != "train" and origin == "existing":
                issues.append(f"Готовая чужая разметка попала в {split}: {rel}")
            if split == "test" and origin != "human_manual":
                issues.append(f"Test должен быть размечен вручную без предразметки: {rel}")
            if split not in meta.get("allowed_splits", ["train", "val", "test"]):
                issues.append(f"Нарушен allowed_splits: {rel}")
            digest = file_hash(path)
            if meta.get("sha256") and meta["sha256"] != digest:
                issues.append(f"Изображение изменилось после подготовки: {rel}")
            fingerprints.append((rel, digest, file_hash(label)))
            record = {"image": str(path), "label": str(label), "relative_image": rel,
                      "stem": path.stem, "split": split, "width": width, "height": height,
                      "negative": len(rows) == 0, "objects": len(rows), "rows": rows,
                      "source_group": group, "annotation_origin": origin, "sha256": digest,
                      "dhash": dhash, "brightness": float(gray.mean()), "blur_score": blur}
            images.append(record)
            gain = min(imgsz/width, imgsz/height)
            for row in rows:
                cls, cx, cy, bw, bh = row
                boxes.append({"image": str(path), "split": split, "class_id": int(cls), "class": NAMES[int(cls)],
                              "cx": cx, "cy": cy, "relative_width": bw, "relative_height": bh,
                              "width_at_imgsz": bw*width*gain, "height_at_imgsz": bh*height*gain,
                              "area_relative": bw*bh, "source_group": group})
    frame = pd.DataFrame(images)
    if frame.empty:
        raise ValueError("Изображения не найдены")
    repeated_stems = frame[frame.duplicated("stem", keep=False)]
    if len(repeated_stems):
        issues.append("Неуникальные имена без расширения; добавь префиксы исходных съёмок.")
    duplicated = frame[frame.duplicated("sha256", keep=False)]
    if len(duplicated):
        issues.append(f"Есть точные дубликаты: {len(duplicated)} изображений.")
    group_leaks = frame.groupby("source_group")["split"].nunique()
    leaking = group_leaks[group_leaks > 1].index.tolist()
    if leaking:
        issues.append(f"Съёмки пересекают части: {leaking[:8]}")
    near = []
    for i, left in enumerate(images):
        for right in images[i+1:]:
            distance = (left["dhash"] ^ right["dhash"]).bit_count()
            if distance <= 4 and left["sha256"] != right["sha256"]:
                reason = reviewed_distinct.get(frozenset([left["sha256"], right["sha256"]]))
                near.append({"left": left["image"], "right": right["image"], "distance": distance,
                             "cross_split": left["split"] != right["split"],
                             "reviewed_different_images": bool(reason), "review_reason": reason})
    if any(x["cross_split"] and not x["reviewed_different_images"] for x in near):
        issues.append("Есть похожие кадры между частями: проверь near_duplicates.json визуально.")
    if near:
        warnings.append(f"Пар-кандидатов на близкие дубли: {len(near)}. Хеш не доказывает тождество.")
    box_frame = pd.DataFrame(boxes, columns=["image", "split", "class_id", "class", "cx", "cy", "relative_width", "relative_height", "width_at_imgsz", "height_at_imgsz", "area_relative", "source_group"])
    totals = box_frame["class_id"].value_counts().reindex(range(4), fill_value=0)
    balance_issues = []
    if not totals.min():
        issues.append("В датасете отсутствует один из четырёх классов.")
    elif totals.max() > 3*totals.min():
        balance_issues.append("Баланс объектов не соответствует пределу 3:1.")
    human_count = int(frame.annotation_origin.isin(["human_manual", "human_verified_preannotation"]).sum())
    if human_count < 300:
        issues.append(f"Самостоятельно размечено {human_count}; нужно минимум 300.")
    if not 500 <= len(frame) <= 800:
        issues.append(f"Изображений {len(frame)}; задание задаёт 500–800.")
    if not 0.10 <= frame.negative.mean() <= 0.15:
        balance_issues.append(f"Отрицательных {frame.negative.mean():.1%}; нужно 10–15%.")
    if allow_balance_warnings:
        warnings.extend('Для baseline разрешено отклонение: '+x for x in balance_issues)
    else:
        issues.extend(balance_issues)
    for split in ["val", "test"]:
        counts = box_frame.loc[box_frame.split == split, "class_id"].value_counts().reindex(range(4), fill_value=0)
        if not counts.min():
            issues.append(f"В {split} отсутствуют некоторые классы.")
        elif counts.min() < 20:
            warnings.append(f"В {split} менее 20 объектов некоторых классов; AP может быть нестабилен (для A2 это рекомендация).")
    source_identity = [(x["relative_image"], x["source_group"], x["annotation_origin"],
                        metadata.get(x["relative_image"], {}).get("allowed_splits")) for x in images]
    summary = {"images": len(frame), "objects": len(box_frame), "human_images": human_count,
               "images_per_split": frame.split.value_counts().to_dict(), "objects_per_class": {NAMES[i]: int(totals[i]) for i in range(4)},
               "negative_fraction": float(frame.negative.mean()), "issues": sorted(set(issues)),
               "warnings": warnings, "reviewed_distinct_pairs":sum(x["reviewed_different_images"] for x in near),
               "assignment_balance_issues":balance_issues, "allow_balance_warnings":bool(allow_balance_warnings),
               "fingerprint": canonical_hash({"files":sorted(fingerprints), "classes":names, "sources":sorted(source_identity),
                                                "duplicate_reviews":duplicate_reviews}), "imgsz_for_statistics": imgsz}
    write_json(out / "audit.json", summary)
    write_json(out / "near_duplicates.json", near)
    frame.drop(columns=["rows"]).to_csv(out / "images.csv", index=False)
    box_frame.to_csv(out / "boxes.csv", index=False)
    result = {"root": root, "images": frame, "boxes": box_frame, "summary": summary, "fingerprint": summary["fingerprint"]}
    if strict and summary["issues"]:
        raise ValueError("Проверка датасета не пройдена:\n- " + "\n- ".join(summary["issues"]) + f"\nПолный отчёт: {out/'audit.json'}")
    return result


def _finish_plot(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.show()
    plt.close(fig)


def plot_dataset(audit, out):
    out = Path(out)
    images, boxes = audit["images"], audit["boxes"]
    fig, axes = plt.subplots(1, 3, figsize=(18, 4.5))
    images.groupby(["split", "negative"]).size().unstack(fill_value=0).reindex(["train", "val", "test"], fill_value=0).rename(columns={False: "with target objects", True: "negative"}).plot.bar(stacked=True, ax=axes[0], rot=0)
    axes[0].set(title="Images and negative examples", ylabel="Images", xlabel="Split")
    table = pd.crosstab(boxes["class"], boxes["split"]).reindex(index=NAMES, columns=["train", "val", "test"], fill_value=0).fillna(0)
    table.plot.bar(ax=axes[1], rot=25)
    axes[1].set(title="Objects by class and split", ylabel="Bounding boxes", xlabel="Class")
    for split in ["train", "val", "test"]:
        subset = images[images.split == split]
        axes[2].scatter(subset.width, subset.height, s=18, alpha=.5, label=split)
    axes[2].set(title="Image resolution", xlabel="Width, px", ylabel="Height, px")
    axes[2].legend()
    _finish_plot(fig, out / "01_dataset_counts.png")
    fig, axes = plt.subplots(1, 3, figsize=(18, 4.5))
    if len(boxes):
        small_side = np.minimum(boxes.width_at_imgsz, boxes.height_at_imgsz)
        axes[0].hist(small_side, bins=35, color="#0072B2")
        axes[0].axvline(10, color="red", ls="--", label="10 px")
        axes[0].set(title=f"Smallest box side after letterbox to {audit['summary']['imgsz_for_statistics']}", xlabel="Pixels", ylabel="Objects")
        axes[0].legend()
        axes[1].hist2d(boxes.cx, boxes.cy, bins=24, range=[[0,1],[0,1]], cmap="magma")
        axes[1].set_xlim(0,1)
        axes[1].set_ylim(1,0)
        axes[1].set(title="Object centres", xlabel="Normalised x", ylabel="Normalised y")
        axes[2].scatter(boxes.relative_width, boxes.relative_height, alpha=.35, s=13)
        axes[2].set(title="Bounding-box shapes", xlabel="Relative width", ylabel="Relative height")
    _finish_plot(fig, out / "02_object_sizes_and_positions.png")
    fig, axes = plt.subplots(1, 3, figsize=(18, 4.5))
    axes[0].hist(images.brightness, bins=30)
    axes[0].set(title="Brightness", xlabel="Mean grayscale, 0–255", ylabel="Images")
    axes[1].hist(np.log1p(images.blur_score), bins=30)
    axes[1].set(title="Sharpness diagnostic", xlabel="log(1 + Laplacian variance)")
    images.source_group.value_counts().head(15).plot.bar(ax=axes[2], rot=70)
    axes[2].set(title="Largest capture groups", ylabel="Images", xlabel="Group")
    _finish_plot(fig, out / "03_quality_and_sources.png")
    return table


def draw_boxes(ax, path, rows, title, confidence=None, show_indices=False):
    with Image.open(path) as source:
        image = source.convert("RGB")
        width, height = image.size
        ax.imshow(image)
    for index, row in enumerate(rows):
        cls, cx, cy, bw, bh = row[:5]
        x, y = (cx-bw/2)*width, (cy-bh/2)*height
        color = COLORS[int(cls)]
        ax.add_patch(Rectangle((x, y), bw*width, bh*height, fill=False, lw=2, edgecolor=color))
        caption = NAMES[int(cls)]
        if show_indices:
            caption = f"#{index} " + caption
        if confidence is not None:
            caption += f" {confidence[index]:.2f}"
        ax.text(x, max(y-2, 0), caption, fontsize=8, color="#111111", va="bottom", bbox={"facecolor":"white", "edgecolor":color, "alpha":.9, "pad":1})
    ax.set_title(title, fontsize=10)
    ax.axis("off")


def show_ground_truth(audit, out, split="train", count=12, seed=42):
    candidates = audit["images"].query("split == @split")
    candidates = candidates.sample(min(count, len(candidates)), random_state=seed)
    if candidates.empty:
        return
    fig, axes = plt.subplots(math.ceil(len(candidates)/3), 3, figsize=(18, 4*math.ceil(len(candidates)/3)), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (_, row) in zip(axes.ravel(), candidates.iterrows()):
        draw_boxes(ax, row.image, row.rows, f"{Path(row.image).name}\n{row.source_group}")
    _finish_plot(fig, Path(out) / f"ground_truth_{split}.png")


def show_near_duplicates(audit_dir, out, count=8):
    pairs = json.loads((Path(audit_dir)/"near_duplicates.json").read_text(encoding="utf-8"))[:count]
    if not pairs:
        print("Близкие дубли по dHash не найдены.")
        return
    fig, axes = plt.subplots(len(pairs), 2, figsize=(14, 4*len(pairs)), squeeze=False)
    for row_axes, pair in zip(axes, pairs):
        for ax, side in zip(row_axes, ["left", "right"]):
            draw_boxes(ax, pair[side], [], f"dHash={pair['distance']}, cross_split={pair['cross_split']}\n{Path(pair[side]).name}")
    _finish_plot(fig, Path(out)/"near_duplicate_review.png")


BASE_SPEC = {
    "model": "yolo11n", "pretrained": True, "epochs": 75, "patience": 15,
    "imgsz": 640, "batch": 8, "seed": 42, "workers": 2,
    "optimizer": "AdamW", "lr0": .001, "lrf": .01, "cos_lr": False,
    "warmup_epochs": 3.0, "mosaic": 1.0, "mixup": 0.0,
    "hsv_h": .015, "hsv_s": .7, "hsv_v": .4, "degrees": 0.0,
    "translate": .1, "scale": .5, "fliplr": 0.0, "flipud": 0.0,
    "close_mosaic": 10, "freeze": 0, "amp": True,
}


def environment_report(out):
    import platform
    import torch
    packages = {}
    for package in ["ultralytics", "torch", "torchvision", "numpy", "pandas", "matplotlib", "opencv-python", "onnx", "onnxruntime"]:
        try:
            packages[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            pass
    report = {"python": sys.version, "platform": platform.platform(), "packages": packages,
              "cuda_available": torch.cuda.is_available(), "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
    write_json(Path(out)/"environment.json", report)
    freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True, check=True)
    (Path(out)/"requirements_frozen.txt").write_text(freeze.stdout, encoding="utf-8")
    return report


def require_training_environment(device=0, allow_cpu=False):
    import torch
    version = importlib.metadata.version("ultralytics")
    if version != ULTRALYTICS_VERSION:
        raise RuntimeError(f"Ожидается ultralytics=={ULTRALYTICS_VERSION}, установлена {version}. Перезапусти ячейку установки.")
    if not allow_cpu and (str(device) == "cpu" or not torch.cuda.is_available()):
        raise RuntimeError("Для обучения включи GPU в Kaggle. Анализ данных можно выполнять на CPU.")


def nested_train_order(audit, seed=42):
    records = audit["images"].query("split == 'train'").to_dict("records")
    rng = random.Random(seed)
    rng.shuffle(records)
    selected, remaining_classes = [], set(range(4))
    while remaining_classes:
        candidates = [(len(remaining_classes & set(x["rows"][:, 0].astype(int))), i) for i, x in enumerate(records)]
        if not candidates or max(candidates)[0] == 0:
            raise ValueError("В train отсутствует один из классов")
        _, index = max(candidates, key=lambda x: (x[0], -x[1]))
        record = records.pop(index)
        selected.append(record)
        remaining_classes -= set(record["rows"][:, 0].astype(int))
    negatives = [i for i, x in enumerate(records) if len(x["rows"]) == 0]
    if negatives:
        selected.append(records.pop(negatives[0]))
    return selected + records


def runtime_yaml(audit, directory, fraction=1.0, seed=42):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    order = nested_train_order(audit, seed)
    number = max(4, int(round(len(order)*fraction)))
    selected = order[:number]
    classes = {int(row[0]) for item in selected for row in item["rows"]}
    if classes != set(range(4)):
        raise ValueError("Подвыборка train не покрывает все классы")
    text_path = directory / f"train_{fraction:.2f}_seed{seed}.txt"
    text_path.write_text("\n".join(x["image"] for x in selected)+"\n", encoding="utf-8")
    target = directory / f"data_{fraction:.2f}_seed{seed}.yaml"
    root = audit["root"]
    config = {"path": str(root), "train": str(text_path.resolve()), "val": str(root/"images"/"val"),
              "test": str(root/"images"/"test"), "names": {i: name for i, name in enumerate(NAMES)}}
    target.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return target, len(selected)


def metric_tables(metrics):
    box = metrics.box
    evaluated = list(map(int, np.asarray(box.ap_class_index)))
    records = []
    for cls, name in enumerate(NAMES):
        if cls in evaluated:
            i = evaluated.index(cls)
            p, r = float(box.p[i]), float(box.r[i])
            ap50, ap = float(box.ap50[i]), float(box.ap[i])
        else:
            p = r = ap50 = ap = None
        records.append({"class_id": cls, "class": name, "precision_ultralytics_maxF1": p,
                        "recall_ultralytics_maxF1": r, "AP50": ap50, "AP50_95": ap})
    summary = {"mAP50": float(box.map50), "mAP50_95": float(box.map),
               "precision_ultralytics_maxF1": float(box.mp), "recall_ultralytics_maxF1": float(box.mr)}
    return summary, pd.DataFrame(records)


def validation_threshold(metrics, default=.25):
    box = metrics.box
    curves, x = np.asarray(getattr(box, "f1_curve", [])), np.asarray(getattr(box, "px", []))
    if curves.ndim == 2 and curves.shape[0] and curves.shape[1] == len(x) and len(x):
        values = curves.mean(axis=0)
        if np.isfinite(values).all() and values.max() > 0:
            return float(np.clip(x[int(values.argmax())], .01, .95)), "maximum mean F1 on validation, clipped to [0.01,0.95]"
    return default, "fixed fallback 0.25: no usable validation F1 curve"


def evaluate_checkpoint(weights, data_yaml, parent, tag, split="val", imgsz=640, batch=8, device=0):
    from ultralytics import YOLO
    parent = Path(parent)
    parent.mkdir(parents=True, exist_ok=True)
    candidate, attempt = parent/tag, 1
    while candidate.exists():
        attempt += 1
        candidate = parent/f"{tag}_attempt{attempt}"
    model = YOLO(str(weights))
    actual = {}
    model.add_callback("on_val_end", lambda validator: actual.update(directory=str(validator.save_dir)))
    metrics = model.val(data=str(data_yaml), split=split, imgsz=imgsz, batch=batch, device=device,
                        workers=2, conf=.001, iou=.7, max_det=300, augment=False,
                        plots=True, save_txt=True, save_conf=True, save_json=False,
                        project=str(parent.resolve()), name=candidate.name, exist_ok=False, verbose=True)
    # DetMetrics in the pinned release has no save_dir attribute. The validator owns it.
    directory = Path(actual.get("directory", str(candidate.resolve())))
    if not directory.exists():
        raise RuntimeError("Валидатор не создал ожидаемую папку результатов")
    summary, table = metric_tables(metrics)
    threshold, method = validation_threshold(metrics) if split == "val" else (None, "not selected on test")
    result = {**summary, "split": split, "directory": str(directory), "weights": str(weights),
              "weights_sha256": file_hash(weights), "imgsz": imgsz, "batch": batch,
              "candidate_confidence_floor": .001, "nms_iou": .7, "speed_ms": {k:float(v) for k,v in metrics.speed.items()},
              "operating_confidence": threshold, "threshold_method": method}
    table.to_csv(directory/"per_class_official.csv", index=False)
    write_json(directory/"metrics_summary.json", result)
    return result


def all_records(work):
    result = []
    for path in sorted((Path(work)/"runs").glob("*/run_record.json")):
        row = json.loads(path.read_text(encoding="utf-8"))
        if row.get("status") == "complete":
            result.append(row)
    return result


def train_experiment(audit, work, run_id, spec=None, fraction=1.0, phase="baseline", device=0,
                     weights_dir=None, allow_cpu=False, resume_incomplete=True, checkpoint_callback=None):
    if audit["summary"]["issues"]:
        raise ValueError("Сначала исправь все ошибки аудита датасета")
    require_training_environment(device, allow_cpu)
    import torch
    from ultralytics import YOLO
    from ultralytics.utils import SETTINGS
    SETTINGS.update({"sync": False, "wandb": False, "mlflow": False, "clearml": False, "comet": False})
    config = {**BASE_SPEC, **(spec or {})}
    work = Path(work).resolve()
    run = work/"runs"/run_id
    signature = canonical_hash({"dataset": audit["fingerprint"], "spec": config, "fraction": fraction,
                                "phase": phase, "ultralytics": ULTRALYTICS_VERSION, "torch":str(torch.__version__)})
    record_path = run/"run_record.json"
    previous = None
    if record_path.exists():
        previous = json.loads(record_path.read_text(encoding="utf-8"))
        if previous["signature"] != signature:
            raise ValueError(f"{run_id}: настройки/данные изменились. Используй новое имя запуска.")
        if previous.get("status") == "complete":
            if not Path(previous["best_weights"]).exists():
                raise FileNotFoundError("Не найден сохранённый best.pt. Восстанови архив результатов.")
            if file_hash(previous['best_weights']) != previous['best_weights_sha256']:
                raise ValueError('Сохранённый best.pt изменился: '+run_id)
            print(f"Повторное обучение пропущено: {run_id}")
            return previous
    elif run.exists() and any(run.iterdir()):
        raise ValueError(f"Непроверенный старый каталог: {run}. Выбери другое run_id.")
    run.mkdir(parents=True, exist_ok=True)
    data_yaml, train_images = runtime_yaml(audit, work/"data_views", fraction, seed=42)
    record = {"run_id": run_id, "signature": signature, "dataset_fingerprint": audit["fingerprint"],
              "phase": phase, "spec": config, "fraction": fraction, "train_images": train_images, "status": "started",
              "training_environment":{"torch":str(torch.__version__), "gpu":torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"}}
    best = run/"weights"/"best.pt"
    already_trained = previous is not None and previous.get("status") == "trained" and best.exists()
    if already_trained:
        record["status"] = "trained"
    write_json(record_path, record)
    last = run/"weights"/"last.pt"
    if already_trained:
        print(f"Обучение уже завершено; продолжается только val: {run_id}")
    elif last.exists():
        if not resume_incomplete:
            raise ValueError("Есть last.pt незавершённого запуска; разреши resume_incomplete или выбери новое имя.")
        model = YOLO(str(last))
        if checkpoint_callback:model.add_callback('on_model_save',lambda trainer:checkpoint_callback(run_id,trainer))
        epoch=(getattr(model,'ckpt',None) or {}).get('epoch')
        if epoch is not None and (epoch == -1 or epoch >= config['epochs']-1) and best.exists():
            print('Обучение checkpoint уже завершено; повторяется только val:',run_id)
        else:
            model.train(resume=True, device=device)
    else:
        if (run/"results.csv").exists():
            raise RuntimeError("Есть журнал незавершённого обучения, но нет last.pt. Восстанови checkpoint, не смешивай два обучения в одной папке.")
        model_name = config["model"]
        if config["pretrained"]:
            local = Path(weights_dir)/f"{model_name}.pt" if weights_dir else None
            model = YOLO(str(local) if local and local.exists() else f"{model_name}.pt")
        else:
            model = YOLO(f"{model_name}.yaml")
        arguments = {key:value for key,value in config.items() if key != "model"}
        if checkpoint_callback:model.add_callback('on_model_save',lambda trainer:checkpoint_callback(run_id,trainer))
        model.train(data=str(data_yaml), device=device, project=str(work/"runs"), name=run_id,
                    exist_ok=True, cache=False, deterministic=True, plots=True,
                    save=True, val=True, **arguments)
    if not best.exists():
        raise RuntimeError(f"Не создан best.pt: {run}")
    record.update({"status":"trained", "best_weights":str(best), "best_weights_sha256":file_hash(best)})
    write_json(record_path, record)
    if checkpoint_callback:checkpoint_callback(run_id,None)
    if 'model' in locals():
        del model
        import gc
        gc.collect()
        if torch.cuda.is_available():torch.cuda.empty_cache()
    evaluation = evaluate_checkpoint(best, data_yaml, run, "val_best", split="val", imgsz=config["imgsz"], batch=config["batch"], device=device)
    record.update({"status": "complete", "best_weights": str(best), "best_weights_sha256": file_hash(best), "validation": evaluation})
    write_json(record_path, record)
    return record


def baseline_noise(work):
    records = [x for x in all_records(work) if x["phase"] == "baseline" and x["fraction"] == 1]
    by_seed = {x["spec"]["seed"]: x for x in records}
    if not {42, 123} <= set(by_seed):
        raise ValueError("Сначала нужны baseline с seed=42 и seed=123")
    first, second = by_seed[42], by_seed[123]
    left = {k:v for k,v in first["spec"].items() if k != "seed"}
    right = {k:v for k,v in second["spec"].items() if k != "seed"}
    if left != right or first["dataset_fingerprint"] != second["dataset_fingerprint"]:
        raise ValueError("Для оценки шума baseline должны отличаться только seed")
    values = [first["validation"]["mAP50_95"], second["validation"]["mAP50_95"]]
    return {"seed_values": values, "mean": float(np.mean(values)), "std_sample": float(np.std(values, ddof=1)),
            "noise_threshold": abs(values[0]-values[1]), "reference_run": first["run_id"]}


def run_ladder(audit, work, baseline, device=0, weights_dir=None):
    noise = baseline_noise(work)["noise_threshold"]
    current = baseline
    changes = [("resolution", {"imgsz":1024}), ("model_size", {"model":"yolo11s"}),
               ("rotation", {"degrees":5.0}), ("cosine_lr", {"cos_lr":True})]
    table = []
    for index, (label, change) in enumerate(changes, 1):
        spec = {**current["spec"], **change}
        modified = [k for k in spec if spec[k] != current["spec"][k]]
        if len(modified) != 1:
            raise ValueError("Шаг должен менять ровно один параметр")
        candidate = train_experiment(audit, work, f"ladder_{index}_{label}", spec, phase="ladder", device=device, weights_dir=weights_dir)
        gain = candidate["validation"]["mAP50_95"] - current["validation"]["mAP50_95"]
        accepted = gain > noise
        table.append({"step":index, "change":json.dumps(change), "reference":current["run_id"], "candidate":candidate["run_id"],
                      "val_mAP50_95":candidate["validation"]["mAP50_95"], "gain":gain, "noise_threshold":noise,
                      "accepted":accepted, "seeds_in_candidate":1})
        if accepted:
            current = candidate
    frame = pd.DataFrame(table)
    frame.to_csv(Path(work)/"ladder.csv", index=False)
    write_json(Path(work)/"selected_after_ladder.json", {"run_id":current["run_id"], "dataset_fingerprint":audit["fingerprint"]})
    return current, frame


def run_required_comparisons(audit, work, selected, device=0, weights_dir=None):
    if selected["spec"].get("freeze", 0):
        raise ValueError("Для честного сравнения с нуля backbone должен быть разморожен в обеих сравниваемых конфигурациях.")
    scratch = train_experiment(audit, work, "comparison_from_scratch", {**selected["spec"], "pretrained":False},
                               phase="scratch", device=device, weights_dir=weights_dir)
    curve = []
    for fraction in [.25, .5]:
        row = train_experiment(audit, work, f"curve_{int(fraction*100)}", selected["spec"], fraction=fraction,
                               phase="data_curve", device=device, weights_dir=weights_dir)
        curve.append({"fraction":fraction, "train_images":row["train_images"], "mAP50":row["validation"]["mAP50"], "mAP50_95":row["validation"]["mAP50_95"]})
    curve.append({"fraction":1.0, "train_images":selected["train_images"], "mAP50":selected["validation"]["mAP50"], "mAP50_95":selected["validation"]["mAP50_95"]})
    table = pd.DataFrame(curve)
    table.to_csv(Path(work)/"data_curve.csv", index=False)
    return scratch, table


def plot_training(record, out):
    path = Path(record["best_weights"]).parents[1]/"results.csv"
    table = pd.read_csv(path)
    table.columns = table.columns.str.strip()
    epochs = table.epoch + int(table.epoch.min() == 0)
    fig, axes = plt.subplots(2, 3, figsize=(18, 9))
    for index, loss in enumerate(["box_loss", "cls_loss", "dfl_loss"]):
        for split in ["train", "val"]:
            column = f"{split}/{loss}"
            if column in table:
                axes[0,index].plot(epochs, table[column], label=split)
        axes[0,index].set(title=loss, xlabel="Epoch", ylabel="Loss")
        axes[0,index].legend()
    for column in ["metrics/mAP50(B)", "metrics/mAP50-95(B)"]:
        if column in table:
            axes[1,0].plot(epochs, table[column], label=column)
    axes[1,0].set(title="Validation AP", xlabel="Epoch", ylabel="AP")
    axes[1,0].legend()
    for column in ["metrics/precision(B)", "metrics/recall(B)"]:
        if column in table:
            axes[1,1].plot(epochs, table[column], label=column)
    axes[1,1].set(title="Validation precision / recall", xlabel="Epoch")
    axes[1,1].legend()
    for column in table.columns:
        if column.startswith("lr/"):
            axes[1,2].plot(epochs, table[column], label=column)
    axes[1,2].set(title="Learning-rate schedule", xlabel="Epoch", ylabel="Learning rate")
    axes[1,2].legend()
    _finish_plot(fig, Path(out)/f"training_{record['run_id']}.png")


def plot_experiments(work, out):
    records = [x for x in all_records(work) if x["phase"] != "smoke"]
    if records:
        table = pd.DataFrame([{"run":x["run_id"], "phase":x["phase"], "seed":x["spec"]["seed"], "fraction":x["fraction"],
                               "val_mAP50":x["validation"]["mAP50"], "val_mAP50_95":x["validation"]["mAP50_95"]} for x in records])
        table.to_csv(Path(work)/"experiment_summary.csv", index=False)
        fig, ax = plt.subplots(figsize=(12, max(4, len(table)*.35)))
        table.set_index("run")[["val_mAP50", "val_mAP50_95"]].plot.barh(ax=ax)
        ax.set(title="Validation experiments — test is not used", xlabel="AP")
        _finish_plot(fig, Path(out)/"experiments.png")
    curve_path = Path(work)/"data_curve.csv"
    if curve_path.exists():
        table = pd.read_csv(curve_path).sort_values("train_images")
        fig, ax = plt.subplots(figsize=(8, 5))
        for metric in ["mAP50", "mAP50_95"]:
            ax.plot(table.train_images, table[metric], "o-", label=metric)
        ax.set(title="How much training data helps", xlabel="Train images", ylabel="Validation AP")
        ax.legend()
        _finish_plot(fig, Path(out)/"learning_curve.png")


def show_saved_plots(directory):
    directory = Path(directory)
    paths = sorted({p for pattern in ["*PR_curve.png", "*F1_curve.png", "confusion_matrix*.png"] for p in directory.glob(pattern)})
    for path in paths:
        with Image.open(path) as source:
            fig, ax = plt.subplots(figsize=(11, 7))
            ax.imshow(source)
        ax.axis("off")
        ax.set_title(path.name)
        plt.show()
        plt.close(fig)


def greedy_pairs(overlaps, minimum=.5, allowed=None):
    overlaps = np.asarray(overlaps)
    mask = overlaps >= minimum
    if allowed is not None:
        mask &= allowed
    candidates = np.argwhere(mask)
    order = sorted(candidates.tolist(), key=lambda ij: overlaps[ij[0], ij[1]], reverse=True)
    used_left, used_right, pairs = set(), set(), []
    for left, right in order:
        if left not in used_left and right not in used_right:
            pairs.append((left, right))
            used_left.add(left)
            used_right.add(right)
    return pairs


def final_requirements(audit, work, selected):
    reasons = list(audit["summary"]["issues"])
    # Balance limitations remain in the report; they do not invalidate trained weights.
    if selected["phase"] not in {"baseline", "ladder"} or selected["spec"]["epochs"] < 50:
        reasons.append("Финальную модель выбирают среди полных baseline/ladder, не из smoke-check.")
    if not selected["spec"]["pretrained"] or selected["fraction"] != 1:
        reasons.append("Финальная модель должна быть дообучена с COCO на 100% train.")
    if selected["dataset_fingerprint"] != audit["fingerprint"]:
        reasons.append("Датасет изменился после обучения")
    records = [x for x in all_records(work) if x["dataset_fingerprint"] == audit["fingerprint"]]
    try:
        baseline_noise(work)
    except ValueError as error:
        reasons.append(str(error))
    if len([x for x in records if x["phase"] == "ladder"]) < 4:
        reasons.append("Не закончены четыре шага лестницы улучшений")
    for fraction in [.25, .5]:
        if not any(x["phase"] == "data_curve" and x["fraction"] == fraction and x["spec"] == selected["spec"] for x in records):
            reasons.append(f"Не готово сравнение {fraction:.0%} train для выбранной конфигурации")
    scratch_spec = {**selected["spec"], "pretrained":False}
    if not any(x["phase"] == "scratch" and x["spec"] == scratch_spec for x in records):
        reasons.append("Нет сравнения с обучением с нуля для выбранной конфигурации")
    return reasons


def final_test_once(audit, work, selected, device=0):
    """One final evaluation. Later calls reuse saved predictions and metric files."""
    work = Path(work)
    reasons = final_requirements(audit, work, selected)
    if reasons:
        raise ValueError("До финального test осталось:\n- " + "\n- ".join(reasons))
    weights = Path(selected["best_weights"])
    if file_hash(weights) != selected["best_weights_sha256"]:
        raise ValueError("Весовой файл изменился")
    sealed = {"dataset_fingerprint":audit["fingerprint"], "weights_sha256":file_hash(weights),
              "run_id":selected["run_id"], "imgsz":selected["spec"]["imgsz"],
              "confidence":selected["validation"]["operating_confidence"], "nms_iou":.7}
    signature = canonical_hash(sealed)
    receipt = work/"final"/"test_once.json"
    if receipt.exists():
        previous = json.loads(receipt.read_text(encoding="utf-8"))
        if previous["signature"] != signature:
            raise RuntimeError("Test уже был открыт для другой конфигурации. Не подбирай модель по test.")
        if previous["status"] == "complete":
            if not Path(previous["evaluation"]["directory"]).exists():
                raise FileNotFoundError("Восстанови сохранённые результаты финального test из архива.")
            print("Используются сохранённые метрики и предсказания; повторной оценки test нет.")
            return previous
        raise RuntimeError("Предыдущий финальный test прервался. Сначала разбери ошибку; автоматического повторного тестирования нет.")
    write_json(work/"final"/"dataset_limitations.json", {
        "assignment_balance_issues":audit["summary"].get("assignment_balance_issues", []),
        "negative_fraction":audit["summary"].get("negative_fraction"),
        "objects_per_class":audit["summary"].get("objects_per_class", {}),
        "dataset_fingerprint":audit["fingerprint"],
        "note":"Existing data and trained weights retained; balance deviations disclosed with final results."})
    write_json(work/"final"/"final_choice.json", {**sealed, "threshold_source":"validation only", "spec":selected["spec"]})
    state = {"signature":signature, "status":"started", "sealed":sealed}
    write_json(receipt, state)
    data_yaml, _ = runtime_yaml(audit, work/"data_views", 1.0)
    try:
        result = evaluate_checkpoint(weights, data_yaml, work/"final", "test_metrics", split="test",
                                     imgsz=selected["spec"]["imgsz"], batch=selected["spec"]["batch"], device=device)
        state.update({"status":"complete", "evaluation":result})
        write_json(receipt, state)
        return state
    except Exception as error:
        state.update({"status":"failed", "error":repr(error)})
        write_json(receipt, state)
        raise


def cached_diagnostics(audit, receipt, out, max_error_examples=20):
    """No inference: read the single final evaluation's saved normalized predictions."""
    if receipt["status"] != "complete":
        raise ValueError("Финальный test не завершён")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    threshold = receipt["sealed"]["confidence"]
    imgsz = receipt["sealed"]["imgsz"]
    directory = Path(receipt["evaluation"]["directory"])
    test = audit["images"].query("split == 'test'")
    expected_stems = set(test.stem)
    if any(p.stem not in expected_stems for p in (directory/"labels").glob("*.txt")):
        raise ValueError("В сохранённых предсказаниях есть посторонние изображения")
    confusion = np.zeros((5, 5), dtype=int)  # row=ground truth, column=prediction; 4=background
    tp, fp, fn = np.zeros(4, int), np.zeros(4, int), np.zeros(4, int)
    errors, predictions, per_size, confidences = [], {}, [], []
    for _, image in test.iterrows():
        gt = image.rows
        pred = read_yolo(directory/"labels"/(image.stem+".txt"), prediction=True)
        pred = pred[pred[:, 5] >= threshold]
        predictions[image.image] = pred
        overlaps = iou_matrix(xywh_to_xyxy(gt[:, 1:5]), xywh_to_xyxy(pred[:, 1:5]))
        same_class = gt[:, 0, None] == pred[None, :, 0]
        class_pairs = greedy_pairs(overlaps, .5, same_class)
        correct_g, correct_p = {i for i,j in class_pairs}, {j for i,j in class_pairs}
        for cls in range(4):
            tp[cls] += sum(int(gt[i, 0]) == cls for i,j in class_pairs)
            fp[cls] += sum(int(row[0]) == cls and j not in correct_p for j,row in enumerate(pred))
            fn[cls] += sum(int(row[0]) == cls and i not in correct_g for i,row in enumerate(gt))
        for j,row in enumerate(pred):
            confidences.append({"confidence":float(row[5]), "correct":j in correct_p})
        gain = min(imgsz/image.width, imgsz/image.height)
        for i,row in enumerate(gt):
            side = min(row[3]*image.width, row[4]*image.height)*gain
            per_size.append({"group":"<16 px" if side < 16 else "16–32 px" if side < 32 else ">=32 px", "detected":i in correct_g})
        pairs = greedy_pairs(overlaps, .5)
        used_g, used_p = {i for i,j in pairs}, {j for i,j in pairs}

        def event(category, g=None, p=None, overlap=None):
            errors.append({"error_id":len(errors), "image":image.image, "category_auto":category,
                           "gt_index":g, "prediction_index":p,
                           "gt_bbox_xywh":gt[g,1:5].tolist() if g is not None else None,
                           "prediction_bbox_xywh":pred[p,1:5].tolist() if p is not None else None,
                           "gt_class":NAMES[int(gt[g,0])] if g is not None else None,
                           "pred_class":NAMES[int(pred[p,0])] if p is not None else None,
                           "confidence":float(pred[p,5]) if p is not None else None,
                           "IoU":float(overlap) if overlap is not None else None,
                           "manual_review_category":"", "manual_notes":""})
        for i,j in pairs:
            confusion[int(gt[i,0]), int(pred[j,0])] += 1
            if gt[i,0] != pred[j,0]:
                event("class_confusion", i, j, overlaps[i,j])
        for i,row in enumerate(gt):
            if i not in used_g:
                confusion[int(row[0]), 4] += 1
        for j,row in enumerate(pred):
            if j not in used_p:
                confusion[4, int(row[0])] += 1
        # Localisation events explain an unmatched GT+prediction pair without double-listing it.
        for i,j in greedy_pairs(overlaps, .1, same_class):
            if i not in used_g and j not in used_p:
                event("poor_localization", i, j, overlaps[i,j])
                used_g.add(i)
                used_p.add(j)
        for i,row in enumerate(gt):
            if i not in used_g:
                side = min(row[3]*image.width, row[4]*image.height)*gain
                event("missed_small" if side < 16 else "missed_other", i)
        for j,row in enumerate(pred):
            if j not in used_p:
                event("false_positive_or_missing_GT", p=j)
    precision = tp/np.maximum(tp+fp, 1)
    recall = tp/np.maximum(tp+fn, 1)
    table = pd.DataFrame({"class":NAMES, "TP":tp, "FP":fp, "FN":fn, "precision_at_val_conf":precision,
                          "recall_at_val_conf":recall, "F1_at_val_conf":2*precision*recall/np.maximum(precision+recall, 1e-12)})
    table.to_csv(out/"per_class_at_validation_threshold.csv", index=False)
    error_table = pd.DataFrame(errors, columns=["error_id", "image", "category_auto", "gt_index", "prediction_index", "gt_bbox_xywh", "prediction_bbox_xywh", "gt_class", "pred_class", "confidence", "IoU", "manual_review_category", "manual_notes"])
    error_table.to_csv(out/"all_error_candidates.csv", index=False)
    buckets = defaultdict(list)
    for entry in errors:
        buckets[entry["category_auto"]].append(entry)
    examples, used_example_images = [], set()
    while len(examples) < min(max_error_examples,len(errors)):
        for bucket in buckets.values():
            if not bucket or len(examples) >= max_error_examples:
                continue
            index = next((i for i,x in enumerate(bucket) if x["image"] not in used_example_images),0)
            entry = bucket.pop(index)
            examples.append(entry)
            used_example_images.add(entry["image"])
    pd.DataFrame(examples, columns=error_table.columns).to_csv(out/"20_errors_for_manual_review.csv", index=False)
    write_json(out/"diagnostic_summary.json", {"confidence_from_validation":threshold, "matching_iou":.5,
               "operating_metrics_matching":"one-to-one class-aware greedy IoU; AP remains official Ultralytics AP",
               "confusion_matching":"class-agnostic greedy IoU, row=GT, column=prediction, last=background",
               "errors_available":len(errors), "review_examples":len(examples), "categories":dict(Counter(x["category_auto"] for x in errors)),
               "macro_precision_at_val_conf":float(precision.mean()), "macro_recall_at_val_conf":float(recall.mean())})
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    labels = NAMES+["background"]
    for ax, normalised in zip(axes, [False, True]):
        values = confusion/np.maximum(confusion.sum(axis=1, keepdims=True), 1) if normalised else confusion
        ax.imshow(values, cmap="Blues")
        for i in range(5):
            for j in range(5):
                ax.text(j,i,f"{values[i,j]:.2f}" if normalised else str(values[i,j]), ha="center",va="center", fontsize=9,
                        color="white" if values[i,j] > .55*max(float(values.max()),1e-9) else "black")
        ax.set_xticks(range(5), labels, rotation=40, ha="right")
        ax.set_yticks(range(5), labels)
        ax.set(xlabel="Prediction", ylabel="Ground truth", title="Row-normalised" if normalised else "Counts")
    _finish_plot(fig, out/"confusion_at_validation_threshold.png")
    official = pd.read_csv(directory/"per_class_official.csv").set_index("class")
    fig, axes = plt.subplots(1, 3, figsize=(19, 5))
    official[["AP50", "AP50_95"]].plot.bar(ax=axes[0], rot=30)
    axes[0].set(title="Official per-class AP", ylim=(0,1.05))
    table.set_index("class")[["precision_at_val_conf", "recall_at_val_conf"]].plot.bar(ax=axes[1], rot=30)
    axes[1].set(title=f"Operating point: conf={threshold:.3f}, IoU=0.5", ylim=(0,1.05))
    size_table = pd.DataFrame(per_size).groupby("group").detected.agg(["mean", "count"]).reindex(["<16 px", "16–32 px", ">=32 px"])
    size_table["mean"].plot.bar(ax=axes[2], rot=0)
    axes[2].set(title="Recall by box size at model input (diagnostic)", ylim=(0,1.05), ylabel="Recall")
    size_table.to_csv(out/"recall_by_resized_box_size.csv")
    _finish_plot(fig, out/"per_class_and_size_metrics.png")
    if confidences:
        fig, ax = plt.subplots(figsize=(8, 4))
        for correct, label in [(True, "matched correct"), (False, "unmatched / incorrect")]:
            ax.hist([x["confidence"] for x in confidences if x["correct"] == correct], bins=np.linspace(0,1,21), alpha=.6, label=label)
        ax.set(title="Prediction confidence at the fixed operating point", xlabel="Confidence", ylabel="Predictions")
        ax.legend()
        _finish_plot(fig, out/"confidence_distribution.png")
    by_path = {row.image:row for _,row in test.iterrows()}
    error_images = list(dict.fromkeys(x["image"] for x in examples))
    gallery_images = error_images[:3]
    hard = sorted([row for _,row in test.iterrows() if len(row.rows)],key=lambda row:float(np.min(row.rows[:,3]*row.rows[:,4])))
    for row in hard:
        if row.image not in gallery_images:
            gallery_images.append(row.image)
        if len(gallery_images) >= 6:
            break
    all_error_images = {x["image"] for x in errors}
    for path in test.image:
        if path not in all_error_images and path not in gallery_images:
            gallery_images.append(path)
        if len(gallery_images) >= 10:
            break
    remaining = [p for p in test.image if p not in gallery_images]
    gallery_images += remaining[:max(0, 10-len(gallery_images))]
    for offset in range(0, len(gallery_images), 5):
        batch = gallery_images[offset:offset+5]
        fig, axes = plt.subplots(len(batch), 2, figsize=(15, 4*len(batch)), squeeze=False)
        for row_axes, path in zip(axes, batch):
            row, pred = by_path[path], predictions[path]
            draw_boxes(row_axes[0], path, row.rows, f"Ground truth: {Path(path).name}", show_indices=True)
            draw_boxes(row_axes[1], path, pred, f"Prediction, conf >= {threshold:.3f}", pred[:,5], show_indices=True)
        _finish_plot(fig, out/f"test_gallery_{offset//5+1}.png")
    return table, error_table


def benchmark_and_export(selected, audit, out, gpu_device=0, repeats=30, do_onnx=False):
    import torch
    from ultralytics import YOLO
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    # Benchmark input comes from validation, never from a model-selection test run.
    path = audit["images"].query("split == 'val'").iloc[0].image
    with Image.open(path) as source:
        sample = np.asarray(source.convert("RGB"))[:, :, ::-1].copy()  # BGR for Ultralytics ndarray input

    def measure(weights, device, number):
        model = YOLO(str(weights), task="detect")
        def predict():
            return model.predict(sample, imgsz=640, batch=1, device=device, conf=.25, verbose=False)
        for _ in range(5):
            predict()
        values = []
        for _ in range(number):
            if str(device) != "cpu":
                torch.cuda.synchronize()
            start = time.perf_counter()
            predict()
            if str(device) != "cpu":
                torch.cuda.synchronize()
            values.append((time.perf_counter()-start)*1000)
        return {"mean_ms":float(np.mean(values)), "median_ms":float(np.median(values)),
                "p95_ms":float(np.quantile(values,.95)), "FPS_from_mean":float(1000/np.mean(values)), "repeats":number}
    result = {"imgsz":640, "batch":1, "scope":"in-memory end-to-end predict: preprocessing + model + NMS + Python overhead, no image file reading",
              "torch_cpu":measure(selected["best_weights"], "cpu", min(repeats, 15))}
    if torch.cuda.is_available():
        result["gpu_name"] = torch.cuda.get_device_name(int(gpu_device))
        result["torch_gpu"] = measure(selected["best_weights"], gpu_device, repeats)
    if do_onnx:
        import onnxruntime  # installation is an explicit optional notebook cell
        model = YOLO(selected["best_weights"])
        exported = Path(model.export(format="onnx", imgsz=640, batch=1, dynamic=False, simplify=False, opset=17, nms=False, device="cpu"))
        target = out/"best_640.onnx"
        shutil.copy2(exported, target)
        result["onnx_path"] = str(target)
        result["onnx_cpu"] = measure(target, "cpu", min(repeats, 15))
        result["onnx_note"] = "Export/latency check only; ONNX AP equivalence was not measured on test."
    write_json(out/"speed.json", result)
    return result


def make_video_demo(weights, video, output, confidence=.25, imgsz=640, device=0, seconds=45):
    import cv2
    from ultralytics import YOLO
    if not 30 <= seconds <= 60:
        raise ValueError("По заданию нужен фрагмент 30–60 секунд")
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise ValueError(f"Не открывается видео: {video}")
    fps = capture.get(cv2.CAP_PROP_FPS)
    count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
    if not fps or not math.isfinite(fps) or count/fps < 30:
        capture.release()
        raise ValueError("Нужно читаемое видео длительностью не меньше 30 секунд")
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    width, height = int(capture.get(3)), int(capture.get(4))
    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width,height))
    if not writer.isOpened():
        capture.release()
        raise RuntimeError("Не удалось создать видеофайл")
    model, written = YOLO(str(weights)), 0
    try:
        for _ in range(min(int(seconds*fps), int(count))):
            success, frame = capture.read()
            if not success:
                break
            result = model.predict(frame, conf=confidence, imgsz=imgsz, device=device, verbose=False)[0]
            writer.write(result.plot())
            written += 1
    finally:
        capture.release()
        writer.release()
    if written/fps < 30:
        raise RuntimeError("Полученный фрагмент короче 30 секунд")
    return {"path":str(output), "frames":written, "fps":fps, "seconds":written/fps}


def pack_results(work, output):
    work, output = Path(work).resolve(), Path(output).resolve()
    if output.is_relative_to(work):
        raise ValueError("Архив результатов должен лежать снаружи папки work")
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_STORED) as archive:
        for path in sorted(work.rglob("*")):
            if path.is_file():
                archive.write(path, path.relative_to(work).as_posix())
    return output


def restore_results(archive_path, work):
    work = Path(work).resolve()
    if work.exists() and any(work.iterdir()):
        raise ValueError("Для восстановления нужна пустая WORK-папка; существующие результаты не перезаписываются.")
    work.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive_path) as archive:
        for item in archive.infolist():
            if not (work/item.filename).resolve().is_relative_to(work):
                raise ValueError("Недопустимый путь в архиве результатов")
        archive.extractall(work)
    return work
