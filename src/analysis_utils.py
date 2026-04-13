from __future__ import annotations

import json
import random
import shutil
import time
from pathlib import Path
from typing import Any, Callable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from src.metrics import greedy_match


def compute_split_indices(dataset_size: int, seed: int) -> tuple[list[int], list[int]]:
    indices = list(range(dataset_size))
    random.Random(seed).shuffle(indices)
    test_size = min(50, max(20, dataset_size // 4))
    return indices[:-test_size], indices[-test_size:]


def extract_boxes_from_mask(mask_path: str | Path) -> np.ndarray:
    mask = np.array(Image.open(mask_path))
    obj_ids = np.unique(mask)
    obj_ids = obj_ids[obj_ids != 0]
    masks = mask == obj_ids[:, None, None]
    boxes = []
    for object_mask in masks:
        pos = np.where(object_mask)
        xmin = np.min(pos[1])
        xmax = np.max(pos[1])
        ymin = np.min(pos[0])
        ymax = np.max(pos[0])
        boxes.append([xmin, ymin, xmax, ymax])
    return np.asarray(boxes, dtype=np.float32)


def collect_dataset_statistics(dataset_root: str | Path) -> dict[str, list[float]]:
    dataset_root = Path(dataset_root)
    mask_paths = sorted((dataset_root / "PedMasks").glob("*.png"))
    boxes_per_image = []
    box_areas = []
    aspect_ratios = []

    for mask_path in mask_paths:
        boxes = extract_boxes_from_mask(mask_path)
        boxes_per_image.append(int(len(boxes)))
        for xmin, ymin, xmax, ymax in boxes.tolist():
            width = max(float(xmax - xmin), 1.0)
            height = max(float(ymax - ymin), 1.0)
            box_areas.append(width * height)
            aspect_ratios.append(width / height)

    return {
        "boxes_per_image": boxes_per_image,
        "box_areas": box_areas,
        "aspect_ratios": aspect_ratios,
    }


def evaluate_predictions(
    predictions: list[dict[str, Any]],
    targets: list[dict[str, Any]],
    score_threshold: float,
    iou_threshold: float = 0.5,
) -> dict[str, Any]:
    total_tp = 0
    total_fp = 0
    total_fn = 0
    matched_ious: list[float] = []
    image_rows = []
    score_values: list[float] = []

    for prediction, target in zip(predictions, targets):
        boxes = prediction["boxes"]
        scores = prediction["scores"]
        keep = scores >= score_threshold
        pred_boxes = boxes[keep]
        pred_scores = scores[keep]
        gt_boxes = target["boxes"]

        matches = greedy_match(pred_boxes, gt_boxes, iou_threshold=iou_threshold)
        tp = len(matches)
        fp = int(pred_boxes.shape[0] - tp)
        fn = int(gt_boxes.shape[0] - tp)

        total_tp += tp
        total_fp += fp
        total_fn += fn
        matched_ious.extend(matches)
        score_values.extend(pred_scores.tolist())
        image_rows.append(
            {
                "gt_count": int(gt_boxes.shape[0]),
                "pred_count": int(pred_boxes.shape[0]),
                "matched_count": tp,
                "mean_iou": round(sum(matches) / len(matches), 4) if matches else 0.0,
            }
        )

    precision = total_tp / max(total_tp + total_fp, 1)
    recall = total_tp / max(total_tp + total_fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-8)

    return {
        "score_threshold": score_threshold,
        "iou_threshold": iou_threshold,
        "true_positive": total_tp,
        "false_positive": total_fp,
        "false_negative": total_fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "mean_iou": round(sum(matched_ious) / len(matched_ious), 4) if matched_ious else 0.0,
        "image_rows": image_rows,
        "matched_ious": matched_ious,
        "score_values": score_values,
    }


def evaluate_threshold_sweep(
    predictions: list[dict[str, Any]],
    targets: list[dict[str, Any]],
    thresholds: list[float],
    iou_threshold: float = 0.5,
) -> list[dict[str, Any]]:
    return [
        evaluate_predictions(predictions, targets, score_threshold=threshold, iou_threshold=iou_threshold)
        for threshold in thresholds
    ]


def save_threshold_metrics_curve(rows: list[dict[str, Any]], output_path: str | Path) -> Path:
    thresholds = [row["score_threshold"] for row in rows]
    plt.figure(figsize=(9, 5.5))
    for metric in ("precision", "recall", "f1", "mean_iou"):
        plt.plot(thresholds, [row[metric] for row in rows], marker="o", label=metric)
    plt.xlabel("Score Threshold")
    plt.ylabel("Metric Value")
    plt.title("Threshold vs Detection Metrics")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    output_path = Path(output_path)
    plt.savefig(output_path, dpi=160)
    plt.close()
    return output_path


def save_iou_histogram(ious: list[float], output_path: str | Path, title: str) -> Path:
    plt.figure(figsize=(8, 5))
    plt.hist(ious or [0.0], bins=10, color="#2f6fed", edgecolor="white")
    plt.xlabel("IoU")
    plt.ylabel("Count")
    plt.title(title)
    plt.grid(alpha=0.2)
    plt.tight_layout()
    output_path = Path(output_path)
    plt.savefig(output_path, dpi=160)
    plt.close()
    return output_path


def save_score_histogram(scores: list[float], output_path: str | Path, title: str) -> Path:
    plt.figure(figsize=(8, 5))
    plt.hist(scores or [0.0], bins=12, color="#ff7f0e", edgecolor="white")
    plt.xlabel("Confidence Score")
    plt.ylabel("Count")
    plt.title(title)
    plt.grid(alpha=0.2)
    plt.tight_layout()
    output_path = Path(output_path)
    plt.savefig(output_path, dpi=160)
    plt.close()
    return output_path


def save_prediction_count_scatter(image_rows: list[dict[str, Any]], output_path: str | Path, title: str) -> Path:
    gt_counts = [row["gt_count"] for row in image_rows]
    pred_counts = [row["pred_count"] for row in image_rows]
    plt.figure(figsize=(6, 6))
    plt.scatter(gt_counts, pred_counts, alpha=0.75, color="#1f9d55")
    max_axis = max(gt_counts + pred_counts + [1])
    plt.plot([0, max_axis], [0, max_axis], linestyle="--", color="gray", label="ideal")
    plt.xlabel("Ground Truth Boxes")
    plt.ylabel("Predicted Boxes")
    plt.title(title)
    plt.legend()
    plt.grid(alpha=0.2)
    plt.tight_layout()
    output_path = Path(output_path)
    plt.savefig(output_path, dpi=160)
    plt.close()
    return output_path


def save_dataset_stat_histograms(stats: dict[str, list[float]], output_dir: str | Path) -> dict[str, str]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = {}

    plt.figure(figsize=(8, 5))
    plt.hist(stats["boxes_per_image"], bins=min(12, max(len(set(stats["boxes_per_image"])), 4)), color="#8e44ad", edgecolor="white")
    plt.xlabel("Boxes per Image")
    plt.ylabel("Image Count")
    plt.title("Dataset Pedestrian Count Distribution")
    plt.grid(alpha=0.2)
    plt.tight_layout()
    path = output_dir / "dataset_boxes_per_image.png"
    plt.savefig(path, dpi=160)
    plt.close()
    outputs["boxes_per_image"] = str(path)

    plt.figure(figsize=(8, 5))
    plt.hist(stats["box_areas"], bins=20, color="#d35400", edgecolor="white")
    plt.xlabel("Bounding Box Area (pixels)")
    plt.ylabel("Box Count")
    plt.title("Dataset Bounding Box Area Distribution")
    plt.grid(alpha=0.2)
    plt.tight_layout()
    path = output_dir / "dataset_box_area_hist.png"
    plt.savefig(path, dpi=160)
    plt.close()
    outputs["box_areas"] = str(path)

    plt.figure(figsize=(8, 5))
    plt.hist(stats["aspect_ratios"], bins=20, color="#16a085", edgecolor="white")
    plt.xlabel("Aspect Ratio (width / height)")
    plt.ylabel("Box Count")
    plt.title("Dataset Bounding Box Aspect Ratio Distribution")
    plt.grid(alpha=0.2)
    plt.tight_layout()
    path = output_dir / "dataset_box_aspect_ratio_hist.png"
    plt.savefig(path, dpi=160)
    plt.close()
    outputs["aspect_ratios"] = str(path)

    return outputs


def time_callable(fn: Callable[[], Any], repeats: int = 10, warmup: int = 1) -> dict[str, float]:
    for _ in range(warmup):
        fn()

    durations = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        durations.append(time.perf_counter() - start)

    avg = sum(durations) / max(len(durations), 1)
    return {
        "mean_seconds": avg,
        "mean_milliseconds": avg * 1000.0,
        "repeats": repeats,
    }


def save_model_comparison_chart(rows: list[dict[str, Any]], output_path: str | Path) -> Path:
    df = pd.DataFrame(rows)
    metrics = ["precision", "recall", "f1", "mean_iou"]
    fig, axes = plt.subplots(1, len(metrics), figsize=(15, 4.5))
    for ax, metric in zip(axes, metrics):
        ax.bar(df["model"], df[metric], color=["#2f6fed", "#ff7f0e"])
        ax.set_title(metric)
        ax.set_ylim(0, 1.05)
        ax.grid(axis="y", alpha=0.2)
    fig.suptitle("Model Metric Comparison")
    fig.tight_layout()
    output_path = Path(output_path)
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
    return output_path


def save_inference_time_chart(rows: list[dict[str, Any]], output_path: str | Path) -> Path:
    df = pd.DataFrame(rows)
    plt.figure(figsize=(6.5, 4.5))
    plt.bar(df["model"], df["mean_milliseconds"], color=["#2f6fed", "#ff7f0e"])
    plt.ylabel("Mean Inference Time per Image (ms)")
    plt.title("Inference Speed Comparison")
    plt.grid(axis="y", alpha=0.2)
    plt.tight_layout()
    output_path = Path(output_path)
    plt.savefig(output_path, dpi=160)
    plt.close()
    return output_path


def write_json(data: dict[str, Any], output_path: str | Path) -> Path:
    output_path = Path(output_path)
    output_path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return output_path


def rebuild_dir(path: str | Path) -> Path:
    path = Path(path)
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)
    return path
