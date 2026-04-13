from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import warnings
from pathlib import Path

import torch
from PIL import Image

from run_experiment import ensure_dataset
from src.analysis_utils import (
    compute_split_indices,
    evaluate_predictions,
    evaluate_threshold_sweep,
    extract_boxes_from_mask,
    save_inference_time_chart,
    save_iou_histogram,
    save_model_comparison_chart,
    save_prediction_count_scatter,
    save_score_histogram,
    save_threshold_metrics_curve,
    time_callable,
    write_json,
)
from src.dataset import PennFudanDataset
from src.metrics import draw_boxes

warnings.filterwarnings("ignore", message="`torch.cuda.amp")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and compare YOLOv5 on Penn-Fudan")
    parser.add_argument("--dataset-root", type=Path, default=Path("data/PennFudanPed"))
    parser.add_argument("--repo-dir", type=Path, default=Path("external/yolov5"))
    parser.add_argument("--yolo-data-root", type=Path, default=Path("data/PennFudanYOLO"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--thresholds", type=float, nargs="+", default=[0.3, 0.5, 0.7])
    return parser.parse_args()


def _yolo_label_line(box: list[float], image_size: tuple[int, int]) -> str:
    xmin, ymin, xmax, ymax = box
    width, height = image_size
    x_center = ((xmin + xmax) / 2.0) / width
    y_center = ((ymin + ymax) / 2.0) / height
    box_width = (xmax - xmin) / width
    box_height = (ymax - ymin) / height
    return f"0 {x_center:.6f} {y_center:.6f} {box_width:.6f} {box_height:.6f}"


def prepare_yolo_dataset(dataset_root: Path, yolo_root: Path, seed: int) -> Path:
    if yolo_root.exists():
        shutil.rmtree(yolo_root)
    for split in ("train", "val"):
        (yolo_root / "images" / split).mkdir(parents=True, exist_ok=True)
        (yolo_root / "labels" / split).mkdir(parents=True, exist_ok=True)

    dataset = PennFudanDataset(dataset_root, train=False, augment=False)
    train_indices, val_indices = compute_split_indices(len(dataset), seed)
    split_map = {"train": train_indices, "val": val_indices}

    for split_name, indices in split_map.items():
        for idx in indices:
            image_path = dataset.images[idx]
            mask_path = dataset.masks[idx]
            image = Image.open(image_path).convert("RGB")
            boxes = extract_boxes_from_mask(mask_path)

            dst_image = yolo_root / "images" / split_name / image_path.name
            shutil.copy2(image_path, dst_image)

            label_path = yolo_root / "labels" / split_name / f"{image_path.stem}.txt"
            lines = [_yolo_label_line(box.tolist(), image.size) for box in boxes]
            label_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

    yaml_path = yolo_root / "dataset.yaml"
    yaml_path.write_text(
        "\n".join(
            [
                f"path: {yolo_root.resolve()}",
                "train: images/train",
                "val: images/val",
                "nc: 1",
                "names: ['pedestrian']",
                "",
            ]
        ),
        encoding="utf-8",
    )
    return yaml_path


def train_yolov5(args: argparse.Namespace, dataset_yaml: Path) -> Path:
    train_cmd = [
        sys.executable,
        "train.py",
        "--img",
        str(args.imgsz),
        "--batch",
        str(args.batch_size),
        "--epochs",
        str(args.epochs),
        "--data",
        str(dataset_yaml.resolve()),
        "--weights",
        "yolov5s.pt",
        "--device",
        args.device,
        "--project",
        str((args.output_dir / "yolov5").resolve()),
        "--name",
        "pennfudan",
        "--exist-ok",
        "--workers",
        "0",
        "--optimizer",
        "SGD",
        "--seed",
        str(args.seed),
    ]
    subprocess.run(train_cmd, cwd=args.repo_dir, check=True)
    return args.output_dir / "yolov5" / "pennfudan" / "weights" / "best.pt"


def choose_example_index(predictions: list[dict[str, torch.Tensor]], thresholds: list[float]) -> int:
    best_index = 0
    best_score = (-1, -1)
    for idx, prediction in enumerate(predictions):
        counts = [int((prediction["scores"] >= threshold).sum().item()) for threshold in thresholds]
        score = (max(counts) - min(counts), sum(counts))
        if score > best_score:
            best_index = idx
            best_score = score
    return best_index


def save_yolo_examples(
    dataset: PennFudanDataset,
    test_indices: list[int],
    predictions: list[dict[str, torch.Tensor]],
    output_dir: Path,
    thresholds: list[float],
) -> dict[str, int]:
    example_index = choose_example_index(predictions, thresholds)
    dataset_idx = test_indices[example_index]
    image_path = dataset.images[dataset_idx]
    image = Image.open(image_path).convert("RGB")
    gt_boxes = torch.tensor(extract_boxes_from_mask(dataset.masks[dataset_idx]), dtype=torch.float32)
    prediction = predictions[example_index]

    keep = prediction["scores"] >= 0.5
    pred_boxes = prediction["boxes"][keep]
    pred_scores = prediction["scores"][keep]
    gt_labels = [f"gt_{i + 1}" for i in range(len(gt_boxes))]
    pred_labels = [f"pedestrian {score:.2f}" for score in pred_scores.tolist()]

    rendered = draw_boxes(image, gt_boxes, gt_labels, color="lime")
    rendered = draw_boxes(rendered, pred_boxes, pred_labels, color="red")
    rendered.save(output_dir / "yolov5_prediction_example.png")

    panels = []
    threshold_counts = {}
    for threshold in thresholds:
        keep = prediction["scores"] >= threshold
        boxes = prediction["boxes"][keep]
        scores = prediction["scores"][keep]
        labels = [f"{score:.2f}" for score in scores.tolist()]
        panel = draw_boxes(image, boxes, labels, color="red")
        threshold_counts[f"{threshold:.1f}"] = int(boxes.shape[0])
        panels.append(panel)

    total_width = sum(panel.width for panel in panels)
    max_height = max(panel.height for panel in panels)
    merged = Image.new("RGB", (total_width, max_height), "white")
    offset = 0
    for threshold, panel in zip(thresholds, panels):
        merged.paste(panel, (offset, 0))
        offset += panel.width
    merged.save(output_dir / "yolov5_threshold_comparison.png")

    return {
        "example_index": example_index,
        "gt_count": int(gt_boxes.shape[0]),
        "pred_count": int(pred_boxes.shape[0]),
        "threshold_counts": threshold_counts,
    }


def load_yolov5_model(repo_dir: Path, weights_path: Path):
    return torch.hub.load(str(repo_dir.resolve()), "custom", path=str(weights_path.resolve()), source="local")


def main() -> None:
    args = parse_args()
    ensure_dataset(args.dataset_root)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    dataset_yaml = prepare_yolo_dataset(args.dataset_root, args.yolo_data_root, args.seed)
    best_pt = train_yolov5(args, dataset_yaml)
    model = load_yolov5_model(args.repo_dir, best_pt)
    model.conf = 0.001
    model.iou = 0.5

    dataset = PennFudanDataset(args.dataset_root, train=False, augment=False)
    _, test_indices = compute_split_indices(len(dataset), args.seed)

    predictions = []
    targets = []
    for idx in test_indices:
        image_path = dataset.images[idx]
        results = model(str(image_path), size=args.imgsz)
        pred = results.xyxy[0].cpu()
        predictions.append(
            {
                "boxes": pred[:, :4] if len(pred) else torch.zeros((0, 4)),
                "scores": pred[:, 4] if len(pred) else torch.zeros((0,)),
            }
        )
        targets.append({"boxes": torch.tensor(extract_boxes_from_mask(dataset.masks[idx]), dtype=torch.float32)})

    threshold_values = [round(x, 1) for x in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]]
    threshold_rows = evaluate_threshold_sweep(predictions, targets, threshold_values, iou_threshold=0.5)
    base_metrics = evaluate_predictions(predictions, targets, score_threshold=0.5, iou_threshold=0.5)

    save_threshold_metrics_curve(threshold_rows, args.output_dir / "yolov5_threshold_metrics_curve.png")
    save_iou_histogram(base_metrics["matched_ious"], args.output_dir / "yolov5_iou_histogram.png", "YOLOv5 Matched IoU Distribution")
    save_prediction_count_scatter(
        base_metrics["image_rows"],
        args.output_dir / "yolov5_pred_vs_gt_scatter.png",
        "YOLOv5: Predicted Boxes vs Ground Truth",
    )
    save_score_histogram(
        base_metrics["score_values"],
        args.output_dir / "yolov5_score_histogram.png",
        "YOLOv5 Confidence Score Distribution",
    )
    example_info = save_yolo_examples(dataset, test_indices, predictions, args.output_dir, args.thresholds)

    sample_image = Image.open(dataset.images[test_indices[0]]).convert("RGB")
    speed = time_callable(lambda: model(sample_image, size=args.imgsz), repeats=10, warmup=1)

    yolo_summary = {
        "weights": str(best_pt.resolve()),
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "base_metrics": {
            key: base_metrics[key]
            for key in ("score_threshold", "precision", "recall", "f1", "mean_iou", "true_positive", "false_positive", "false_negative")
        },
        "threshold_sweep": [
            {
                "score_threshold": row["score_threshold"],
                "precision": row["precision"],
                "recall": row["recall"],
                "f1": row["f1"],
                "mean_iou": row["mean_iou"],
            }
            for row in threshold_rows
        ],
        "example": example_info,
        "speed": speed,
    }
    write_json(yolo_summary, args.output_dir / "yolov5_metrics_summary.json")

    faster_summary_path = args.output_dir / "faster_analysis.json"
    if faster_summary_path.exists():
        import json

        faster_summary = json.loads(faster_summary_path.read_text(encoding="utf-8"))
        model_rows = [
            {"model": "Faster R-CNN", **faster_summary["base_metrics"]},
            {"model": "YOLOv5s", **yolo_summary["base_metrics"]},
        ]
        speed_rows = [
            {"model": "Faster R-CNN", "mean_milliseconds": faster_summary["speed"]["mean_milliseconds"]},
            {"model": "YOLOv5s", "mean_milliseconds": yolo_summary["speed"]["mean_milliseconds"]},
        ]
        save_model_comparison_chart(model_rows, args.output_dir / "model_comparison_metrics.png")
        save_inference_time_chart(speed_rows, args.output_dir / "model_comparison_speed.png")
        write_json({"metrics": model_rows, "speed": speed_rows}, args.output_dir / "model_comparison_summary.json")

    print("YOLOv5 comparison finished.")


if __name__ == "__main__":
    main()
