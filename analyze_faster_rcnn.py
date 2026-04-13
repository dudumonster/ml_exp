from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

from run_experiment import ensure_dataset
from src.analysis_utils import (
    collect_dataset_statistics,
    compute_split_indices,
    evaluate_predictions,
    evaluate_threshold_sweep,
    save_dataset_stat_histograms,
    save_iou_histogram,
    save_prediction_count_scatter,
    save_score_histogram,
    save_threshold_metrics_curve,
    time_callable,
    write_json,
)
from src.dataset import PennFudanDataset, collate_fn
from src.model import get_device, get_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Additional analysis for Faster R-CNN experiment")
    parser.add_argument("--dataset-root", type=Path, default=Path("data/PennFudanPed"))
    parser.add_argument("--weights", type=Path, default=Path("outputs/fasterrcnn_pennfudan.pth"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cpu")
    return parser.parse_args()


@torch.inference_mode()
def collect_predictions(model: torch.nn.Module, loader: DataLoader, device: torch.device):
    model.eval()
    predictions = []
    targets = []
    images = []
    for batch_images, batch_targets in loader:
        batch_images = [image.to(device) for image in batch_images]
        outputs = model(batch_images)
        predictions.extend([{k: v.detach().cpu() for k, v in output.items()} for output in outputs])
        targets.extend([{k: v.detach().cpu() for k, v in target.items()} for target in batch_targets])
        images.extend([image.detach().cpu() for image in batch_images])
    return predictions, targets, images


def main() -> None:
    args = parse_args()
    ensure_dataset(args.dataset_root)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    dataset = PennFudanDataset(args.dataset_root, train=False, augment=False)
    _, test_indices = compute_split_indices(len(dataset), args.seed)
    test_subset = Subset(dataset, test_indices)
    test_loader = DataLoader(test_subset, batch_size=1, shuffle=False, collate_fn=collate_fn)

    device = get_device(args.device)
    model = get_model(num_classes=2)
    state_dict = torch.load(args.weights, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict)
    model.to(device)

    predictions, targets, images = collect_predictions(model, test_loader, device)
    threshold_values = [round(x, 1) for x in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]]
    threshold_rows = evaluate_threshold_sweep(predictions, targets, threshold_values, iou_threshold=0.5)
    base_metrics = evaluate_predictions(predictions, targets, score_threshold=0.5, iou_threshold=0.5)

    save_threshold_metrics_curve(threshold_rows, args.output_dir / "threshold_metrics_curve.png")
    save_iou_histogram(base_metrics["matched_ious"], args.output_dir / "faster_iou_histogram.png", "Faster R-CNN Matched IoU Distribution")
    save_prediction_count_scatter(
        base_metrics["image_rows"],
        args.output_dir / "faster_pred_vs_gt_scatter.png",
        "Faster R-CNN: Predicted Boxes vs Ground Truth",
    )
    save_score_histogram(
        base_metrics["score_values"],
        args.output_dir / "faster_score_histogram.png",
        "Faster R-CNN Confidence Score Distribution",
    )
    save_dataset_stat_histograms(collect_dataset_statistics(args.dataset_root), args.output_dir)

    sample_image = images[0].unsqueeze(0).to(device)
    speed = time_callable(lambda: model(list(sample_image)), repeats=10, warmup=1)

    write_json(
        {
            "device": str(device),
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
            "base_metrics": {
                key: base_metrics[key]
                for key in ("score_threshold", "precision", "recall", "f1", "mean_iou", "true_positive", "false_positive", "false_negative")
            },
            "speed": speed,
        },
        args.output_dir / "faster_analysis.json",
    )

    print("Saved Faster R-CNN analysis figures and metrics.")


if __name__ == "__main__":
    main()
