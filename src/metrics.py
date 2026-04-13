from __future__ import annotations

from typing import Any

import torch
from PIL import Image, ImageDraw


def box_iou(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
    if boxes1.numel() == 0 or boxes2.numel() == 0:
        return torch.zeros((boxes1.shape[0], boxes2.shape[0]), dtype=torch.float32)

    area1 = (boxes1[:, 2] - boxes1[:, 0]).clamp(min=0) * (boxes1[:, 3] - boxes1[:, 1]).clamp(min=0)
    area2 = (boxes2[:, 2] - boxes2[:, 0]).clamp(min=0) * (boxes2[:, 3] - boxes2[:, 1]).clamp(min=0)

    top_left = torch.maximum(boxes1[:, None, :2], boxes2[:, :2])
    bottom_right = torch.minimum(boxes1[:, None, 2:], boxes2[:, 2:])
    wh = (bottom_right - top_left).clamp(min=0)
    inter = wh[:, :, 0] * wh[:, :, 1]
    union = area1[:, None] + area2 - inter
    return inter / union.clamp(min=1e-6)


def greedy_match(pred_boxes: torch.Tensor, gt_boxes: torch.Tensor, iou_threshold: float = 0.5) -> list[float]:
    ious = box_iou(pred_boxes, gt_boxes)
    matches: list[float] = []
    used_preds = set()
    used_gts = set()

    while ious.numel() > 0:
        max_val = torch.max(ious)
        if max_val.item() < iou_threshold:
            break

        pred_idx, gt_idx = divmod(int(torch.argmax(ious).item()), ious.shape[1])
        if pred_idx in used_preds or gt_idx in used_gts:
            ious[pred_idx, gt_idx] = -1
            continue

        matches.append(float(max_val.item()))
        used_preds.add(pred_idx)
        used_gts.add(gt_idx)
        ious[pred_idx, :] = -1
        ious[:, gt_idx] = -1

    return matches


def summarize_detection_metrics(
    predictions: list[dict[str, torch.Tensor]],
    targets: list[dict[str, torch.Tensor]],
    score_threshold: float = 0.5,
    iou_threshold: float = 0.5,
) -> dict[str, Any]:
    total_tp = 0
    total_fp = 0
    total_fn = 0
    matched_ious: list[float] = []
    image_rows = []

    for prediction, target in zip(predictions, targets):
        boxes = prediction["boxes"].detach().cpu()
        scores = prediction["scores"].detach().cpu()
        keep = scores >= score_threshold
        pred_boxes = boxes[keep]
        gt_boxes = target["boxes"].detach().cpu()

        matches = greedy_match(pred_boxes, gt_boxes, iou_threshold=iou_threshold)
        tp = len(matches)
        fp = int(pred_boxes.shape[0] - tp)
        fn = int(gt_boxes.shape[0] - tp)

        total_tp += tp
        total_fp += fp
        total_fn += fn
        matched_ious.extend(matches)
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
        "images": image_rows,
    }


def tensor_to_pil(image: torch.Tensor) -> Image.Image:
    image = image.detach().cpu().clamp(0, 1)
    array = (image.permute(1, 2, 0).numpy() * 255).astype("uint8")
    return Image.fromarray(array)


def draw_boxes(
    image: Image.Image,
    boxes: torch.Tensor,
    labels: list[str],
    color: str,
) -> Image.Image:
    canvas = image.copy()
    draw = ImageDraw.Draw(canvas)
    for box, label in zip(boxes.tolist(), labels):
        draw.rectangle(box, outline=color, width=3)
        text_x = max(0, int(box[0]))
        text_y = max(0, int(box[1]) - 14)
        draw.text((text_x, text_y), label, fill=color)
    return canvas
