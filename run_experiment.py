from __future__ import annotations

import argparse
import csv
import json
import random
import textwrap
import zipfile
from pathlib import Path
from urllib.request import urlretrieve

import matplotlib.pyplot as plt
import torch
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader, Subset

from src.dataset import PennFudanDataset, collate_fn
from src.metrics import draw_boxes, summarize_detection_metrics, tensor_to_pil
from src.model import get_device, get_model


DATASET_URL = "https://www.cis.upenn.edu/~jshi/ped_html/PennFudanPed.zip"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Penn-Fudan pedestrian detection experiment")
    parser.add_argument("--dataset-root", type=Path, default=Path("data/PennFudanPed"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--lr", type=float, default=0.005)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--eval-threshold", type=float, default=0.5)
    parser.add_argument("--thresholds", type=float, nargs="+", default=[0.3, 0.5, 0.7])
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)


def ensure_dataset(dataset_root: Path) -> None:
    if (dataset_root / "PNGImages").exists() and (dataset_root / "PedMasks").exists():
        return

    dataset_root.parent.mkdir(parents=True, exist_ok=True)
    zip_path = dataset_root.parent / "PennFudanPed.zip"
    if zip_path.exists() and not zipfile.is_zipfile(zip_path):
        print(f"Removing incomplete archive: {zip_path}")
        zip_path.unlink()

    if not zip_path.exists():
        print(f"Downloading dataset to {zip_path} ...")
        urlretrieve(DATASET_URL, zip_path)

    print(f"Extracting dataset into {dataset_root.parent} ...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(dataset_root.parent)


def create_dataloaders(
    dataset_root: Path,
    batch_size: int,
    num_workers: int,
    seed: int,
) -> tuple[DataLoader, DataLoader, Subset, Subset]:
    train_dataset = PennFudanDataset(dataset_root, train=True, augment=True)
    eval_dataset = PennFudanDataset(dataset_root, train=False, augment=False)

    indices = list(range(len(train_dataset)))
    random.Random(seed).shuffle(indices)
    test_size = min(50, max(20, len(indices) // 4))
    train_indices = indices[:-test_size]
    test_indices = indices[-test_size:]

    train_subset = Subset(train_dataset, train_indices)
    test_subset = Subset(eval_dataset, test_indices)

    train_loader = DataLoader(
        train_subset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=collate_fn,
    )
    test_loader = DataLoader(
        test_subset,
        batch_size=1,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn,
    )
    return train_loader, test_loader, train_subset, test_subset


def save_ground_truth_example(dataset: Subset, output_path: Path) -> Path:
    image, target = dataset[0]
    gt_labels = [f"pedestrian_{idx + 1}" for idx in range(target["boxes"].shape[0])]
    gt_image = draw_boxes(tensor_to_pil(image), target["boxes"], gt_labels, color="lime")
    gt_image.save(output_path)
    return output_path


def train_model(
    model: torch.nn.Module,
    train_loader: DataLoader,
    device: torch.device,
    epochs: int,
    lr: float,
) -> list[dict[str, float]]:
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=0.0005)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.1)
    history: list[dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        running = {
            "loss_total": 0.0,
            "loss_classifier": 0.0,
            "loss_box_reg": 0.0,
            "loss_objectness": 0.0,
            "loss_rpn_box_reg": 0.0,
        }

        for images, targets in train_loader:
            images = [img.to(device) for img in images]
            targets = [{k: v.to(device) for k, v in target.items()} for target in targets]

            loss_dict = model(images, targets)
            losses = sum(loss for loss in loss_dict.values())

            optimizer.zero_grad()
            losses.backward()
            optimizer.step()

            running["loss_total"] += losses.item()
            for key in ("loss_classifier", "loss_box_reg", "loss_objectness", "loss_rpn_box_reg"):
                running[key] += float(loss_dict[key].item())

        batches = max(len(train_loader), 1)
        epoch_row = {"epoch": epoch}
        for key, value in running.items():
            epoch_row[key] = round(value / batches, 4)
        history.append(epoch_row)
        scheduler.step()
        print(f"Epoch {epoch}/{epochs}: {epoch_row}")

    return history


@torch.inference_mode()
def collect_predictions(
    model: torch.nn.Module,
    data_loader: DataLoader,
    device: torch.device,
) -> tuple[list[dict[str, torch.Tensor]], list[dict[str, torch.Tensor]], list[torch.Tensor]]:
    model.eval()
    predictions = []
    targets_out = []
    images_out = []

    for images, targets in data_loader:
        images = [img.to(device) for img in images]
        outputs = model(images)
        predictions.extend([{k: v.detach().cpu() for k, v in output.items()} for output in outputs])
        targets_out.extend([{k: v.detach().cpu() for k, v in target.items()} for target in targets])
        images_out.extend([img.detach().cpu() for img in images])

    return predictions, targets_out, images_out


def save_loss_curve(history: list[dict[str, float]], output_path: Path) -> Path:
    epochs = [row["epoch"] for row in history]
    plt.figure(figsize=(9, 5))
    for key in ("loss_total", "loss_classifier", "loss_box_reg", "loss_objectness", "loss_rpn_box_reg"):
        plt.plot(epochs, [row[key] for row in history], marker="o", label=key)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Faster R-CNN Training Loss")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()
    return output_path


def save_history_csv(history: list[dict[str, float]], output_path: Path) -> Path:
    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["epoch", "loss_total", "loss_classifier", "loss_box_reg", "loss_objectness", "loss_rpn_box_reg"],
        )
        writer.writeheader()
        writer.writerows(history)
    return output_path


def filter_prediction(prediction: dict[str, torch.Tensor], threshold: float) -> tuple[torch.Tensor, torch.Tensor]:
    keep = prediction["scores"] >= threshold
    return prediction["boxes"][keep], prediction["scores"][keep]


def count_boxes_by_threshold(prediction: dict[str, torch.Tensor], thresholds: list[float]) -> dict[str, int]:
    counts = {}
    for threshold in thresholds:
        boxes, _ = filter_prediction(prediction, threshold)
        counts[f"{threshold:.1f}"] = int(boxes.shape[0])
    return counts


def choose_example_index(predictions: list[dict[str, torch.Tensor]], thresholds: list[float]) -> int:
    best_index = 0
    best_score = (-1, -1)
    for idx, prediction in enumerate(predictions):
        counts = list(count_boxes_by_threshold(prediction, thresholds).values())
        count_range = max(counts) - min(counts)
        total_boxes = sum(counts)
        score = (count_range, total_boxes)
        if score > best_score:
            best_index = idx
            best_score = score
    return best_index


def save_prediction_example(
    image: torch.Tensor,
    target: dict[str, torch.Tensor],
    prediction: dict[str, torch.Tensor],
    threshold: float,
    output_path: Path,
) -> dict[str, int]:
    gt_labels = [f"gt_{idx + 1}" for idx in range(target["boxes"].shape[0])]
    boxes, scores = filter_prediction(prediction, threshold)
    pred_labels = [f"pedestrian {score:.2f}" for score in scores.tolist()]

    base = draw_boxes(tensor_to_pil(image), target["boxes"], gt_labels, color="lime")
    rendered = draw_boxes(base, boxes, pred_labels, color="red")
    rendered.save(output_path)
    return {"gt_count": int(target["boxes"].shape[0]), "pred_count": int(boxes.shape[0])}


def save_threshold_comparison(
    image: torch.Tensor,
    prediction: dict[str, torch.Tensor],
    thresholds: list[float],
    output_path: Path,
) -> dict[str, int]:
    canvases = []
    counts = {}
    for threshold in thresholds:
        boxes, scores = filter_prediction(prediction, threshold)
        labels = [f"{score:.2f}" for score in scores.tolist()]
        panel = draw_boxes(tensor_to_pil(image), boxes, labels, color="red")
        draw = ImageDraw.Draw(panel)
        draw.rectangle([0, 0, panel.width, 28], fill="white")
        draw.text((10, 7), f"threshold={threshold:.1f}, boxes={boxes.shape[0]}", fill="black")
        canvases.append(panel)
        counts[f"{threshold:.1f}"] = int(boxes.shape[0])

    total_width = sum(panel.width for panel in canvases)
    max_height = max(panel.height for panel in canvases)
    merged = Image.new("RGB", (total_width, max_height), "white")
    offset = 0
    for panel in canvases:
        merged.paste(panel, (offset, 0))
        offset += panel.width
    merged.save(output_path)
    return counts


def save_checkpoint(model: torch.nn.Module, output_path: Path) -> Path:
    torch.save(model.state_dict(), output_path)
    return output_path


def generate_report(
    output_dir: Path,
    device: torch.device,
    train_size: int,
    test_size: int,
    history: list[dict[str, float]],
    eval_metrics: dict,
    threshold_counts: dict[str, int],
    example_counts: dict[str, int],
) -> Path:
    final_epoch = history[-1]
    report = textwrap.dedent(
        f"""
        # 基于 Faster R-CNN 的路边行人目标检测实验报告

        ## 1. 实验任务概述
        本实验基于 Penn-Fudan Pedestrian Dataset 完成行人目标检测任务，采用 torchvision 提供的 Faster R-CNN 预训练模型，并通过迁移学习将 COCO 的 80 类预测头替换为本实验所需的 2 类（背景 + 行人）。

        ## 2. 实验环境
        - 操作系统：macOS (Apple Silicon)
        - Python：Conda `pytorch` 环境
        - 深度学习框架：PyTorch + torchvision
        - 运行设备：`{device}`

        ## 3. 数据层设计
        - 数据集：Penn-Fudan Pedestrian
        - 训练集大小：{train_size}
        - 测试集大小：{test_size}
        - 标签构造方式：由掩码图中不同实例 ID 提取 `bounding boxes`
        - 类别定义：`1 = pedestrian`

        原始带框样例：

        ![ground truth](../outputs/sample_ground_truth.png)

        ## 4. 模型层设计
        - 采用 `fasterrcnn_resnet50_fpn(weights="DEFAULT")`
        - 使用迁移学习，保留主干网络预训练参数
        - 将原始 COCO 81 维分类头替换为 2 维输出头，以适配单类别行人检测任务

        ## 5. 训练层观察
        最终 epoch 的平均损失如下：
        - `loss_total = {final_epoch["loss_total"]}`
        - `loss_classifier = {final_epoch["loss_classifier"]}`
        - `loss_box_reg = {final_epoch["loss_box_reg"]}`
        - `loss_objectness = {final_epoch["loss_objectness"]}`
        - `loss_rpn_box_reg = {final_epoch["loss_rpn_box_reg"]}`

        Loss 曲线如下：

        ![loss curve](../outputs/loss_curve.png)

        ## 6. 评价层结果
        在 `score_threshold = {eval_metrics["score_threshold"]}`、`IoU threshold = {eval_metrics["iou_threshold"]}` 下：
        - `Precision = {eval_metrics["precision"]}`
        - `Recall = {eval_metrics["recall"]}`
        - `F1 = {eval_metrics["f1"]}`
        - `Mean IoU = {eval_metrics["mean_iou"]}`
        - `TP = {eval_metrics["true_positive"]}`
        - `FP = {eval_metrics["false_positive"]}`
        - `FN = {eval_metrics["false_negative"]}`

        检测结果图（绿色为 GT，红色为预测）：

        ![prediction](../outputs/prediction_example.png)

        阈值变化对预测框数量的影响：
        - `threshold=0.3` 时预测框数：{threshold_counts.get("0.3", 0)}
        - `threshold=0.5` 时预测框数：{threshold_counts.get("0.5", 0)}
        - `threshold=0.7` 时预测框数：{threshold_counts.get("0.7", 0)}

        ![threshold comparison](../outputs/threshold_comparison.png)

        ## 7. 结果分析
        1. 当置信度阈值降低时，模型会保留更多候选框，召回率通常更高，但误检也更容易增多。
        2. 当置信度阈值升高时，保留下来的框更少，结果更“干净”，但可能漏掉部分真实行人。
        3. Faster R-CNN 属于两阶段检测器，先生成候选框，再对候选框分类和回归，因此通常比 YOLO 更慢，但对小目标和复杂背景下的定位往往更稳定、更精准。

        ## 8. 可直接写入报告的输出指标
        - 数据样例图：`sample_ground_truth.png`
        - 训练 Loss 曲线：`loss_curve.png`
        - 测试集定量指标：Precision / Recall / F1 / Mean IoU
        - 单图可视化指标：GT 数量 = {example_counts["gt_count"]}，预测框数量 = {example_counts["pred_count"]}
        - 阈值敏感性分析：0.3 / 0.5 / 0.7 三组预测框数量对比
        """
    ).strip()

    report_path = output_dir.parent / "report" / "实验报告.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report + "\n", encoding="utf-8")
    return report_path


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    ensure_dataset(args.dataset_root)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = get_device(args.device)
    print(f"Using device: {device}")

    train_loader, test_loader, train_subset, test_subset = create_dataloaders(
        dataset_root=args.dataset_root,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
    )

    save_ground_truth_example(train_subset, args.output_dir / "sample_ground_truth.png")

    model = get_model(num_classes=2)
    model.to(device)

    history = train_model(model, train_loader, device, args.epochs, args.lr)
    save_history_csv(history, args.output_dir / "loss_history.csv")
    save_loss_curve(history, args.output_dir / "loss_curve.png")
    save_checkpoint(model, args.output_dir / "fasterrcnn_pennfudan.pth")

    predictions, targets, images = collect_predictions(model, test_loader, device)
    eval_metrics = summarize_detection_metrics(predictions, targets, score_threshold=args.eval_threshold, iou_threshold=0.5)

    example_index = choose_example_index(predictions, args.thresholds)
    example_counts = save_prediction_example(
        images[example_index],
        targets[example_index],
        predictions[example_index],
        threshold=args.eval_threshold,
        output_path=args.output_dir / "prediction_example.png",
    )
    threshold_counts = save_threshold_comparison(
        images[example_index],
        predictions[example_index],
        thresholds=args.thresholds,
        output_path=args.output_dir / "threshold_comparison.png",
    )

    summary = {
        "device": str(device),
        "train_size": len(train_subset),
        "test_size": len(test_subset),
        "example_index": example_index,
        "history": history,
        "eval_metrics": eval_metrics,
        "example_counts": example_counts,
        "threshold_counts": threshold_counts,
    }
    (args.output_dir / "metrics_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    report_path = generate_report(
        output_dir=args.output_dir,
        device=device,
        train_size=len(train_subset),
        test_size=len(test_subset),
        history=history,
        eval_metrics=eval_metrics,
        threshold_counts=threshold_counts,
        example_counts=example_counts,
    )

    print(f"Finished. Report saved to {report_path}")


if __name__ == "__main__":
    main()
