# Penn-Fudan 行人检测实验

这个项目对应课程实验《基于 Faster R-CNN 的路边行人目标检测实践》，现在已经扩展成一套完整实验流程：

- 自动下载并解压 `Penn-Fudan Pedestrian Dataset`
- 使用 `Faster R-CNN` 进行迁移学习
- 记录 4 个核心 loss 并生成多 epoch 曲线图
- 计算 `Precision / Recall / F1 / Mean IoU`
- 导出样例标注图、推理图、阈值对比图
- 自动生成补充分析图
- 接入 `YOLOv5s` 做速度和效果对比

## Mac 上直接运行

优先使用你机器里现成的 conda 环境：

```bash
conda activate pytorch
cd /Users/dudumonster/code/ml_exp
python run_experiment.py --epochs 5 --batch-size 2 --device cpu
```

如果你发现 `MPS` 跑得稳定，也可以自行尝试：

```bash
python run_experiment.py --epochs 5 --batch-size 2 --device mps
```

## 补充 Faster R-CNN 分析图

训练完成后，可以继续生成更适合报告的增强图：

```bash
python analyze_faster_rcnn.py --device cpu
```

这会补充：

- 阈值-指标曲线
- IoU 分布图
- 置信度分布图
- GT 框数 vs 预测框数散点图
- 数据集框数量 / 面积 / 长宽比分布图

## YOLOv5 对比实验

如果要生成 YOLOv5 基线和模型对比图：

```bash
python run_yolov5_comparison.py --epochs 5 --device cpu --batch-size 8
```

## 输出文件

运行完成后，主要结果保存在：

- `outputs/sample_ground_truth.png`
- `outputs/loss_curve.png`
- `outputs/loss_history.csv`
- `outputs/prediction_example.png`
- `outputs/threshold_comparison.png`
- `outputs/threshold_metrics_curve.png`
- `outputs/faster_iou_histogram.png`
- `outputs/faster_pred_vs_gt_scatter.png`
- `outputs/faster_score_histogram.png`
- `outputs/dataset_boxes_per_image.png`
- `outputs/dataset_box_area_hist.png`
- `outputs/dataset_box_aspect_ratio_hist.png`
- `outputs/metrics_summary.json`
- `outputs/faster_analysis.json`
- `outputs/yolov5_metrics_summary.json`
- `outputs/model_comparison_metrics.png`
- `outputs/model_comparison_speed.png`
- `outputs/fasterrcnn_pennfudan.pth`
- `report/实验报告.md`
