"""
批量图片检测和准确率评估脚本
用于检测 testdataset/img 下的所有图片，并与 testdataset/txt 中的标注进行对比
"""

import os
import sys
import cv2
import torch
import numpy as np
from pathlib import Path
import json
from datetime import datetime

# 添加项目路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from inferlocal.fallDownDetectYolo import FallDownDetectYolo


def calculate_iou(box1, box2):
    """
    计算两个边界框的 IoU (Intersection over Union)
    box 格式: [x_min, y_min, x_max, y_max]
    """
    x1_min, y1_min, x1_max, y1_max = box1
    x2_min, y2_min, x2_max, y2_max = box2
    
    # 计算交集区域
    inter_x_min = max(x1_min, x2_min)
    inter_y_min = max(y1_min, y2_min)
    inter_x_max = min(x1_max, x2_max)
    inter_y_max = min(y1_max, y2_max)
    
    if inter_x_max < inter_x_min or inter_y_max < inter_y_min:
        return 0.0
    
    inter_area = (inter_x_max - inter_x_min) * (inter_y_max - inter_y_min)
    
    # 计算各自的面积
    box1_area = (x1_max - x1_min) * (y1_max - y1_min)
    box2_area = (x2_max - x2_min) * (y2_max - y2_min)
    
    # 计算并集
    union_area = box1_area + box2_area - inter_area
    
    if union_area == 0:
        return 0.0
    
    return inter_area / union_area


def yolo_to_xyxy(yolo_box, img_width, img_height):
    """
    将 YOLO 格式 (x_center, y_center, width, height) 转换为 (x_min, y_min, x_max, y_max)
    YOLO 格式的值都是归一化的 (0-1)
    """
    class_id, x_center, y_center, width, height = yolo_box
    
    x_center *= img_width
    y_center *= img_height
    width *= img_width
    height *= img_height
    
    x_min = x_center - width / 2
    y_min = y_center - height / 2
    x_max = x_center + width / 2
    y_max = y_center + height / 2
    
    return [x_min, y_min, x_max, y_max]


def parse_label_file(label_path, img_width, img_height):
    """
    解析标注文件，返回所有跌倒目标的边界框
    返回格式: list of [x_min, y_min, x_max, y_max]
    """
    fall_boxes = []
    
    if not os.path.exists(label_path):
        return fall_boxes
    
    with open(label_path, 'r') as f:
        lines = f.readlines()
    
    for line in lines:
        parts = line.strip().split()
        if len(parts) >= 5:
            class_id = int(parts[0])
            # class_id = 1 表示 'down' (跌倒)
            if class_id == 1:
                x_center = float(parts[1])
                y_center = float(parts[2])
                width = float(parts[3])
                height = float(parts[4])
                
                box = yolo_to_xyxy([class_id, x_center, y_center, width, height], 
                                   img_width, img_height)
                fall_boxes.append(box)
    
    return fall_boxes


def detect_image(detector, image_path):
    """
    检测单张图片，返回跌倒目标的边界框
    返回格式: list of [x_min, y_min, x_max, y_max]
    """
    fall_boxes = []
    
    # 读取图片
    img = cv2.imread(image_path)
    if img is None:
        print(f"警告: 无法读取图片 {image_path}")
        return fall_boxes
    
    # 使用检测器进行推理
    if detector.pt_or_onnx == 'pt':
        results = detector.model(image_path)
        
        # 解析结果
        for *box, conf, cls in results.xyxy[0].cpu().numpy():
            class_id = int(cls)
            # class_id = 1 表示 'down' (跌倒)
            if class_id == 1:
                
                fall_boxes.append([float(box[0]), float(box[1]), float(box[2]), float(box[3])])
    
    return fall_boxes


def match_boxes(pred_boxes, gt_boxes, iou_threshold=0.5):
    """
    使用 IoU 匹配预测框和真实框
    返回: (匹配数量, 预测框数量, 真实框数量)
    """
    if len(pred_boxes) == 0 or len(gt_boxes) == 0:
        return 0, len(pred_boxes), len(gt_boxes)
    
    matched = 0
    matched_gt = set()
    
    for pred_box in pred_boxes:
        best_iou = 0
        best_gt_idx = -1
        
        for gt_idx, gt_box in enumerate(gt_boxes):
            if gt_idx in matched_gt:
                continue
            
            iou = calculate_iou(pred_box, gt_box)
            if iou > best_iou:
                best_iou = iou
                best_gt_idx = gt_idx
        
        if best_iou >= iou_threshold and best_gt_idx >= 0:
            matched += 1
            matched_gt.add(best_gt_idx)
    
    return matched, len(pred_boxes), len(gt_boxes)


def main():
    print("=" * 80)
    print("跌倒检测批量评估脚本")
    print("=" * 80)
    
    # 配置路径
    PROJECT_ROOT = Path(__file__).parent
    YOLOV5_PATH = PROJECT_ROOT / "yolov5"
    WEIGHT_PATH = PROJECT_ROOT / "modelweight" / "yolov5_best.pt"
    IMAGE_DIR = PROJECT_ROOT / "testdataset" / "img"
    LABEL_DIR = PROJECT_ROOT / "testdataset" / "txt"
    OUTPUT_DIR = PROJECT_ROOT / "resultsoftestdataset" / "img"
    
    # 创建输出目录
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    print(f"\n项目根目录: {PROJECT_ROOT}")
    print(f"YOLOv5 路径: {YOLOV5_PATH}")
    print(f"模型权重: {WEIGHT_PATH}")
    print(f"图片目录: {IMAGE_DIR}")
    print(f"标注目录: {LABEL_DIR}")
    print(f"输出目录: {OUTPUT_DIR}")
    
    # 检查路径是否存在
    if not YOLOV5_PATH.exists():
        print(f"\n错误: YOLOv5 路径不存在: {YOLOV5_PATH}")
        return
    
    if not WEIGHT_PATH.exists():
        print(f"\n错误: 模型权重不存在: {WEIGHT_PATH}")
        return
    
    if not IMAGE_DIR.exists():
        print(f"\n错误: 图片目录不存在: {IMAGE_DIR}")
        return
    
    # 初始化检测器
    print("\n正在加载模型...")
    detector = FallDownDetectYolo(
        yolov5_path=str(YOLOV5_PATH),
        weight_path=str(WEIGHT_PATH),
        image_path="",  # 不需要指定，后续逐个处理
        pt_or_onnx='pt',
        video_path=None
    )
    print("模型加载完成！\n")
    
    # 获取所有图片文件
    image_files = sorted([f for f in IMAGE_DIR.glob("*.jpg")] + 
                        [f for f in IMAGE_DIR.glob("*.png")] +
                        [f for f in IMAGE_DIR.glob("*.jpeg")])
    
    total_images = len(image_files)
    print(f"找到 {total_images} 张图片\n")
    
    if total_images == 0:
        print("错误: 没有找到任何图片文件")
        return
    
    # 评估指标
    # 方法1: 基于数量的准确率
    count_correct = 0  # 检测数量与标注数量一致的图片数
    
    # 方法2: 基于 IoU 的准确率
    total_matched = 0  # 成功匹配的框数量（IoU >= 0.5）
    total_pred = 0     # 总预测框数量
    total_gt = 0       # 总真实框数量
    
    # 详细结果记录
    results = []
    
    # 处理每张图片
    print("开始批量检测...\n")
    for idx, img_path in enumerate(image_files, 1):
        img_name = img_path.stem  # 不带扩展名的文件名
        print(f"[{idx}/{total_images}] 处理: {img_path.name}")
        
        # 构造对应的标注文件路径
        label_path = LABEL_DIR / f"{img_name}.txt"
        
        # 读取图片尺寸
        img = cv2.imread(str(img_path))
        if img is None:
            print(f"  警告: 无法读取图片，跳过")
            continue
        
        img_height, img_width = img.shape[:2]
        
        # 解析标注文件
        gt_boxes = parse_label_file(str(label_path), img_width, img_height)
        gt_count = len(gt_boxes)
        
        # 检测图片
        pred_boxes = detect_image(detector, str(img_path))
        pred_count = len(pred_boxes)
        
        # 方法1: 数量比较
        count_match = (pred_count == gt_count)
        if count_match:
            count_correct += 1
        
        # 方法2: IoU 匹配
        matched, pred_total, gt_total = match_boxes(pred_boxes, gt_boxes, iou_threshold=0.5)
        total_matched += matched
        total_pred += pred_total
        total_gt += gt_total
        
        # 记录结果
        result = {
            "image": img_path.name,
            "gt_count": gt_count,
            "pred_count": pred_count,
            "count_match": count_match,
            "matched_boxes": matched,
            "gt_boxes": gt_boxes,
            "pred_boxes": pred_boxes
        }
        results.append(result)
        
        print(f"  标注跌倒数: {gt_count}, 检测跌倒数: {pred_count}, "
              f"数量匹配: {'✓' if count_match else '✗'}, "
              f"IoU匹配: {matched}/{gt_count}")
        
        # 保存检测结果图片
        if len(pred_boxes) > 0:
            output_path = OUTPUT_DIR / img_path.name
            img_copy = img.copy()
            
            # 绘制预测框（红色）
            for box in pred_boxes:
                x_min, y_min, x_max, y_max = [int(v) for v in box]
                cv2.rectangle(img_copy, (x_min, y_min), (x_max, y_max), (0, 0, 255), 2)
                cv2.putText(img_copy, 'Fall', (x_min, y_min - 10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
            
            # 绘制真实框（绿色）
            for box in gt_boxes:
                x_min, y_min, x_max, y_max = [int(v) for v in box]
                cv2.rectangle(img_copy, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)
                cv2.putText(img_copy, 'GT', (x_min, y_min - 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            
            cv2.imwrite(str(output_path), img_copy)
    
    # 计算最终指标
    print("\n" + "=" * 80)
    print("评估结果汇总")
    print("=" * 80)
    
    # 方法1: 基于数量的准确率
    count_accuracy = (count_correct / total_images) * 100 if total_images > 0 else 0
    print(f"\n【方法1: 基于数量匹配的准确率】")
    print(f"  - 总图片数: {total_images}")
    print(f"  - 数量完全匹配的图片数: {count_correct}")
    print(f"  - 准确率: {count_accuracy:.2f}%")
    print(f"  - 说明: 当检测到的跌倒数量与标注的跌倒数量完全一致时，认为该图片检测正确")
    
    # 方法2: 基于 IoU 的准确率
    print(f"\n【方法2: 基于 IoU 匹配的准确率】")
    print(f"  - 总真实框数: {total_gt}")
    print(f"  - 总预测框数: {total_pred}")
    print(f"  - IoU≥0.5 的匹配框数: {total_matched}")
    
    precision = (total_matched / total_pred * 100) if total_pred > 0 else 0
    recall = (total_matched / total_gt * 100) if total_gt > 0 else 0
    f1_score = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0
    
    print(f"  - 精确率 (Precision): {precision:.2f}%")
    print(f"    (在所有预测为跌倒的框中，有多少是正确的)")
    print(f"  - 召回率 (Recall): {recall:.2f}%")
    print(f"    (在所有真实跌倒的框中，有多少被检测出来)")
    print(f"  - F1 分数: {f1_score:.2f}%")
    print(f"    (精确率和召回率的调和平均数)")
    print(f"  - 说明: 使用 IoU≥0.5 作为匹配标准，计算预测框与真实框的重合度")
    
    # 保存详细结果到 JSON 文件
    result_file = PROJECT_ROOT / "evaluation_results.json"
    with open(result_file, 'w', encoding='utf-8') as f:
        json.dump({
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "total_images": total_images,
            "method1_count_based": {
                "correct_images": count_correct,
                "accuracy": count_accuracy
            },
            "method2_iou_based": {
                "total_gt_boxes": total_gt,
                "total_pred_boxes": total_pred,
                "matched_boxes": total_matched,
                "precision": precision,
                "recall": recall,
                "f1_score": f1_score
            },
            "detailed_results": results
        }, f, indent=2, ensure_ascii=False)
    
    print(f"\n详细结果已保存到: {result_file}")
    print(f"检测结果图片已保存到: {OUTPUT_DIR}")
    print("\n" + "=" * 80)


if __name__ == "__main__":
    main()
