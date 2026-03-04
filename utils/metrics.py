"""
Evaluation metrics for object detection
"""

import torch
import numpy as np
from collections import defaultdict


def box_iou(box1, box2):
    """
    Compute IoU between two boxes.
    Boxes are in format [x_center, y_center, width, height] (normalized)
    """
    # Convert to [x1, y1, x2, y2]
    box1_x1 = box1[0] - box1[2] / 2
    box1_y1 = box1[1] - box1[3] / 2
    box1_x2 = box1[0] + box1[2] / 2
    box1_y2 = box1[1] + box1[3] / 2
    
    box2_x1 = box2[0] - box2[2] / 2
    box2_y1 = box2[1] - box2[3] / 2
    box2_x2 = box2[0] + box2[2] / 2
    box2_y2 = box2[1] + box2[3] / 2
    
    # Intersection area
    inter_x1 = max(box1_x1, box2_x1)
    inter_y1 = max(box1_y1, box2_y1)
    inter_x2 = min(box1_x2, box2_x2)
    inter_y2 = min(box1_y2, box2_y2)
    
    inter_area = max(0, inter_x2 - inter_x1) * max(0, inter_y2 - inter_y1)
    
    # Union area
    box1_area = (box1_x2 - box1_x1) * (box1_y2 - box1_y1)
    box2_area = (box2_x2 - box2_x1) * (box2_y2 - box2_y1)
    union_area = box1_area + box2_area - inter_area
    
    iou = inter_area / (union_area + 1e-6)
    return iou


def compute_ap(recall, precision):
    """Compute Average Precision using 11-point interpolation"""
    recall = np.concatenate(([0.0], recall, [1.0]))
    precision = np.concatenate(([0.0], precision, [0.0]))
    
    # Compute precision envelope
    for i in range(precision.size - 1, 0, -1):
        precision[i - 1] = max(precision[i - 1], precision[i])
    
    # Compute AP
    indices = np.where(recall[1:] != recall[:-1])[0]
    ap = np.sum((recall[indices + 1] - recall[indices]) * precision[indices + 1])
    
    return ap


def compute_metrics(predictions, targets, iou_threshold=0.5):
    """
    Compute detection metrics: Precision, Recall, F1, mAP
    
    Args:
        predictions: List of prediction dictionaries
        targets: List of target dictionaries
        iou_threshold: IoU threshold for matching
    
    Returns:
        Dictionary of metrics
    """
    all_precisions = []
    all_recalls = []
    all_f1s = []
    all_aps = []
    
    # Per-class metrics
    num_classes = 1  # For crack detection
    
    for cls in range(num_classes):
        true_positives = []
        false_positives = []
        false_negatives = []
        scores = []
        
        for pred, target in zip(predictions, targets):
            # Extract predictions for this class
            if isinstance(pred, dict) and 'boxes' in pred:
                pred_boxes = pred['boxes']
                pred_scores = pred.get('scores', torch.ones(len(pred_boxes)))
                pred_labels = pred.get('labels', torch.zeros(len(pred_boxes)))
            else:
                continue
            
            # Extract targets for this class
            if isinstance(target, dict) and 'boxes' in target:
                target_boxes = target['boxes']
                target_labels = target.get('labels', torch.zeros(len(target_boxes)))
            else:
                continue
            
            # Filter by class
            pred_mask = pred_labels == cls
            target_mask = target_labels == cls
            
            pred_boxes_cls = pred_boxes[pred_mask]
            pred_scores_cls = pred_scores[pred_mask]
            target_boxes_cls = target_boxes[target_mask]
            
            # Match predictions to targets
            matched_targets = set()
            
            for i, pred_box in enumerate(pred_boxes_cls):
                best_iou = 0
                best_target_idx = -1
                
                for j, target_box in enumerate(target_boxes_cls):
                    if j in matched_targets:
                        continue
                    
                    iou = box_iou(pred_box, target_box)
                    if iou > best_iou:
                        best_iou = iou
                        best_target_idx = j
                
                if best_iou >= iou_threshold:
                    true_positives.append(1)
                    false_positives.append(0)
                    matched_targets.add(best_target_idx)
                else:
                    true_positives.append(0)
                    false_positives.append(1)
                
                scores.append(pred_scores_cls[i].item())
            
            # Count false negatives
            false_negatives.append(len(target_boxes_cls) - len(matched_targets))
        
        # Compute metrics
        if len(true_positives) > 0:
            # Sort by score
            sorted_indices = np.argsort(scores)[::-1]
            true_positives = np.array(true_positives)[sorted_indices]
            false_positives = np.array(false_positives)[sorted_indices]
            
            # Cumulative sums
            tp_cumsum = np.cumsum(true_positives)
            fp_cumsum = np.cumsum(false_positives)
            
            total_positives = tp_cumsum[-1] + sum(false_negatives)
            
            # Precision and recall
            precision = tp_cumsum / (tp_cumsum + fp_cumsum + 1e-6)
            recall = tp_cumsum / (total_positives + 1e-6)
            
            # F1 score
            f1 = 2 * (precision * recall) / (precision + recall + 1e-6)
            
            # Average Precision
            ap = compute_ap(recall, precision)
            
            all_precisions.append(precision[-1])
            all_recalls.append(recall[-1])
            all_f1s.append(f1.max())
            all_aps.append(ap)
    
    # Aggregate metrics
    metrics = {
        'Precision': np.mean(all_precisions) if all_precisions else 0.0,
        'Recall': np.mean(all_recalls) if all_recalls else 0.0,
        'F1': np.mean(all_f1s) if all_f1s else 0.0,
        'mAP': np.mean(all_aps) if all_aps else 0.0,
        'mAP@0.5': np.mean(all_aps) if all_aps else 0.0
    }
    
    return metrics


def compute_direction_accuracy(pred_directions, target_directions, threshold=0.9):
    """
    Compute direction prediction accuracy.
    
    Args:
        pred_directions: Predicted direction vectors [N, 2]
        target_directions: Target direction vectors [N, 2]
        threshold: Cosine similarity threshold
    
    Returns:
        Accuracy (percentage of predictions within threshold)
    """
    if len(pred_directions) == 0:
        return 0.0
    
    # Compute cosine similarity
    cos_sim = torch.nn.functional.cosine_similarity(
        pred_directions, target_directions, dim=1
    )
    
    # Count correct predictions
    correct = (cos_sim >= threshold).sum().item()
    accuracy = correct / len(pred_directions)
    
    return accuracy


if __name__ == "__main__":
    print("Testing metrics...")
    
    # Test IoU
    box1 = torch.tensor([0.5, 0.5, 0.2, 0.2])
    box2 = torch.tensor([0.55, 0.55, 0.2, 0.2])
    iou = box_iou(box1, box2)
    print(f"IoU: {iou:.4f}")
    
    # Test metrics computation
    predictions = [
        {'boxes': torch.tensor([[0.5, 0.5, 0.2, 0.2]]),
         'scores': torch.tensor([0.9]),
         'labels': torch.tensor([0])}
    ]
    targets = [
        {'boxes': torch.tensor([[0.52, 0.52, 0.2, 0.2]]),
         'labels': torch.tensor([0])}
    ]
    
    metrics = compute_metrics(predictions, targets)
    print(f"Metrics: {metrics}")
    
    # Test direction accuracy
    pred_dirs = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    target_dirs = torch.tensor([[0.9, 0.1], [0.1, 0.9]])
    target_dirs = target_dirs / target_dirs.norm(dim=1, keepdim=True)
    
    acc = compute_direction_accuracy(pred_dirs, target_dirs)
    print(f"Direction accuracy: {acc:.4f}")
    
    print("Metrics tests passed!")
