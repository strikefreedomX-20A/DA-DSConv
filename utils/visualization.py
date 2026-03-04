"""
Visualization utilities for detection results
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
import torch
from pathlib import Path


def draw_boxes(image, boxes, labels=None, scores=None, directions=None, color=(0, 255, 0)):
    """
    Draw bounding boxes on image.
    
    Args:
        image: numpy array [H, W, 3]
        boxes: tensor [N, 4] in format [x_center, y_center, width, height] (normalized)
        labels: tensor [N] class labels
        scores: tensor [N] confidence scores
        directions: tensor [N, 2] direction vectors
        color: box color (B, G, R)
    
    Returns:
        image with boxes drawn
    """
    img = image.copy()
    h, w = img.shape[:2]
    
    for i, box in enumerate(boxes):
        # Convert normalized coordinates to pixel coordinates
        x_center, y_center, width, height = box
        x1 = int((x_center - width / 2) * w)
        y1 = int((y_center - height / 2) * h)
        x2 = int((x_center + width / 2) * w)
        y2 = int((y_center + height / 2) * h)
        
        # Draw box
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        
        # Draw label and score
        label_text = ""
        if labels is not None:
            label_text += f"Class {labels[i].item()}"
        if scores is not None:
            label_text += f" {scores[i].item():.2f}"
        
        if label_text:
            cv2.putText(img, label_text, (x1, y1 - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        # Draw direction arrow
        if directions is not None:
            direction = directions[i]
            cx, cy = int(x_center * w), int(y_center * h)
            dx, dy = direction[0].item(), direction[1].item()
            
            # Scale arrow
            arrow_len = min(width, height) * w * 0.5
            end_x = int(cx + dx * arrow_len)
            end_y = int(cy + dy * arrow_len)
            
            cv2.arrowedLine(img, (cx, cy), (end_x, end_y), (255, 0, 0), 2, tipLength=0.3)
    
    return img


def visualize_predictions(images, predictions, targets=None, save_path=None, max_images=4):
    """
    Visualize detection predictions.
    
    Args:
        images: tensor [B, 3, H, W]
        predictions: list of prediction dicts
        targets: list of target dicts (optional)
        save_path: path to save visualization
        max_images: maximum number of images to visualize
    """
    num_images = min(len(images), max_images)
    fig, axes = plt.subplots(num_images, 2 if targets else 1, figsize=(12, 4 * num_images))
    
    if num_images == 1:
        axes = axes.reshape(1, -1)
    
    for i in range(num_images):
        # Convert image to numpy
        img = images[i].cpu().numpy().transpose(1, 2, 0)
        img = (img * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406]))
        img = np.clip(img, 0, 1)
        img = (img * 255).astype(np.uint8)
        
        # Draw predictions
        if isinstance(predictions[i], dict) and 'boxes' in predictions[i]:
            pred_img = draw_boxes(
                img,
                predictions[i]['boxes'],
                predictions[i].get('labels'),
                predictions[i].get('scores'),
                predictions[i].get('directions'),
                color=(0, 255, 0)
            )
        else:
            pred_img = img
        
        if targets:
            axes[i, 0].imshow(cv2.cvtColor(pred_img, cv2.COLOR_BGR2RGB))
            axes[i, 0].set_title(f'Predictions {i+1}')
            axes[i, 0].axis('off')
            
            # Draw targets
            if isinstance(targets[i], dict) and 'boxes' in targets[i]:
                target_img = draw_boxes(
                    img,
                    targets[i]['boxes'],
                    targets[i].get('labels'),
                    directions=targets[i].get('directions'),
                    color=(255, 0, 0)
                )
            else:
                target_img = img
            
            axes[i, 1].imshow(cv2.cvtColor(target_img, cv2.COLOR_BGR2RGB))
            axes[i, 1].set_title(f'Ground Truth {i+1}')
            axes[i, 1].axis('off')
        else:
            axes[i].imshow(cv2.cvtColor(pred_img, cv2.COLOR_BGR2RGB))
            axes[i].set_title(f'Predictions {i+1}')
            axes[i].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Visualization saved to {save_path}")
    else:
        plt.show()
    
    plt.close()


def plot_training_curves(results, save_path=None):
    """
    Plot training curves.
    
    Args:
        results: list of dicts with training metrics
        save_path: path to save plot
    """
    epochs = [r['epoch'] for r in results]
    total_loss = [r.get('total_loss', 0) for r in results]
    detection_loss = [r.get('detection_loss', 0) for r in results]
    direction_loss = [r.get('direction_loss', 0) for r in results]
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    # Total loss
    axes[0].plot(epochs, total_loss, 'b-', linewidth=2)
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Total Loss')
    axes[0].set_title('Total Loss')
    axes[0].grid(True, alpha=0.3)
    
    # Detection loss
    axes[1].plot(epochs, detection_loss, 'g-', linewidth=2)
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Detection Loss')
    axes[1].set_title('Detection Loss')
    axes[1].grid(True, alpha=0.3)
    
    # Direction loss
    axes[2].plot(epochs, direction_loss, 'r-', linewidth=2)
    axes[2].set_xlabel('Epoch')
    axes[2].set_ylabel('Direction Loss')
    axes[2].set_title('Direction Consistency Loss')
    axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Training curves saved to {save_path}")
    else:
        plt.show()
    
    plt.close()


def visualize_direction_field(image, directions, grid_size=32, save_path=None):
    """
    Visualize direction field as arrows on image.
    
    Args:
        image: numpy array [H, W, 3]
        directions: tensor [H, W, 2] direction field
        grid_size: spacing between arrows
        save_path: path to save visualization
    """
    img = image.copy()
    h, w = img.shape[:2]
    
    # Sample directions on a grid
    for y in range(0, h, grid_size):
        for x in range(0, w, grid_size):
            if y < directions.shape[0] and x < directions.shape[1]:
                dx, dy = directions[y, x]
                
                # Draw arrow
                end_x = int(x + dx * grid_size * 0.4)
                end_y = int(y + dy * grid_size * 0.4)
                
                cv2.arrowedLine(img, (x, y), (end_x, end_y), 
                               (255, 0, 0), 2, tipLength=0.3)
    
    if save_path:
        cv2.imwrite(save_path, img)
        print(f"Direction field saved to {save_path}")
    else:
        plt.figure(figsize=(10, 10))
        plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        plt.axis('off')
        plt.show()
    
    return img


if __name__ == "__main__":
    print("Testing visualization utilities...")
    
    # Create dummy image
    img = np.ones((640, 640, 3), dtype=np.uint8) * 255
    
    # Create dummy boxes
    boxes = torch.tensor([
        [0.5, 0.5, 0.2, 0.3],
        [0.3, 0.7, 0.15, 0.4]
    ])
    labels = torch.tensor([0, 0])
    scores = torch.tensor([0.95, 0.87])
    directions = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    
    # Draw boxes
    result = draw_boxes(img, boxes, labels, scores, directions)
    print(f"Drew {len(boxes)} boxes on image")
    
    # Test direction field
    direction_field = torch.randn(640, 640, 2)
    direction_field = direction_field / direction_field.norm(dim=2, keepdim=True)
    
    result = visualize_direction_field(img, direction_field, grid_size=64)
    print("Direction field visualization complete")
    
    print("Visualization tests passed!")
