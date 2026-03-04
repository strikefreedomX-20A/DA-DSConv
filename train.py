"""
Training script for YOLOv8 with Direction-Aware Dynamic Snake Convolution.
Uses ultralytics built-in training pipeline for proper loss and metrics.
"""

import torch
import torch.nn as nn
import argparse
from pathlib import Path

from ultralytics import YOLO
import ultralytics.nn.tasks as tasks

# Import and register custom module
from models.da_dsconv import C2f_DADC

# Register C2f_DADC so ultralytics can find it
tasks.C2f_DADC = C2f_DADC


def replace_c2f_with_dadc(model):
    """Replace C2f modules in backbone (layers 4,6,8) with C2f_DADC."""
    modules = model.model.model
    replaced = 0

    for idx, m in enumerate(modules):
        name = m.__class__.__name__
        if ('C2f' in name) and (4 <= idx <= 8):
            try:
                c1 = m.cv1.conv.in_channels
                c2 = m.cv2.conv.out_channels
                n = len(m.m) if hasattr(m, 'm') else 1

                new_m = C2f_DADC(c1=c1, c2=c2, n=n, shortcut=False, e=0.5)

                # Copy ultralytics internal attributes
                for attr in ('i', 'f', 'type'):
                    if hasattr(m, attr):
                        setattr(new_m, attr, getattr(m, attr))

                modules[idx] = new_m
                replaced += 1
                print(f"  Replaced layer {idx}: {name} -> C2f_DADC (c1={c1}, c2={c2}, n={n})")
            except Exception as e:
                print(f"  Could not replace layer {idx}: {e}")

    print(f"Module replacement complete! Replaced {replaced} modules.")
    return model


def main():
    parser = argparse.ArgumentParser(description='Train YOLOv8-DADC')
    parser.add_argument('--data', type=str, required=True, help='Path to data.yaml')
    parser.add_argument('--epochs', type=int, default=300)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--img-size', type=int, default=640)
    parser.add_argument('--device', type=str, default='0')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--save-dir', type=str, default='runs/train')
    args = parser.parse_args()

    # Load pretrained YOLOv8n
    print("Loading YOLOv8n pretrained model...")
    model = YOLO('yolov8n.pt')

    # Replace C2f with C2f_DADC in backbone
    print("Replacing C2f modules with C2f_DADC...")
    model = replace_c2f_with_dadc(model)

    # Train using ultralytics built-in pipeline
    # This handles: loss computation, data augmentation, mAP evaluation, checkpointing
    model.train(
        data=args.data,
        epochs=args.epochs,
        batch=args.batch_size,
        imgsz=args.img_size,
        device=args.device,
        workers=args.workers,
        project=args.save_dir,
        name='yolov8_dadc',
        pretrained=True,
        optimizer='AdamW',
        lr0=0.001,
        lrf=0.01,
        weight_decay=0.0005,
        warmup_epochs=3,
        patience=50,
        save_period=10,
        val=True,
        amp=True,
        exist_ok=True,
    )

    print("Training complete!")


if __name__ == '__main__':
    main()
