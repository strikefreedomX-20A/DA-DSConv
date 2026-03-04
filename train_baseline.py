"""
Baseline training script: vanilla YOLOv8n without any module replacement.
Used for comparison against YOLOv8-DADC.
"""

import argparse
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description='Train baseline YOLOv8n')
    parser.add_argument('--data', type=str, required=True, help='Path to data.yaml')
    parser.add_argument('--epochs', type=int, default=300)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--img-size', type=int, default=640)
    parser.add_argument('--device', type=str, default='0')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--save-dir', type=str, default='runs/train')
    args = parser.parse_args()

    print("Loading YOLOv8n pretrained model (baseline, no modifications)...")
    model = YOLO('yolov8n.pt')

    model.train(
        data=args.data,
        epochs=args.epochs,
        batch=args.batch_size,
        imgsz=args.img_size,
        device=args.device,
        workers=args.workers,
        project=args.save_dir,
        name='yolov8n_baseline',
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

    print("Baseline training complete!")


if __name__ == '__main__':
    main()
