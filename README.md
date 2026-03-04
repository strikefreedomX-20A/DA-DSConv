# Direction-Aware Dynamic Snake Convolution for Thin Object Detection

## Project Overview
This project implements a novel Direction-Aware Dynamic Snake Convolution (DA-DSConv) integrated with YOLOv11 for detecting thin and elongated objects such as road cracks and blood vessels.

## Project Structure
```
.
├── models/
│   ├── da_dsconv.py          # Direction-Aware DSConv implementation
│   ├── yolov11_custom.py     # Modified YOLOv11 with DA-DSConv
│   └── modules.py            # Additional modules
├── utils/
│   ├── dataset.py            # Dataset loading utilities
│   ├── metrics.py            # Evaluation metrics
│   └── visualization.py      # Visualization tools
├── configs/
│   └── yolov11_dadc.yaml     # Model configuration
├── train.py                  # Training script
├── evaluate.py               # Evaluation script
├── report/
│   ├── main.tex              # LaTeX report
│   └── figures/              # Figures for report
└── README.md
```

## Key Innovation
- **Direction-Aware Mechanism**: Predicts the orientation of thin objects to guide DSConv deformation
- **Direction Consistency Loss**: Ensures DSConv deformation aligns with actual object direction
- **Adaptive Integration**: Combines direction prediction with dynamic snake convolution

## Requirements
- Python 3.8+
- PyTorch 2.0+
- ultralytics (YOLOv11)
- OpenCV
- NumPy

## Installation
```bash
pip install torch torchvision ultralytics opencv-python numpy matplotlib
```

## Usage
### Training
```bash
python train.py --config configs/yolov11_dadc.yaml --data crack_dataset
```

### Evaluation
```bash
python evaluate.py --weights runs/train/exp/weights/best.pt --data crack_dataset
```

## Citation
If you use this code, please cite:
```
@article{direction_aware_dsconv_2024,
  title={Direction-Aware Dynamic Snake Convolution for Thin Object Detection},
  author={Your Name},
  year={2024}
}
```
