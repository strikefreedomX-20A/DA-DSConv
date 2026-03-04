"""
Dataset utilities for crack detection
"""

import torch
from torch.utils.data import Dataset, DataLoader
import cv2
import numpy as np
from pathlib import Path
import random


class CrackDataset(Dataset):
    """
    Dataset for crack/thin object detection.
    Supports YOLO format annotations.
    """
    def __init__(self, img_dir, label_dir, img_size=640, augment=False):
        self.img_dir = Path(img_dir)
        self.label_dir = Path(label_dir)
        self.img_size = img_size
        self.augment = augment

        # Get all image files
        self.img_files = sorted(list(self.img_dir.glob('*.jpg')) +
                                list(self.img_dir.glob('*.png')))

        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def __len__(self):
        return len(self.img_files)

    def _augment(self, image, boxes):
        """Simple data augmentation using OpenCV."""
        h, w = image.shape[:2]

        # Random horizontal flip
        if random.random() < 0.5:
            image = cv2.flip(image, 1)
            if len(boxes) > 0:
                boxes = [[1.0 - b[0], b[1], b[2], b[3]] for b in boxes]

        # Random vertical flip
        if random.random() < 0.5:
            image = cv2.flip(image, 0)
            if len(boxes) > 0:
                boxes = [[b[0], 1.0 - b[1], b[2], b[3]] for b in boxes]

        # Random brightness/contrast
        if random.random() < 0.3:
            alpha = random.uniform(0.8, 1.2)  # contrast
            beta = random.uniform(-20, 20)     # brightness
            image = cv2.convertScaleAbs(image, alpha=alpha, beta=beta)

        return image, boxes

    def __getitem__(self, idx):
        # Load image
        img_path = self.img_files[idx]

        # Use cv2.imdecode for Chinese path support
        try:
            image = cv2.imdecode(np.fromfile(str(img_path), dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f"Failed to load image: {img_path}")
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        except Exception as e:
            print(f"Error loading image {img_path}: {e}")
            image = np.zeros((self.img_size, self.img_size, 3), dtype=np.uint8)

        # Load labels
        label_path = self.label_dir / f"{img_path.stem}.txt"
        boxes = []
        class_labels = []
        directions = []

        if label_path.exists():
            try:
                with open(label_path, 'r') as f:
                    for line in f:
                        parts = line.strip().split()
                        if len(parts) >= 5:
                            class_id = int(parts[0])
                            x_center, y_center, width, height = map(float, parts[1:5])

                            if all(0 <= v <= 1 for v in [x_center, y_center, width, height]):
                                boxes.append([x_center, y_center, width, height])
                                class_labels.append(class_id)

                                if width > height:
                                    direction = [1.0, 0.0]
                                else:
                                    direction = [0.0, 1.0]
                                directions.append(direction)
            except Exception as e:
                print(f"Error loading labels {label_path}: {e}")

        # Augmentation
        if self.augment:
            image, boxes = self._augment(image, boxes)

        # Resize and normalize
        image = cv2.resize(image, (self.img_size, self.img_size))
        image = image.astype(np.float32) / 255.0
        image = (image - self.mean) / self.std
        image = torch.from_numpy(image.transpose(2, 0, 1)).float()

        # Convert to tensors
        if len(boxes) > 0:
            boxes = torch.tensor(boxes, dtype=torch.float32)
            class_labels = torch.tensor(class_labels, dtype=torch.long)
            directions = torch.tensor(directions, dtype=torch.float32)
        else:
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            class_labels = torch.zeros((0,), dtype=torch.long)
            directions = torch.zeros((0, 2), dtype=torch.float32)

        targets = {
            'boxes': boxes,
            'labels': class_labels,
            'directions': directions
        }

        return image, targets


def collate_fn(batch):
    """Custom collate function for batching"""
    images = []
    targets = []
    
    for img, target in batch:
        images.append(img)
        targets.append(target)
    
    images = torch.stack(images, 0)
    
    return images, targets


def create_dataloaders(data_path, img_size=640, batch_size=16, workers=4):
    """
    Create train and validation dataloaders.
    
    Args:
        data_path: Path to dataset root
        img_size: Image size
        batch_size: Batch size
        workers: Number of workers
    
    Returns:
        train_loader, val_loader
    """
    data_path = Path(data_path)
    
    # Create datasets
    train_dataset = CrackDataset(
        img_dir=data_path / 'train' / 'images',
        label_dir=data_path / 'train' / 'labels',
        img_size=img_size,
        augment=True
    )
    
    val_dataset = CrackDataset(
        img_dir=data_path / 'val' / 'images',
        label_dir=data_path / 'val' / 'labels',
        img_size=img_size,
        augment=False
    )
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=workers,
        collate_fn=collate_fn,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        collate_fn=collate_fn,
        pin_memory=True
    )
    
    return train_loader, val_loader


# Dummy dataset for testing
class DummyCrackDataset(Dataset):
    """Dummy dataset for testing without real data"""
    def __init__(self, num_samples=100, img_size=640):
        self.num_samples = num_samples
        self.img_size = img_size
    
    def __len__(self):
        return self.num_samples
    
    def __getitem__(self, idx):
        # Generate random image
        image = torch.randn(3, self.img_size, self.img_size)
        
        # Generate random boxes
        num_boxes = np.random.randint(1, 5)
        boxes = torch.rand(num_boxes, 4)
        boxes[:, 2:] = boxes[:, 2:] * 0.3 + 0.1  # width, height
        
        labels = torch.zeros(num_boxes, dtype=torch.long)
        directions = torch.randn(num_boxes, 2)
        directions = directions / directions.norm(dim=1, keepdim=True)
        
        targets = {
            'boxes': boxes,
            'labels': labels,
            'directions': directions
        }
        
        return image, targets


if __name__ == "__main__":
    print("Testing dataset utilities...")
    
    # Test dummy dataset
    dataset = DummyCrackDataset(num_samples=10)
    print(f"Dataset size: {len(dataset)}")
    
    image, targets = dataset[0]
    print(f"Image shape: {image.shape}")
    print(f"Boxes shape: {targets['boxes'].shape}")
    print(f"Directions shape: {targets['directions'].shape}")
    
    # Test dataloader
    loader = DataLoader(dataset, batch_size=4, collate_fn=collate_fn)
    images, targets = next(iter(loader))
    print(f"Batch images shape: {images.shape}")
    print(f"Batch size: {len(targets)}")
    
    print("Dataset tests passed!")
