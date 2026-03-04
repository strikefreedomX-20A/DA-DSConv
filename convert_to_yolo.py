"""
将各种格式的数据集转换为YOLO格式
支持：COCO, Pascal VOC, 分割mask等格式
"""

import os
import json
import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm
import shutil


def create_yolo_structure(output_dir):
    """创建YOLO格式的目录结构"""
    output_dir = Path(output_dir)
    
    # 创建目录
    for split in ['train', 'val', 'test']:
        (output_dir / split / 'images').mkdir(parents=True, exist_ok=True)
        (output_dir / split / 'labels').mkdir(parents=True, exist_ok=True)
    
    print(f"✓ 创建目录结构: {output_dir}")
    return output_dir


def convert_coco_to_yolo(coco_json_path, images_dir, output_dir, split='train'):
    """
    将COCO格式转换为YOLO格式
    
    COCO格式:
    {
        "images": [{"id": 1, "file_name": "img.jpg", "width": 640, "height": 480}],
        "annotations": [{"image_id": 1, "category_id": 0, "bbox": [x, y, w, h]}],
        "categories": [{"id": 0, "name": "crack"}]
    }
    
    YOLO格式:
    <class_id> <x_center> <y_center> <width> <height>
    所有值归一化到 [0, 1]
    """
    print(f"\n转换COCO格式 → YOLO格式 ({split})")
    
    # 读取COCO标注
    with open(coco_json_path, 'r') as f:
        coco_data = json.load(f)
    
    # 创建图像ID到文件名的映射
    images_dict = {img['id']: img for img in coco_data['images']}
    
    # 按图像分组标注
    annotations_by_image = {}
    for ann in coco_data['annotations']:
        img_id = ann['image_id']
        if img_id not in annotations_by_image:
            annotations_by_image[img_id] = []
        annotations_by_image[img_id].append(ann)
    
    output_dir = Path(output_dir)
    images_dir = Path(images_dir)
    
    converted_count = 0
    
    for img_id, img_info in tqdm(images_dict.items(), desc="转换中"):
        # 获取图像信息
        img_filename = img_info['file_name']
        img_width = img_info['width']
        img_height = img_info['height']
        
        # 复制图像
        src_img = images_dir / img_filename
        dst_img = output_dir / split / 'images' / img_filename
        
        if not src_img.exists():
            print(f"警告: 图像不存在 {src_img}")
            continue
        
        shutil.copy(src_img, dst_img)
        
        # 转换标注
        label_filename = Path(img_filename).stem + '.txt'
        label_path = output_dir / split / 'labels' / label_filename
        
        with open(label_path, 'w') as f:
            if img_id in annotations_by_image:
                for ann in annotations_by_image[img_id]:
                    # COCO bbox: [x, y, width, height] (左上角坐标)
                    x, y, w, h = ann['bbox']
                    category_id = ann['category_id']
                    
                    # 转换为YOLO格式: [x_center, y_center, width, height] (归一化)
                    x_center = (x + w / 2) / img_width
                    y_center = (y + h / 2) / img_height
                    width = w / img_width
                    height = h / img_height
                    
                    # 写入文件
                    f.write(f"{category_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n")
        
        converted_count += 1
    
    print(f"✓ 转换完成: {converted_count} 张图像")


def convert_voc_to_yolo(voc_dir, output_dir, split='train'):
    """
    将Pascal VOC格式转换为YOLO格式
    
    VOC格式 (XML):
    <annotation>
        <size><width>640</width><height>480</height></size>
        <object>
            <name>crack</name>
            <bndbox>
                <xmin>100</xmin><ymin>100</ymin>
                <xmax>200</xmax><ymax>200</ymax>
            </bndbox>
        </object>
    </annotation>
    """
    print(f"\n转换VOC格式 → YOLO格式 ({split})")
    
    try:
        import xml.etree.ElementTree as ET
    except ImportError:
        print("错误: 需要xml库")
        return
    
    voc_dir = Path(voc_dir)
    output_dir = Path(output_dir)
    
    # VOC目录结构
    images_dir = voc_dir / 'JPEGImages'
    annotations_dir = voc_dir / 'Annotations'
    
    if not images_dir.exists() or not annotations_dir.exists():
        print(f"错误: VOC目录结构不正确")
        print(f"需要: {voc_dir}/JPEGImages/ 和 {voc_dir}/Annotations/")
        return
    
    # 类别映射（根据你的数据集修改）
    class_names = ['crack']  # 修改为你的类别
    class_to_id = {name: i for i, name in enumerate(class_names)}
    
    xml_files = list(annotations_dir.glob('*.xml'))
    converted_count = 0
    
    for xml_file in tqdm(xml_files, desc="转换中"):
        # 解析XML
        tree = ET.parse(xml_file)
        root = tree.getroot()
        
        # 获取图像尺寸
        size = root.find('size')
        img_width = int(size.find('width').text)
        img_height = int(size.find('height').text)
        
        # 获取图像文件名
        filename = root.find('filename').text
        
        # 复制图像
        src_img = images_dir / filename
        dst_img = output_dir / split / 'images' / filename
        
        if not src_img.exists():
            print(f"警告: 图像不存在 {src_img}")
            continue
        
        shutil.copy(src_img, dst_img)
        
        # 转换标注
        label_filename = xml_file.stem + '.txt'
        label_path = output_dir / split / 'labels' / label_filename
        
        with open(label_path, 'w') as f:
            for obj in root.findall('object'):
                class_name = obj.find('name').text
                
                if class_name not in class_to_id:
                    print(f"警告: 未知类别 {class_name}")
                    continue
                
                class_id = class_to_id[class_name]
                
                # 获取边界框
                bndbox = obj.find('bndbox')
                xmin = float(bndbox.find('xmin').text)
                ymin = float(bndbox.find('ymin').text)
                xmax = float(bndbox.find('xmax').text)
                ymax = float(bndbox.find('ymax').text)
                
                # 转换为YOLO格式
                x_center = ((xmin + xmax) / 2) / img_width
                y_center = ((ymin + ymax) / 2) / img_height
                width = (xmax - xmin) / img_width
                height = (ymax - ymin) / img_height
                
                f.write(f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n")
        
        converted_count += 1
    
    print(f"✓ 转换完成: {converted_count} 张图像")


def convert_mask_to_yolo(images_dir, masks_dir, output_dir, split='train'):
    """
    将分割mask转换为YOLO格式（使用最小外接矩形）
    
    适用于：
    - 二值mask图像
    - 每个mask对应一个目标
    """
    print(f"\n转换Mask格式 → YOLO格式 ({split})")
    
    images_dir = Path(images_dir)
    masks_dir = Path(masks_dir)
    output_dir = Path(output_dir)
    
    image_files = list(images_dir.glob('*.jpg')) + list(images_dir.glob('*.png'))
    converted_count = 0
    
    for img_file in tqdm(image_files, desc="转换中"):
        # 读取图像
        img = cv2.imread(str(img_file))
        if img is None:
            continue
        
        img_height, img_width = img.shape[:2]
        
        # 查找对应的mask
        mask_file = masks_dir / img_file.name
        if not mask_file.exists():
            # 尝试其他扩展名
            mask_file = masks_dir / (img_file.stem + '.png')
        
        if not mask_file.exists():
            print(f"警告: 找不到mask {mask_file}")
            continue
        
        # 读取mask
        mask = cv2.imread(str(mask_file), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            continue
        
        # 复制图像
        dst_img = output_dir / split / 'images' / img_file.name
        shutil.copy(img_file, dst_img)
        
        # 查找轮廓
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # 创建标注文件
        label_filename = img_file.stem + '.txt'
        label_path = output_dir / split / 'labels' / label_filename
        
        with open(label_path, 'w') as f:
            for contour in contours:
                # 获取最小外接矩形
                x, y, w, h = cv2.boundingRect(contour)
                
                # 过滤太小的区域
                if w < 5 or h < 5:
                    continue
                
                # 转换为YOLO格式
                x_center = (x + w / 2) / img_width
                y_center = (y + h / 2) / img_height
                width = w / img_width
                height = h / img_height
                
                # 类别ID（假设只有一个类别）
                class_id = 0
                
                f.write(f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n")
        
        converted_count += 1
    
    print(f"✓ 转换完成: {converted_count} 张图像")


def split_dataset(source_dir, output_dir, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15):
    """
    将数据集划分为训练集、验证集和测试集
    """
    print(f"\n划分数据集: train={train_ratio}, val={val_ratio}, test={test_ratio}")
    
    source_dir = Path(source_dir)
    output_dir = Path(output_dir)
    
    # 获取所有图像
    image_files = list(source_dir.glob('*.jpg')) + list(source_dir.glob('*.png'))
    
    if len(image_files) == 0:
        print(f"错误: 在 {source_dir} 中没有找到图像")
        return
    
    # 随机打乱
    np.random.shuffle(image_files)
    
    # 计算划分点
    n_total = len(image_files)
    n_train = int(n_total * train_ratio)
    n_val = int(n_total * val_ratio)
    
    # 划分
    train_files = image_files[:n_train]
    val_files = image_files[n_train:n_train + n_val]
    test_files = image_files[n_train + n_val:]
    
    print(f"总计: {n_total} 张图像")
    print(f"训练集: {len(train_files)} 张")
    print(f"验证集: {len(val_files)} 张")
    print(f"测试集: {len(test_files)} 张")
    
    # 复制文件
    for split, files in [('train', train_files), ('val', val_files), ('test', test_files)]:
        for img_file in tqdm(files, desc=f"复制{split}"):
            # 复制图像
            dst_img = output_dir / split / 'images' / img_file.name
            shutil.copy(img_file, dst_img)
            
            # 复制标签（如果存在）
            label_file = img_file.parent / (img_file.stem + '.txt')
            if label_file.exists():
                dst_label = output_dir / split / 'labels' / label_file.name
                shutil.copy(label_file, dst_label)
    
    print("✓ 数据集划分完成")


def verify_yolo_dataset(dataset_dir):
    """验证YOLO格式数据集"""
    print(f"\n验证YOLO数据集: {dataset_dir}")
    
    dataset_dir = Path(dataset_dir)
    
    for split in ['train', 'val', 'test']:
        images_dir = dataset_dir / split / 'images'
        labels_dir = dataset_dir / split / 'labels'
        
        if not images_dir.exists():
            print(f"警告: {images_dir} 不存在")
            continue
        
        image_files = list(images_dir.glob('*.jpg')) + list(images_dir.glob('*.png'))
        label_files = list(labels_dir.glob('*.txt'))
        
        print(f"\n{split}:")
        print(f"  图像数量: {len(image_files)}")
        print(f"  标签数量: {len(label_files)}")
        
        # 检查匹配
        missing_labels = []
        for img_file in image_files:
            label_file = labels_dir / (img_file.stem + '.txt')
            if not label_file.exists():
                missing_labels.append(img_file.name)
        
        if missing_labels:
            print(f"  ⚠ 缺少标签的图像: {len(missing_labels)}")
            if len(missing_labels) <= 5:
                for name in missing_labels:
                    print(f"    - {name}")
        else:
            print(f"  ✓ 所有图像都有对应标签")
        
        # 检查标签格式
        if label_files:
            sample_label = label_files[0]
            with open(sample_label, 'r') as f:
                lines = f.readlines()
                if lines:
                    parts = lines[0].strip().split()
                    if len(parts) == 5:
                        print(f"  ✓ 标签格式正确")
                        print(f"    示例: {lines[0].strip()}")
                    else:
                        print(f"  ⚠ 标签格式可能有误")


def main():
    """主函数 - 交互式转换"""
    print("="*60)
    print("YOLO格式数据集转换工具")
    print("="*60)
    
    print("\n请选择转换类型:")
    print("1. COCO格式 → YOLO")
    print("2. Pascal VOC格式 → YOLO")
    print("3. 分割Mask → YOLO")
    print("4. 划分已有数据集")
    print("5. 验证YOLO数据集")
    
    choice = input("\n请输入选项 (1-5): ").strip()
    
    if choice == '1':
        # COCO转换
        coco_json = input("COCO标注文件路径 (annotations.json): ").strip()
        images_dir = input("图像目录路径: ").strip()
        output_dir = input("输出目录路径: ").strip()
        split = input("数据集划分 (train/val/test) [train]: ").strip() or 'train'
        
        create_yolo_structure(output_dir)
        convert_coco_to_yolo(coco_json, images_dir, output_dir, split)
        verify_yolo_dataset(output_dir)
    
    elif choice == '2':
        # VOC转换
        voc_dir = input("VOC数据集目录路径: ").strip()
        output_dir = input("输出目录路径: ").strip()
        split = input("数据集划分 (train/val/test) [train]: ").strip() or 'train'
        
        create_yolo_structure(output_dir)
        convert_voc_to_yolo(voc_dir, output_dir, split)
        verify_yolo_dataset(output_dir)
    
    elif choice == '3':
        # Mask转换
        images_dir = input("图像目录路径: ").strip()
        masks_dir = input("Mask目录路径: ").strip()
        output_dir = input("输出目录路径: ").strip()
        split = input("数据集划分 (train/val/test) [train]: ").strip() or 'train'
        
        create_yolo_structure(output_dir)
        convert_mask_to_yolo(images_dir, masks_dir, output_dir, split)
        verify_yolo_dataset(output_dir)
    
    elif choice == '4':
        # 划分数据集
        source_dir = input("源数据目录路径 (包含图像和标签): ").strip()
        output_dir = input("输出目录路径: ").strip()
        
        train_ratio = float(input("训练集比例 [0.7]: ").strip() or 0.7)
        val_ratio = float(input("验证集比例 [0.15]: ").strip() or 0.15)
        test_ratio = float(input("测试集比例 [0.15]: ").strip() or 0.15)
        
        create_yolo_structure(output_dir)
        split_dataset(source_dir, output_dir, train_ratio, val_ratio, test_ratio)
        verify_yolo_dataset(output_dir)
    
    elif choice == '5':
        # 验证数据集
        dataset_dir = input("YOLO数据集目录路径: ").strip()
        verify_yolo_dataset(dataset_dir)
    
    else:
        print("无效选项")
        return
    
    print("\n" + "="*60)
    print("转换完成！")
    print("="*60)


if __name__ == '__main__':
    main()
