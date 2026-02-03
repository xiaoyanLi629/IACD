VisDrone数据集下载说明

# VisDrone Dataset Download Instructions

## 官方下载链接

由于GitHub限制，请手动下载：

1. **训练集** (约1.5GB):
   https://github.com/VisDrone/VisDrone-Dataset/releases/download/v1.0/VisDrone2019-DET-train.zip

2. **验证集** (约150MB):
   https://github.com/VisDrone/VisDrone-Dataset/releases/download/v1.0/VisDrone2019-DET-val.zip

3. **测试集** (约500MB):
   https://github.com/VisDrone/VisDrone-Dataset/releases/download/v1.0/VisDrone2019-DET-test-dev.zip

## 备用下载方式

### 方式1: 使用Kaggle
```bash
pip install kaggle
kaggle datasets download -d akhilmathew/visdrone-dataset
```

### 方式2: 使用百度网盘
官方百度网盘链接: https://pan.baidu.com/s/1K-JtLnlHw98UuBDrYJvw3A

## 数据集结构

下载解压后应有如下结构：
```
VisDrone/
├── VisDrone2019-DET-train/
│   ├── images/       # 6,471 images
│   └── annotations/  # YOLO format annotations
├── VisDrone2019-DET-val/
│   ├── images/       # 548 images
│   └── annotations/
└── VisDrone2019-DET-test-dev/
    ├── images/       # 1,610 images
    └── annotations/
```

## 类别定义

VisDrone包含10个类别：
0: ignored regions
1: pedestrian
2: people
3: bicycle
4: car
5: van
6: truck
7: tricycle
8: awning-tricycle
9: bus
10: motor

## 使用说明

将下载的zip文件放到此目录，然后运行：
```bash
unzip VisDrone2019-DET-train.zip
unzip VisDrone2019-DET-val.zip
unzip VisDrone2019-DET-test-dev.zip
```
