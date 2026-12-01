# QSSeg

[English](README.md) · [运行与评价](docs/PAPER_REPRODUCTION.md)

自适应超像素分割与对象级遥感分类。

相关论文：**Cross-Granularity Fusion via Scale-Adaptive Superpixels for Crop Classification and Agricultural Parcel Delineation**。

## 框架概览

![相关论文中的框架示意图](assets/paper_framework.jpg)

*相关论文的概念框架。*

## 分割过程示例

以下三组图展示同一局部区域的处理过程，每张图均为**左侧 ROI2、右侧 ROI1**。图片来自随包 `coarsened` 示例，点击可放大。

| 1. 四叉树划分 | 2. 种子初始化 | 3. 自适应超像素分割 |
|:---:|:---:|:---:|
| [![ROI2 与 ROI1 的四叉树网格及块中心](assets/quadtree_centers.png)](assets/quadtree_centers.png) | [![ROI2 与 ROI1 的超像素初始种子](assets/initial_seeds.png)](assets/initial_seeds.png) | [![ROI2 与 ROI1 的自适应超像素边界](assets/superpixels.png)](assets/superpixels.png) |
| 黄色线为四叉树网格，红点为各块中心。 | 红点为经局部梯度调整后的初始种子。 | 红色线为聚类后形成的超像素边界。 |

[分类结果示例](assets/prediction_fill.png)

## 仓库结构

```text
QSSeg/
├── assets/
├── config/
├── data/
│   ├── ROI1/
│   ├── ROI2/
│   ├── ROI3/
│   └── ROI2_paper/         # 父图输入
│       └── evaluation/    # 评价材料
├── weights/
├── src/qgslic_demo/       # 分割、特征与分类
├── scripts/              # 运行入口
├── notebooks/
├── docs/
└── requirements.txt
```

## 安装

请使用独立的 **Python 3.12** 环境。支持 CPU，GPU 加速可选。

```bash
git clone https://github.com/UserZeLin/QSSeg.git
cd QSSeg
python -m venv .venv
```

Windows PowerShell 执行 `.venv\Scripts\Activate.ps1` 激活环境；Linux/macOS 执行 `source .venv/bin/activate`。随后在仓库根目录运行：

```bash
python -m pip install -r requirements.txt
python scripts/verify_bundle.py
```

## 使用方法

### 1. 运行随包示例

```bash
python scripts/run_demo.py --scene ROI2 --profile proposed --backend cpu --workers 1
```

交互式运行：

```bash
python -m pip install -r requirements-notebook.txt
python -m jupyter lab
```

打开[中文 Notebook](notebooks/01_end_to_end_demo.ipynb)或[英文 Notebook](notebooks/01_end_to_end_demo_en.ipynb)。

### 2. 核对随包 ROI2 参考

```bash
python scripts/reproduce_roi2_paper.py --profile proposed --backend cpu --workers 1
```

输入：`data/ROI2_paper/`；输出：`outputs/proposed_roi2/`。

### 3. 预测自己的地理参考影像

```bash
python scripts/predict_fullscene.py --rgb RGB.tif --alphaearth AE64.tif --model-region ROI2 --profile proposed --backend cpu --workers 1 --output outputs/new_roi2.tif --superpixels outputs/new_roi2_superpixels.tif
```

| 输入 | 要求 |
|---|---|
| `--rgb` | 北向上、带地理参考的 RGB `uint8` GeoTIFF；宽高均 ≥2048；像素完整有效 |
| `--alphaearth` | ≥64 波段；与 RGB 同 CRS 且完整覆盖；保留原生卫星格网 |
| `--model-region` | 可选 `ROI1`、`ROI2`、`ROI3`，使用对应区域配置 |
| `--split`（可选） | 与 RGB 同网格的 0/1/2/255 非语义图分组；新场景可省略 |

只处理一个 2048×2048 裁片时，可指定从 0 开始的行列偏移：

```bash
python scripts/predict_image.py --rgb RGB.tif --alphaearth AE64.tif --model-region ROI2 --profile proposed --backend cpu --row 0 --col 0 --output outputs/single_crop
```

[类别编码](docs/MODEL_CARDS.md) · [评价规则](data/ROI2_paper/evaluation/README.md)

### 4. 查看参数与校验文件

```bash
python scripts/print_parameters.py --profile proposed
python scripts/verify_bundle.py
```

[使用说明](docs/PAPER_REPRODUCTION.md) · [CUDA 配置](docs/GPU_BACKEND.md)

## 其他示例

```bash
python scripts/run_demo.py --scene all --profile coarsened --backend cpu --workers 1
```

ROI1/ROI3 示例使用 `coarsened`。

[代码及数据来源说明](NOTICE.md)。
