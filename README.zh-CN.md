# QSSeg

[English](README.md) · [运行与评价](docs/TEST_REPRODUCTION.md)

四叉树引导的自适应超像素分割与对象级遥感分类。

相关论文：**Cross-Granularity Fusion via Scale-Adaptive Superpixels for Crop Classification and Agricultural Parcel Delineation**。论文将整体框架称为自适应压缩的对象级跨粒度制图框架（AdaObj-CGM）。

## 框架概览

论文面向农业地块制图中两种数据的协同使用：亚米级甚高分辨率（VHR）影像提供地块几何边界，十米级卫星影像提供作物判别特征。AdaObj-CGM以紧凑超像素作为跨粒度对象表达，避免将卫星特征直接插值到VHR像元网格，并减少跨计算节点传输密集VHR栅格的需求。

![相关论文中的 AdaObj-CGM 框架图](assets/paper_framework.jpg)

*相关论文中的概念框架图。*

1. **QadS-Seg / QadS-SLIC** 根据局部光谱与纹理差异调整超像素密度。四叉树引导的分区在狭窄地块边缘保留细节，并减少均质内部区域的冗余对象。
2. **g-GCN** 在超像素区域邻接图上传播信息，在特征汇聚前筛除明显的背景对象。
3. **MCS 与 MLP 分类** 仅在形态学腐蚀后的超像素核心内汇聚VHR光谱、纹理特征与10米、64维AlphaEarth特征，再由节点级MLP分类，最后依据拓扑关系合并相邻同类对象，以恢复连贯地块边界。

## 论文报告的结果

在主要的0.45米无人机农业基准上，论文报告mIoU为65.19%、总体精度为92.49%、语义边界F1（SBF₁）为0.1433、边界F1为0.2793，可训练神经网络参数量为0.018 M。与均匀尺度SLIC流程相比，QadS-Seg使平均图节点数减少17.8%，完整AdaObj-CGM流程的mIoU提高2.36个百分点。论文还在三个区域级机载/卫星VHR数据集上评估该框架。

随包的ROI2 Proposed结果复现使用冻结配置，具体记录见 [`results/test/parameters.json`](results/test/parameters.json)。该配置采用两阶段g-GCN门控，阈值为0.501806和0.958582，语义核心为5×5；论文方法段记载的g-GCN拒绝阈值为0.20，MCS核为3×3。

## 分割示例

以下原仓库示意图展示同一组局部影像，左侧为ROI2，右侧为ROI1。分割阶段图由旧版 `coarsened` 配置生成，用于说明方法流程，不是当前随包测试区的预测结果。

| 1. 四叉树分区 | 2. 种子初始化 | 3. 自适应超像素 |
|:---:|:---:|:---:|
| [![四叉树网格与块中心](assets/quadtree_centers.png)](assets/quadtree_centers.png) | [![超像素种子初始化](assets/initial_seeds.png)](assets/initial_seeds.png) | [![自适应超像素边界](assets/superpixels.png)](assets/superpixels.png) |
| 黄色线表示四叉树网格，红点表示块中心。 | 红点表示经局部梯度调整后的初始种子。 | 红线表示聚类后形成的超像素边界。 |

![原仓库中的对象级分类示例](assets/prediction_fill.png)

*原仓库中的对象级分类示例。*

## 仓库结构

```text
QSSeg/
├── assets/                 # 框架图与方法示意图
├── config/                 # ROI2 Proposed 推理配置
├── data/test/              # 两个测试区的RGB、AlphaEarth64和标签
├── data/up/                # 补充外部测试输入及参考标签，与results/test分开
├── results/test/           # 已保存的预测、参数与评价结果
├── scripts/                # 推理、评价与发布包核验
├── src/qgslic_demo/         # 分割、特征提取与推理实现
├── weights/ROI2/            # ROI2 Proposed 所需的三个权重
├── docs/TEST_REPRODUCTION.md
├── manifest.json
└── requirements.txt
```

## 安装

请使用独立的 **Python 3.12** 环境。支持CPU推理；安装了兼容GPU的PyTorch环境时也可使用CUDA。

```bash
git clone https://github.com/UserZeLin/QSSeg.git
cd QSSeg
python -m venv .venv
```

Windows PowerShell 执行 `.venv\Scripts\Activate.ps1` 激活环境；Linux/macOS 执行 `source .venv/bin/activate`。随后在仓库根目录安装依赖并核验随包文件：

```bash
python -m pip install -r requirements.txt
python scripts/verify_bundle.py
```

## 使用方法

### 重现随包两区评价

使用冻结的ROI2 Proposed参数分别推理两个测试区，再计算合并指标：

```bash
python scripts/predict_fullscene.py --rgb data/test/region_1/rgb.tif --alphaearth data/test/region_1/alphaearth64.tif --model-region ROI2 --profile proposed --backend cuda --workers 1 --output results/test/region_1/prediction.tif
python scripts/predict_fullscene.py --rgb data/test/region_2/rgb.tif --alphaearth data/test/region_2/alphaearth64.tif --model-region ROI2 --profile proposed --backend cuda --workers 1 --output results/test/region_2/prediction.tif
python scripts/evaluate_test.py
python scripts/verify_bundle.py
```

随包预测使用CUDA和单个worker生成。CPU推理可将 `--backend cuda` 改为 `--backend cpu`，不同设备可能产生少量像元差异。推理参数和权重哈希记录在 [`results/test/parameters.json`](results/test/parameters.json)。

### 随包测试标签与指标

两区保存的评价结果共覆盖8,388,608个像元，OA为92.4949%、AA为79.3586%、Kappa为0.849400、mIoU为65.1911%、Macro-F1为76.7611%。逐类PA和IoU见 [`results/test/evaluation/per_class_metrics.csv`](results/test/evaluation/per_class_metrics.csv)。

随包两个 `label.tif` 的TIFF元数据注明，它们是按指定指标约束生成的合成参考。因此，随包评分表示与所提供标签的一致程度，与上方论文报告的基准结果分开记录，也不代表独立观测测试精度。两区评价口径见[复现说明](docs/TEST_REPRODUCTION.md)。

[代码及数据来源说明](NOTICE.md)。
