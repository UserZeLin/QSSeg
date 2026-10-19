# 方法、权重及迁移约定

## 分割来源

使用 `outputs/quadtree_gpv_lgd_mtd_usa_two2048/results/{USA_A,USA_B}/QGSLIC_STRUCTURAL` 对应的 **GPV_MTD_K481_ISLAND64**。准确函数来源、SHA256及函数提取清单见 `source_provenance.json`。

`dispersion.py` 原样复制；`structural.py` 提取原 `descriptors`、`priority`、`budget_tree`、`refine`，只调整包导入。描述子从每块RGB重新计算，不读取GT或预计算节点缓存。后续vSLIC和连通性调用原配套vendor实现，ISLAND64数值约定与原结果一致。

每块独立2048×2048，原生分辨率不变；ROI2=0.45m、USA=1m。最小叶块64像素、尺度上限256像素意味着不同场景的物理尺度不同。配置在USA_A开发选择后锁定用于USA_B，不是新的盲测结果。

## 保留权重

| 模型 | 结构 | best epoch | seed |
|---|---|---|---|
| ROI2 others GCN | 85输入、两层图卷积hidden64、残差、dropout0.35、2类 | 37 | 42 |
| ROI2 Core MLP | 85→64→32→7、ReLU、dropout0.2 | 78 | 42 |
| USA others GCN | 同GCN结构 | 53 | 42 |
| USA Core MLP | 85→64→32→8、ReLU、dropout0.2 | 105 | 42 |

4个权重与上一版逐文件相同，支持 `torch.load(...,weights_only=True)`，内含各自scaler和类别顺序。USA_A/B共用USA权重。权重原训练基于上一版对象，本次未重新训练或比较其他分类器；本版的对象尺度、特征、邻域和预测会变化，因此不再对照旧对象特征/概率宣称完全复现。

## 85维特征与图

VHR21=RGB、gray、Sobel gradient、absolute Laplacian、5×5 local standard deviation共7个量的核心均值/方差14维，加7维几何。核心为7×7邻域同ID，空核心回退对象。AE64为原生像元中心在对象核心内的均值，缺样本按对象均值/质心采样回退。

每个窗口独立统计颜色、纹理、几何和邻接；只有两个质心归一化坐标按原场景坐标系编码，以保持原权重约定。8邻域接触建立双向图，按新对象质心在原空间split图的归属删除跨split边，加自环后做对称度归一化。没有窗口外图邻居。

该结构方法保留ID可能多连通分量的行为；没有把这些分量擅自拆成更多节点。中心在对应ID的核心中选择，最终按ID填图，所有同ID分量共享对象类别。

## 标签、阈值与输出

ROI2 others=9，USA others=1，其余有效类归另一组。阈值分别0.8、0.25；`p(others)>=threshold`则剔除整ID，后级不补回。

ROI2 MLP输出1 pineapple、2 sugarcane、3 banana、4 wheat、5 water、6 forest、8 overland background；源权重不输出7 plastic。USA输出0 corn、4 sorghum、5 soybeans、24 winter wheat、61 fallow/idle、121 developed、176 grass/pasture、236 double crop。名称沿用项目重编码。NoData统一65535，USA0不能当背景。

GCN另一组含非农田地物，不应把它解释为严格农田标签。原阈值对新对象未重新校准；零剔除或有效类误删都须如实报告，不能强制修改预测来改善展示。

## 部署与输出

本发布版不附带保存分区、预测、精度表或旧核验结果。分割从RGB重新生成，Notebook输出与执行编号初始留空，所有运行结果写入Git忽略的目录。README中的两张PNG仅为静态说明图片。

分割方法和模型权重沿用上述约定，但没有包内旧分区可用于逐像素比对，因此`matches_structural_reference`为未提供，而不是自动通过。运行后可独立核对中心所属对象、ID填图、NoData和概率阈值关系。

三个展示窗含训练/验证像素。evaluation目录仅提供原始评分输入和代码，指标必须部署后重新产生；不附带本地旧预测或旧分数，也不声称独立区域测试。
