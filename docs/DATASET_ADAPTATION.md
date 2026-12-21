# 数据集适配
仓库根目录上四级作为 SHARED_ROOT。Synapse 数据默认 data/Synapse/train_npz 和 test_vol_h5；列表默认 data/Synapse/lists/lists_Synapse。必须提供共同 train.txt、val.txt（从原训练病例按患者划分）、test_vol.txt。训练时检查病例 ID 交叉并拒绝缺失列表；不自动生成或修改公共划分。
标签：0背景，1 aorta，2 gallbladder，3 left kidney，4 right kidney，5 liver，6 pancreas，7 spleen，8 stomach。名称来自指定 EMCAD 分支 test_synapse.py；仍需真实数据核验，不重映射像素。
保持原训练图像三次插值、标签最近邻，验证禁用随机增强。NPZ/H5 使用 with；统一检查图像、标签形状和标签范围。
默认距离以体素网格计，空表面 HD95=NaN；与 EMCAD 旧空标签政策不完全一致，必须统一评估后才可比较。当前保存无损 NPZ，NIfTI 元数据、彩色图和逐病例 CSV 未实现。
ACDC 为原论文数据集，但当前目标分支没有可核实的专用训练划分及数据适配；ColonDB 不是原论文验证数据集；2026-12-22 为对比实验新增独立适配，见 HOW_TO_RUN.md。

第二轮：添加与 EMCAD 指定分支相同的 overlay_masks 调用、颜色字典构造、透明度、300 DPI、命名，SAVE_PNG=1 启用；仍需真实样本像素级验证。病例指标 CSV 已添加 Dice/HD95（未验收）。

## 第五轮（覆盖早先三划分要求）
官方原始 trainer.py 2021 SHA 1c8b3e860dfaa89c98fa8e5ad1d4abd2251744f9 未使用独立验证集；2024版本 db_val 未被实际加载。官方 train.txt 有2211切片、18病例，test_vol.txt 有12病例。默认按官方患者名单验证，不创建 val.txt，不修改公共数据，测试集不参与选择权重。标签映射与既有 EMCAD 对齐。旧实验协议须隔离。
