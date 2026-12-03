# Swin-Unet 初步审计
论文：Swin-Unet: Unet-Like Pure Transformer for Medical Image Segmentation，ECCV 2022 Workshops，DOI 10.1007/978-3-031-25066-8_9（论文集2023出版）。
官方代码：https://github.com/HuCaoFighting/Swin-Unet
当前分支初始 SHA：f48f623e226e25b6e395c37207915c50aaa9c776。
当前 lite YAML: embed=96, patch=4, window=7, heads=[3,6,12,24], depths=[2,2,2,2]，不同于 config.py 基础默认 [2,2,6,2]；不能把两者视为同一实际模型。构造函数使用 config.DATA.IMG_SIZE，并非直接使用 img_size 参数；本轮同步配置，限定224。核心 SwinTransformerSys 未调整。
训练原 README：224、24、150 epoch、lr=0.05；实际 trainer SGD momentum=0.9, weight_decay=0.0001, polynomial LR，0.4 CE+0.6 Dice。YACS 中 AdamW/cosine 等字段不代表实际训练器使用它们。作者说明编码器和解码器预训练都重要。
已确认错误：训练集被用作验证集，验证随机增强，默认4类覆盖9类，路径重复拼接，test 使用未定义 volume_path，list_dir 被覆盖，错误空GT指标，资源未及时关闭，batch=1 日志越界。均已针对性修复，尚未动态验证。
剩余：未逐行核对正式论文和完整网络核心；decoder depths 实际生效情况、完整预训练权重覆盖审计、TopN、病例级验证指标、复杂度、彩色 PNG、ACDC 尚未完成。不得将当前版本作为正式论文结果来源。

进一步静态检查核心网络（原始文件未改）：SwinTransformerSys 构造函数约第608行，解码器实际 BasicLayer_up depth 使用反向索引的 depths 而不是 depths_decoder（约684行），wrapper 未传 DECODER_DEPTHS；保留原作者行为。flops() 约776行仅累加 patch embedding、encoder layers 和少量其他项，不能作为完整解码器 FLOPs。需按原作者口径单列，并另行验证完整网络复杂度。第三轮添加有限冒烟入口，NOT RUN。

第五轮：官方2021 trainer.py https://github.com/HuCaoFighting/Swin-Unet/blob/1c8b3e860dfaa89c98fa8e5ad1d4abd2251744f9/trainer.py 只使用训练集，后半程每50轮保存及最后一轮保存。2024更新定义db_val但DataLoader使用db_train，无公开Synapse val.txt。恢复原始固定轮次协议，保持SGD及损失，默认测试最终权重，不使用12例指标挑权重。
