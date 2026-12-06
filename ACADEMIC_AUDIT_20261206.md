# Swin-Unet 学术与复现审计（2026-12-06）
目标：liuzaiqiang/Swin-Unet/codex_deal_1；审计起点 feab2db9978fb002246e1d2d23f83883a7047459。
参考 EMCAD_20261117/261129_DySampledtscy_PointRendkndxh 的 sh/run_seed_queue.sh 和 lib/test_output_paths.py。
原作者 https://github.com/HuCaoFighting/Swin-Unet/blob/main/utils.py ；历史训练器 https://github.com/HuCaoFighting/Swin-Unet/blob/1c8b3e860dfaa89c98fa8e5ad1d4abd2251744f9/trainer.py 。

| 项目 | 审计结论 |
|---|---|
| 网络 | 本次不修改核心网络、损失、优化器、学习率缩放、增强和患者划分 |
| 划分 | 18 训练、12 测试，无独立验证集；2024 官方 trainer.py 定义 db_val 却用 db_train 构造 val_loader，不能视为独立验证 |
| Top-N | 每轮测试集 Dice、候选额外 Dice/HD95是用户指定的观察协议。按测试集排名存在选择偏差；论文不得把最优 Top-N 当作无偏独立测试。预先固定最终轮、关闭在线观察或独立外部测试 |
| 空掩膜 | 原作者预测非空 GT 空为 Dice=1/HD95=0，预测为空均为 0/0。此规则反常，但为复现保留。IoU 和 ASSD 非原作者定义，单侧空 IoU=0、双方空 IoU=1，空表面 ASSD=nan |
| 距离单位 | 原作者 MedPy 未传 voxelspacing；网格单位而非 mm |
| 旧结果 | 改动前空掩膜规则不同，旧 Top-N 排名与新测试不可直接比较；保留旧权重不重命名 |
| last | 2021 训练器保存最终 epoch 权重；默认 SAVE_LAST=1，0 可关闭，非最终周期权重独立保留 |
| 复杂度 | 作者 flops() 未完整覆盖解码器，仅报告作者口径，不能称完整网络 FLOPs |
| 环境 | Python3.9 / torch1.13.1+cu117 / torchvision0.14.1+cu117 为已有兼容候选；保留锁定版本，安装脚本增加严格重载及合成推理/指标检查 |
| 验收 | 本次为静态审查与远程代码修改，未在真实 GPU、真实数据和预训练文件上跑安装、训练或完整测试，不能保证运行成功 |

补充：IoU、ASSD 只在独立测试命令中计算；在线候选第二遍仅为 HD95 文件名所需，不重复计算其他表面指标。
