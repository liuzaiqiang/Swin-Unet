# 运行方法（未验收，不要直接长训）
先激活单独的 Swin-Unet 环境，检查 requirements.txt 和目标 CUDA 兼容性。不得破坏 EMCAD 环境。
```bash
python -m compileall -q .
bash -n train.sh test.sh
python -c 'import torch; print(torch.__version__, torch.cuda.is_available())'
```
准备公共独立患者划分 train.txt、val.txt、test_vol.txt 以及预训练文件。训练默认包含每轮验证，按验证损失选 best。以下是完成动态验收后才能使用的正式入口：
```bash
CUDA_VISIBLE_DEVICES=0 bash train.sh
RUN_DIR=/实际训练目录 CUDA_VISIBLE_DEVICES=0 bash test.sh
```
可使用 LIST_DIR、DATA_DIR、PRETRAINED_WEIGHT、BATCH_SIZE、MAX_EPOCHS、BASE_LR 等覆盖默认。不要将 MAX_EPOCHS=1 等同于已实现限制 batch 的冒烟测试；当前无正式冒烟入口。当前测试 is_savenii 兼容旧名称但输出 NPZ，尚无 NIfTI、PNG、对比图和汇总工具。ACDC 尚未适配，ColonDB 非原论文实验。详细状态见 SMOKE_TEST_REPORT。

第二轮：测试从 config.json 恢复模型配置，核对三份划分列表 SHA256；历史旧权重若缺 config.json 或 manifest_sha256 不可直接使用。设置 RUN_DIR=/实际训练目录 SAVE_PNG=1 bash test.sh 可额外输出与 EMCAD 同款 overlay PNG（尚未动态验证）。case_metrics.csv 保存逐病例器官 Dice/HD95。空表面 HD95 保留 NaN。真实冒烟入口仍未实现。

第三轮新增有限真实数据训练入口：`SMOKE_TEST=1 CUDA_VISIBLE_DEVICES=0 bash train.sh`。最多2个训练 batch 和1个验证 batch，输出位于 SMOKE_TEST 目录，有限梯度、参数更新、验证、同一模型实例严格重载对比。尚未实际运行；不等同于重新实例化或正式测试验收。正式测试拒绝 smoke 权重。前文关于没有冒烟入口的描述由此更新。
