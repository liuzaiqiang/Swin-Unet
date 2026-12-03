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
