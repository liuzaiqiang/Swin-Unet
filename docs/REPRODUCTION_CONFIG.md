# 复现配置
Synapse 224x224，9类别，Swin-Tiny lite，batch 24、epoch 150、base LR 0.05、seed 1234，SGD 0.9、weight decay 0.0001；原代码 batch 非24且可被6整除时按 batch/24缩放LR。目录记录缩放后实际LR。
预训练默认上四级 pretrained_pth/swin/swin_tiny_patch4_window7_224.pth（swin 子目录是新约定，不声称服务器已有）。可通过 PRETRAINED_WEIGHT 显式覆盖。实际 Hash、CUDA、依赖和显存未核实。保留原网络和原损失。独立验证仍以最小验证损失选择，尚未实施 Dice TopN 或完整恢复训练。
