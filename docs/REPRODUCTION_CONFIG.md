# 复现配置
Synapse 224x224，9类别，Swin-Tiny lite，batch 24、epoch 150、base LR 0.05、seed 1234，SGD 0.9、weight decay 0.0001；原代码 batch 非24且可被6整除时按 batch/24缩放LR。目录记录缩放后实际LR。
预训练默认上四级 pretrained_pth/swin/swin_tiny_patch4_window7_224.pth（swin 子目录是新约定，不声称服务器已有）。可通过 PRETRAINED_WEIGHT 显式覆盖。实际 Hash、CUDA、依赖和显存未核实。保留原网络和原损失。独立验证仍以最小验证损失选择，尚未实施 Dice TopN 或完整恢复训练。

第五轮覆盖旧说明：作者18/12固定最终轮次协议，不再依据验证Loss保存best。原始README Python3.7；兼容候选安装脚本采用Python3.9、torch1.13.1+cu117、torchvision0.14.1+cu117，属于工程适配而非作者确切版本，未在3090Ti实测。

多服务器安装：自动发现 Conda base，支持显式完整环境 prefix，使用 conda create --prefix；训练/测试共享同一解析逻辑。保留 Python3.9/torch1.13.1+cu117/torchvision0.14.1+cu117 固定组合，官方仅指定 Python3.7，未锁定 torch 版本。当前分支额外依赖及 Python3.9 类型标注是保留3.9的理由。GPU前后向需服务器验收。
