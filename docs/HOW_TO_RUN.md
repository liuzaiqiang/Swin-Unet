# 当前运行手册（18/12 作者协议）
原论文与2021年原始 trainer.py 没有独立验证训练过程，当前默认不再要求 val.txt，使用18训练病例、12测试病例和固定最终轮次权重。旧三划分实验不兼容，保留历史产物。未在真实GPU环境验收。
```bash
bash sh/install_swin_unet.sh
# 安装任务结束、job.exit_code=0 后：
conda activate swin_unet
SMOKE_TEST=1 bash sh/start_train_synapse.sh
# 完整验收后才正式运行：
bash sh/start_train_synapse.sh
RUN_DIR=/实际训练目录 SAVE_PNG=1 bash sh/start_test_synapse.sh
```
根目录 train.sh/test.sh 是等价入口。所有五个 .sh 默认后台运行。测试默认读取 config.json 对应最终 epoch_{max_epochs-1}.pth；原始150轮即 epoch_149.pth。不要用12例挑选最佳权重。SMOKE_TEST 不读取测试数据，仅训练2个batch和重载。无独立 validate 命令，因为没有独立验证集；12例通过测试入口进行评价。
公共路径以项目根目录向上四级为锚点；数据 data/Synapse/train_npz、test_vol_h5、lists/lists_Synapse，预训练 pretrained_pth/swin/swin_tiny_patch4_window7_224.pth。可用 DATA_DIR/LIST_DIR/PRETRAINED_WEIGHT 显式覆盖。输出 model_pth 为项目私有，正式测试需指定 RUN_DIR。
日志集中 logs/，PID/退出码在运行目录。tail -f 启动时打印的 LOG_FILE。job.exit_code=0 只表示程序正常退出。所有真实GPU/数据、环境安装均待验收。

训练Shell会显式解析并检查默认 PRETRAINED_WEIGHT 文件（项目上四级），Python 默认仍一致。新增 [模型中文学习手册](SWIN_UNET_LEARNING_GUIDE.md)，27节，6790个汉字（不含英文及标点）。
