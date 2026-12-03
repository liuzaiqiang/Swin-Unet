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

## 在线 TopN（新需求覆盖此前“不在线观察”描述）
默认每轮训练后只读完整12病例 Dice；符合阈值和排名才重新完整评价 Dice/HD95/IoU/ASSD，权重名 epoch_001_dice_XX.XXXX_hd95_XX.XXXX.pth（轮次从1开始，Dice百分数，HD95网格单位）。缺失表面时保留 nan/JSON null 与 undefined count，沿用本分支空掩膜策略；ASSD是对称平均表面距离。榜单记录 validation_metrics.csv、synapse_topk_history.csv/.jsonl、synapse_topk_manifest.json。SYNAPSE_ONLINE_EVAL_ENABLED=0 完全关闭在线测试；SYNAPSE_TOPK_ENABLED=0 在线仅保存 best.pth；N默认6，阈值默认0（不同于 EMCAD 84.10）。固定最终轮次权重仍保存；测试默认固定最终轮次，显式 CHECKPOINT 可读取候选。测试集不更新参数，但用于榜单筛选仍属于测试驱动模型选择，不是独立无偏测试。建议论文固定最终权重或独立外部测试。冒烟自动关闭观察。
训练测试前自动激活 CONDA_BASE（默认 /home/mlf/anaconda3）及 CONDA_ENV_PREFIX（默认该base下envs/swin_unet），均可通过环境变量覆盖。安装入口仍负责创建环境，不激活尚未创建的环境。

两份 sh/start_*_synapse.sh 的文件顶部也暴露 Conda 配置（训练入口另有 TopN 四项开关）；它们导出变量再委托根脚本。建议直接编辑常用的 sh/ 入口或命令行覆盖，不要分别维护两份不同默认值。正式测试与在线完整评价现在使用同一四指标函数。EMCAD 原代码的单侧空掩膜约定不同，本分支不复制其错误完美Dice/零距离约定，跨模型比较需统一评价器。候选权重因空表面可能包含 hd95_nan，不能解释为0。新增 synapse_evaluation_timing.csv。

## 数据集范围（明确限制）
当前分支仅适配 Synapse。在线 TopN、每轮12例评价、候选权重、排行榜、在线评价路径仅适用于 Synapse。ACDC及任何其他数据集不扩展、不加入TopN；训练入口、专用训练器、在线评价入口及实验路径函数均拒绝非Synapse调用。未来若另行适配其他数据集，应保留各自原作者协议，不复用Synapse在线榜单。
