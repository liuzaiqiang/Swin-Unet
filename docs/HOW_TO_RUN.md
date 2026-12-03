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

## 后台启动（第四轮更新）
train.sh 与 test.sh 均默认 nohup 后台运行，无须外部 nohup 或 &；冒烟测试同样后台运行。先激活所需 Conda 环境，再运行原命令。启动时终端返回 RUN_OUTPUT、LOG_FILE、PID_FILE、EXIT_CODE_FILE 和实际 Python PID。训练启动日志集中在项目根目录 logs/（与 EMCAD 一致），内部 train.log 仍保留；测试启动日志位于本次独立测试结果目录。训练权重目录由 project_paths.py 预留，记录实际生效学习率。
使用 tail -f 查看启动时打印的 LOG_FILE；使用 ps -p "$(cat /实际运行目录/job.pid)" -o pid,stat,etime,args 查看 Python 进程；job.exit_code 仅在任务退出后生成，0 表示程序正常退出，非0表示失败或信号终止。启动脚本返回0仅表示已提交任务，不能视为训练成功。断开SSH不会因 SIGHUP 中断正常的 nohup 任务，但系统重启、平台回收、OOM 等仍会终止进程。停止前请核对 PID 对应命令和 RUN_ID，避免 PID 复用误杀。
