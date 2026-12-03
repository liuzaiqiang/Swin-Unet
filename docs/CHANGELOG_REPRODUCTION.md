# 首轮改造
- project_paths.py：共享路径、病例级交叉检查、实际学习率等超参数目录；不修改公共文件。
- train.py/config.py/YAML：同步输入尺寸，类别数固定9，路径与权重检查，不覆盖列表参数，保存配置。
- trainer.py：验证使用正确数据集并禁用随机增强；修复 batch=1 日志问题、常量归一化；保留损失与优化器。
- datasets/dataset_synapse.py：及时关闭 NPZ/H5、数据有效性检查。
- test.py/utils.py：明确测试列表和权重，严格加载，独立日志，修正空标签错误，保存无损数组，不伪造物理 spacing。
- vision_transformer.py：修正 shape mismatch 日志，报告预训练映射并检查编码器/解码器匹配。
- train.sh/test.sh：默认上四级，核心参数显式传递。
以上属于静态修复，未动态验证；不是完整验收。核心网络文件未修改。

第二轮：增设数据列表和权重 SHA256、训练配置快照测试恢复、病例 CSV、EMCAD overlay 同款可选 PNG。仅路径模块原 blob 四项隔离测试 PASS，新增动态流程 NOT RUN。

第三轮新增独立短训练入口，有限梯度、参数更新检查及同一实例 checkpoint 重载输出比较；正式测试拒绝冒烟权重。真实 GPU 测试 NOT RUN。

第四轮：两份 Shell 默认后台启动；新增 background_job.bash 公共函数，记录实际 Python PID、监控进程 PID、任务退出码和完整命令；Python 入口支持预留实验目录，训练日志集中 logs/，测试使用独立结果目录。保留原有超参数、模型和损失，不改变数据划分。

第五轮：恢复作者18/12固定轮次，检查官方患者名单；不强制val.txt；配置/测试明确协议，增加sh统一入口、独立后台安装脚本与候选依赖，禁用会随机划分及写入公共数据的旧转换脚本。未验证真实GPU。

第六轮：补充Shell核心参数逐项长注释和关键Python类/函数的学习注释；NumPy调整为1.24.4满足MedPy>=1.24要求，约束OpenCV版本。全工程每行200字注释未完成。
