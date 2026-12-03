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

第七轮：提交27节中文学习手册；训练Shell显式预检共享预训练权重默认路径，补CHECKPOINT说明；路径模块准确Git Blob的4组隔离测试已实际执行并通过。全代码逐行200字注释尚未达成。

新增在线只读TopN、两阶段评价、历史记录、Conda自动激活；保持固定最终轮次权重、训练优化器及划分不变。空表面距离保留未定义；真实GPU仍待验收。

明确用户要求：不扩展ACDC或其他数据集。核查现有分支只有Synapse训练、测试及TopN入口；没有其他数据集TopN需要删除。增加专用训练器、在线评价和榜单入口、路径构造的非Synapse拒绝检查；未更改Synapse排名及模型计算逻辑。

新增 Synapse 多 seed 串行后台队列 sh/run_seed_queue.sh；复用现有 train/test 入口，仅后台工具增加可选 wait 与回执，不改训练算法或其他数据集。默认训练；可选每seed训练后测试固定最终权重。

复核后台机制：只加固 background_job.bash 的回执/PID/状态发布错误处理，以及 sh/run_seed_queue.sh 同项目同GPU标识队列 flock 互斥；不改模型、训练参数、TopN或单次入口默认行为。
