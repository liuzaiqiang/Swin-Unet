# 验收报告（首轮静态修复，未验收）
目标初始 SHA：f48f623e226e25b6e395c37207915c50aaa9c776。EMCAD 只读参考 SHA：49ad12e699e2b0366a2be9d3d490ed4f9c1f3885。
当前执行环境无法通过 git DNS 克隆仓库，GitHub API 可读写；真实服务器、数据、预训练权重和 GPU 不可访问。
本次未运行完整训练或测试。
| 项目 | 状态 |
|---|---|
| GitHub 源码读取 | PASS |
| 代码静态人工审计（部分文件） | PASS |
| Python/Shell 语法自动检查 | NOT RUN |
| 模型实例化、真实权重加载 | BLOCKED |
| 前向/反向/更新 | NOT RUN |
| 真实数据、验证、短训练 | BLOCKED |
| Checkpoint 重载、测试、预测保存 | NOT RUN |
| GPU 显存、耗时 | BLOCKED |
| ACDC | NOT RUN |
| ColonDB | NOT RUN |
最终状态：不得开展正式训练，需先验证并解决剩余问题。

## 补充：路径模块隔离单元测试
本地人工同步远程 project_paths.py，git hash-object 核对为 ee5c39815d9f7a4d72ddd47f55868e56861885dd（第一轮提交的准确 blob）。
实际使用 tempfile.TemporaryDirectory 和模拟病例名运行：
- PASS：无交叉的 train/val/test_vol。
- PASS：同一病例不同切片进入训练和验证时抛出 ValueError。
- PASS：缺失 val.txt 时抛出 FileNotFoundError。
- PASS：两次 reserve_run_dir 创建不同目录，包含实际 lr、batch、epoch 等。
第二轮仅追加 hash 函数，以上测试不覆盖新增代码；真实训练、可视化仍为 NOT RUN。

第三轮：已实现有限真实训练入口，但 GPU/权重/数据不可用，未运行。所有模型动态验收状态仍为 BLOCKED 或 NOT RUN。

第四轮：后台启动代码已修改；真实服务器任务、GPU训练与测试未执行，不据此提升模型验收状态。

第五轮：此前独立验证流程已被作者协议替代。此轮未执行真实数据/GPU或环境安装；不能沿用旧三划分验收结论。新冒烟测试仅两个训练Batch及同实例权重重载，不涉及测试集。

第六轮：GitHub API可访问，隔离执行容器git ls-remote因DNS无法解析github.com失败，未在本地完整克隆或运行本分支。依赖约束依据官方文档修正，但未实际安装。

## 第七轮真实隔离测试
通过 GitHub API 读取 project_paths.py，再将完整源码同步至隔离 Linux 容器。git hash-object 核对为 54999831edc0b178b8af81f81276fbfb3f28d243，与远程 blob 一致。实际运行 Python 测试结果：
- PASS：模拟嵌套四级项目，SHARED_ROOT 与 DEFAULT_PRETRAINED 均正确。
- PASS：模拟18/12官方患者名单，无 val.txt 仍通过，SHA256只包含两份正式清单。
- PASS：训练名单混入测试患者时拒绝。
- PASS：实际调用路径CLI，batch12、base_lr0.05、smoke=1 得到 lr_0.025、epochs_1、SMOKE_TEST，连续调用创建不同运行目录。
上述测试只覆盖路径/名单校验/实验目录，不使用真实医学数据、权重、GPU；全部Shell及模型动态验收仍未执行。完整仓库克隆被容器DNS阻断。

在线TopN新增后真实12病例评价、参数只读验证、Conda激活和GPU训练未在目标服务器执行；冒烟仍不读取12例。

## TopN隔离验收
实际将 synapse_topk.py 与 evaluation_guard.py 完整源码复制到Linux容器，git hash-object 分别为 81dc4e61b14881870f4ea210c205869f7319dbbc、ec6b26595922174ca11d2f13ecbfb9dbd279a6ba，与远程一致。PASS：300轮模拟排名、阈值边界、同分、淘汰、固定轮次文件保留、manifest、未定义HD95命名；PASS：CPU Linear/BatchNorm/Dropout只读前向、参数和Buffer精确一致、模式与Python/NumPy/Torch RNG恢复；PASS：故意原地修改参数时被检测并抛出异常。上述不是实际Swin-Unet、真实数据或GPU验收，也未实测完整Shell和Conda激活。

多种子队列：隔离 Linux Bash 模拟测试通过三seed训练严格串行、训练后测试串行、失败停止、允许继续但最终非零退出、非Synapse及非法/重复seed拒绝；bash -n 两个改动脚本通过。模拟入口非真实训练，真实GPU/Conda未执行。

本轮 Linux 实测（隔离模拟入口，非实际GPU）：修改前两个脚本的远程Blob一致；修改后本地Blob background_job.bash=4f79f38a4df766624da527609d056435dd8c096c，sh/run_seed_queue.sh=99ec45ab873e28e5351f223aa02432628003daa9。三seed训练/测试严格顺序 PASS；队列提交0.036s、单次模拟0.025s返回（后台任务0.5s）PASS；后台退出0/7准确记录 PASS；失败停止/继续 PASS；同GPU重复队列拒绝75 PASS；TERM停止后续种子 PASS；非法、重复、非Synapse拒绝 PASS。真实服务器、Conda、GPU与完整训练未执行。

最新需求覆盖此前重复seed拒绝规则：重复seed现为合法输入；需验证每项独立回执、串行运行及匹配自动测试。此次变更的真实GPU运行未执行。

秒级时间戳变更：真实GPU未执行；此前序号命名的验收不代表此次变更已运行验收。

本轮元数据增强：源码修改与远程提交；真实3090Ti、Conda、真实Synapse训练/测试均未执行。不得将此前的模拟验收视为本次实际模型验收。

本轮新增 run_metadata.py 隔离 CPU 实测：git hash-object=b180d10949ea0459c5fe57446e42c7f9db839648 与远程Blob一致；JSON写入、UTF-8实验目的、SGD默认值序列化、日志同步输出、Torch CPU RNG不变、环境变量允许列表及拒绝覆盖旧JSON均PASS。测试为PyTorch CPU环境，不是目标Conda版本；完整Shell启动与CUDA/真实数据仍NOT RUN。

文件加载审计：本地 CPU 环境 file_load_audit.py 的 git hash-object=7d88bd2de1391e44672e304c7eed103aebb4688c，与拟提交Tree中的Blob一致。早期日志复制、同路径成功去重、缺失文件异常原样抛出、CPU Linear严格权重加载、3轮×2 DataLoader workers的主进程去重均PASS。真实Synapse数据、目标Conda/GPU、完整入口未运行。新增Shell预检缺失权重/配置时生成 logs/launch_failure_*.log，尚未在目标服务器执行。
