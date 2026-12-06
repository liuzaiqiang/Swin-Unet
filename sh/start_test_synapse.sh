#!/usr/bin/env bash
# 统一入口：此文件只委托根目录 test.sh，后者负责解析全部训练配置、预留测试目录及后台启动。
# 使用 Bash 的 BASH_SOURCE 定位脚本自身，不依赖用户当前终端的工作目录，因此从项目根目录、
# sh 子目录或任意绝对路径调用均可；路径存在空格时也应保持完整引用。
# 严格模式避免路径不存在、变量缺失或命令异常后仍继续运行正式测试。
set -euo pipefail
# 服务器自定义 Conda 配置（留空自动识别，可在命令行覆盖）。
# 可通过外部环境变量指定 Conda 主安装目录；空值允许公共脚本自动发现。
export CONDA_BASE="${CONDA_BASE:-}"
# 指定实际模型虚拟环境绝对路径，不要求与项目根目录在同一位置。
export CONDA_ENV_PREFIX="${CONDA_ENV_PREFIX:-}"
# 未指定环境绝对路径时使用默认模型环境名 swin_unet。
export ENV_NAME="${ENV_NAME:-swin_unet}"
# 参数详解（PROJECT_DIR）：项目根目录的绝对路径，是整个工程定位公共资源、配置及输出的基准。使用 BASH_SOURCE 读取脚本文件本身的位置，而非调用者执行命令时的工作目录。根目录启动器直接取脚本父目录，sh 子目录入口需要再上移一级。cd 与 pwd 的组合把相对路径转换成绝对路径。双引号保护目录中的空格及特殊字符；-- 防止目录名称被解释为命令参数。不要在这里硬编码某个服务器用户名。项目迁移到其他服务器时，只要上四级的资源目录仍然符合约定，就无需修改项目源代码。它本身并不代表数据文件夹，不能把项目根目录和共享资源根目录混为一谈。
# 通过脚本所在目录向上一层定位项目，而不是依赖当前终端 pwd。
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
# exec 替换当前脚本进程，不额外创建一层等待测试的 Shell；真正的后台任务由根脚本统一管理。
# exec 把控制权交给根目录 test.sh。独立测试通常只需要 CHECKPOINT 或 RUN_DIR、CUDA_VISIBLE_DEVICES 和可选 SAVE_PNG；模型结构由训练配置恢复，真正的路径校验和后台
# 启动由 test.sh 完成。
exec bash "$PROJECT_DIR/test.sh" "$@"
