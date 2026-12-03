#!/usr/bin/env bash
# 统一入口：此文件只委托根目录 train.sh，后者负责解析全部超参数、预留实验目录及后台启动。
# 使用 Bash 的 BASH_SOURCE 定位脚本自身，不依赖用户当前终端的工作目录，因此从项目根目录、
# sh 子目录或任意绝对路径调用均可；路径存在空格时也应保持完整引用。
set -euo pipefail
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
# exec 替换当前脚本进程，不额外创建一层等待训练的 Shell；真正的后台任务由根脚本统一管理。
exec bash "$PROJECT_DIR/train.sh" "$@"
