"""Resolve a formal evaluation checkpoint without selecting by test metrics."""
import json
import sys
from pathlib import Path


# 从训练目录解析正式测试权重。优先允许用户显式选择指定文件；未指定时采用最后一轮策略，不按测试 Dice 自动挑最优 Top-N。新版 Last 文件名含评价指标，因此通过 last.json 索引获取真实路径，而不是假定
# 总叫 last.pth。
def resolve_checkpoint(run_dir, run_config, explicit=None):
    # 只接受当前18/12正式协议，并拒绝冒烟训练产物。
    if run_config.get("protocol") != "author18-12_fixed_final_epoch" or run_config["args"].get("smoke_test"):
        raise ValueError("Incompatible protocol or smoke run")
    # 用户显式传 CHECKPOINT 时直接规范化为绝对路径，后续测试入口另行校验文件及配置是否匹配。
    if explicit:
        return Path(explicit).expanduser().resolve()
    args = run_config["args"]
    # 兼容早期作者式实验，没有 save_last 字段时尝试原零基最后轮文件名。
    if "save_last" not in args:
        # Compatibility with runs created before the SAVE_LAST switch existed.
        name = "epoch_{}.pth".format(args["max_epochs"] - 1)
    # SAVE_LAST=1 表示训练结束应当保存最终轮权重。
    elif args["save_last"] == 1:
        # 找到新版 Last 的索引文件。
        index = Path(run_dir) / "last.json"
        # 优先从 JSON 读取动态名称，旧实验没有该索引时兼容 last.pth。
        name = json.loads(index.read_text(encoding="utf-8"))["checkpoint"] if index.is_file() else "last.pth"
        # 限制索引名称只能是文件 basename，避免引用训练目录外的路径。
        if Path(name).name != name:
            raise ValueError("Invalid final checkpoint filename in last.json")
    # 关闭 Last 后无默认最终权重，因此必须明确指定 Top-N 或固定轮次候选。
    elif args["save_last"] == 0:
        raise ValueError("SAVE_LAST=0: no final checkpoint; specify CHECKPOINT explicitly or train with SAVE_LAST=1")
    else:
        raise ValueError("Invalid save_last in training config")
    # 组合训练目录与文件名并返回绝对路径。
    return (Path(run_dir) / name).expanduser().resolve()


# 脚本也可被 Shell 单独执行，用于启动正式测试前的权重解析检查。
if __name__ == "__main__":
    root = Path(sys.argv[1])
    config = json.loads((root / "config.json").read_text())
    print(resolve_checkpoint(root, config, sys.argv[2] if len(sys.argv) > 2 else None))
