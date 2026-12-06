"""Read-only evaluation: no optimizer access, exact state verification, RNG restoration."""
from contextlib import contextmanager
import random
import numpy as np
import torch


# contextmanager 将生成器包装为 with 上下文管理器，yield 之前做准备，之后的 finally 确保即使评价报错也执行恢复。
@contextmanager
# 只读评价保护不是网络层。它保存所有子模块训练状态、state_dict、buffer 和多个随机数生成器的状态；评价时禁止梯度，结束后检查参数与 buffer 逐元素一致，再恢复原状态。此设计防止在线测试改变 Batch
# Norm 统计、随机数序列或后续训练模式。它不能消除使用测试集筛选 checkpoint 所造成的统计选择偏差。
def read_only_evaluation(model):
    # Preserve every module's mode, not just the root mode. Copy state to CPU
    # so the check does not double model storage on the GPU.
    # 记录每个模块原本是 train 还是 eval，不能仅记录顶层标志，因为子模块可能各有模式。
    modes = [(module, module.training) for module in model.modules()]
    # 将 state_dict 的参数与持久 buffer 拷贝到CPU做精确对照；会增加主机内存开销。
    before = {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}
    # Includes buffers that are deliberately not persisted in state_dict.
    # 单独保存全部 named_buffers，覆盖可能不在 state_dict 中的非持久 buffer。
    buffers = {name: tensor.detach().cpu().clone() for name, tensor in model.named_buffers()}
    # 保存 PyTorch CPU 随机数状态。
    cpu_rng = torch.get_rng_state()
    # CUDA 已初始化时保存所有可见卡的随机数状态。
    cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None
    # 保存 Python random 状态。
    python_rng = random.getstate()
    # 保存 NumPy RNG 状态。
    numpy_rng = np.random.get_state()
    try:
        # 切换全模型 eval，关闭训练态随机层。
        model.eval()
        # inference_mode 禁用梯度并减少 autograd 跟踪开销。
        with torch.inference_mode():
            # 把控制权交给 with 内的调用者，进行病例级评价。
            yield
    # finally 保证正常返回和异常时都执行校验及恢复。
    finally:
        try:
            # 读取评价后的权重字典。
            after = model.state_dict()
            # 检查参数/buffer 键集合未改变。
            if set(before) != set(after):
                raise RuntimeError("Evaluation changed state_dict keys")
            for name, original in before.items():
                # 对每个张量使用 torch.equal 精确比较，发现任何修改立即报错。
                if not torch.equal(original, after[name].detach().cpu()):
                    raise RuntimeError("Test evaluation modified model state: " + name)
            # 读取评价后的全部 buffer。
            after_buffers = dict(model.named_buffers())
            if set(buffers) != set(after_buffers):
                raise RuntimeError("Evaluation changed buffer keys")
            for name, original in buffers.items():
                # 检查非持久及持久 buffer 数值是否变化。
                if not torch.equal(original, after_buffers[name].detach().cpu()):
                    raise RuntimeError("Test evaluation modified buffer: " + name)
        # 内层 finally 确保即使模型状态检查失败，也恢复运行模式与随机数。
        finally:
            for module, mode in modes:
                # 逐个恢复模块原 training 标志，保持原有混合状态。
                module.training = mode
            # 恢复 CPU 随机数状态，防止评价消耗随机序列影响后续训练。
            torch.set_rng_state(cpu_rng)
            if cuda_rng is not None:
                # 恢复 CUDA 随机数状态。
                torch.cuda.set_rng_state_all(cuda_rng)
            # 恢复 Python random 状态。
            random.setstate(python_rng)
            # 恢复 NumPy 随机数状态。
            np.random.set_state(numpy_rng)
