"""Read-only complexity and first-forward diagnostics; no extra model inference."""
import logging
from run_metadata import persist_json

# 记录模型参数量和原作者理论 FLOPs 估算，不增加实际前向传播。参数数量通过 numel() 统计，FLOPs 调用模型内置方法；该方法未完整统计 decoder，因此不能直接当作整网精确计算量，与 EMCAD 或其他
# 论文比较时要统一统计范围。
def log_complexity(model, root):
    payload = {
        # 统计所有注册参数的标量元素数量，不包含普通 buffer。
        "parameters_total": sum(p.numel() for p in model.parameters()),
        # 只统计 requires_grad=True 的参数，反映可训练参数总量。
        "parameters_trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
        # 记录复杂度计算方法名称，避免混淆不同工具口径。
        "method": "author SwinTransformerSys.flops()",
        # 明确指出作者 FLOPs 主要覆盖 patch embedding 和 encoder，decoder 未完整计入。
        "scope": "patch embedding, encoder and author tail terms; decoder not fully counted",
        # 记录参考输入形状，单通道 CT 在包装层重复为3通道。
        "input_shape": [1, 1, 224, 224],
    }
    try:
        # 调用核心模型的理论复杂度函数，不送入实际 Tensor。
        payload["author_flops_raw"] = float(model.swin_unet.flops())
        # 除以10^9 转为 G 单位。
        payload["author_flops_G"] = payload["author_flops_raw"] / 1e9
    # 计算失败只记录异常，不改变模型层或训练策略。
    except Exception as exc:
        payload["author_flops_error"] = str(exc)
        logging.warning("AUTHOR_FLOPS_FAILED %s", exc)
    # 保存结构化复杂度信息到模型实验目录。
    persist_json(root / "model_complexity.json", payload)

# 为首次真实 forward 注册诊断钩子。它不额外执行模型，只在已有训练前向过程中记录各 stage 输入张量形状，便于观察从 BCHW 到 token 网格的变化。
def log_first_forward_stages(model):
    handles = []
    # 创建闭包，为每个模块绑定易识别的名称。
    def hook(name):
        # forward pre-hook 在模块真正执行前读取输入，不修改输入或输出。
        def report(module, inputs):
            # 取第一个位置输入张量，部分模块也可能没有可识别 shape。
            x = inputs[0] if inputs else None
            # 记录模块路径、真实类型与输入张量尺寸。
            logging.info("FIRST_FORWARD_STAGE %s %s input_shape=%s", name,
                         type(module).__name__, tuple(x.shape) if hasattr(x, "shape") else None)
        return report
    # 取包装类中的核心 SwinTransformerSys。
    core = model.swin_unet
    # 遍历核心注册子模块，而不是只看 YAML 名称。
    for name, module in core.named_children():
        # encoder 和 decoder 容器分别展开到各 stage。
        if name in ("layers", "layers_up"):
            for index, stage in enumerate(module):
                # 注册 stage 前向钩子，保存 handle 用于随后移除。
                handles.append(stage.register_forward_pre_hook(hook(f"{name}.{index}")))
        else:
            # 其他直接子模块也注册对应钩子。
            handles.append(module.register_forward_pre_hook(hook(name)))
    # 第一次整网 forward 结束时清理钩子。
    def cleanup(module, inputs, output):
        for handle in handles:
            # 移除所有注册 handle，避免每个 batch 都打印相同形状。
            handle.remove()
    # 在整网结束后执行清理，因此诊断只作用于第一次真实前向。
    handles.append(model.register_forward_hook(cleanup))
