"""Read-only complexity and first-forward diagnostics; no extra model inference."""
import logging
from run_metadata import persist_json

def log_complexity(model, root):
    payload = {
        "parameters_total": sum(p.numel() for p in model.parameters()),
        "parameters_trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "method": "author SwinTransformerSys.flops()",
        "scope": "patch embedding, encoder and author tail terms; decoder not fully counted",
        "input_shape": [1, 1, 224, 224],
    }
    try:
        payload["author_flops_raw"] = float(model.swin_unet.flops())
        payload["author_flops_G"] = payload["author_flops_raw"] / 1e9
    except Exception as exc:
        payload["author_flops_error"] = str(exc)
        logging.warning("AUTHOR_FLOPS_FAILED %s", exc)
    persist_json(root / "model_complexity.json", payload)

def log_first_forward_stages(model):
    handles = []
    def hook(name):
        def report(module, inputs):
            x = inputs[0] if inputs else None
            logging.info("FIRST_FORWARD_STAGE %s %s input_shape=%s", name,
                         type(module).__name__, tuple(x.shape) if hasattr(x, "shape") else None)
        return report
    core = model.swin_unet
    for name, module in core.named_children():
        if name in ("layers", "layers_up"):
            for index, stage in enumerate(module):
                handles.append(stage.register_forward_pre_hook(hook(f"{name}.{index}")))
        else:
            handles.append(module.register_forward_pre_hook(hook(name)))
    def cleanup(module, inputs, output):
        for handle in handles:
            handle.remove()
    handles.append(model.register_forward_hook(cleanup))
