"""Read-only evaluation: no optimizer access, exact state verification, RNG restoration."""
from contextlib import contextmanager
import random
import numpy as np
import torch


@contextmanager
def read_only_evaluation(model):
    # Preserve every module's mode, not just the root mode. Copy state to CPU
    # so the check does not double model storage on the GPU.
    modes = [(module, module.training) for module in model.modules()]
    before = {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}
    # Includes buffers that are deliberately not persisted in state_dict.
    buffers = {name: tensor.detach().cpu().clone() for name, tensor in model.named_buffers()}
    cpu_rng = torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None
    python_rng = random.getstate()
    numpy_rng = np.random.get_state()
    try:
        model.eval()
        with torch.inference_mode():
            yield
    finally:
        try:
            after = model.state_dict()
            if set(before) != set(after):
                raise RuntimeError("Evaluation changed state_dict keys")
            for name, original in before.items():
                if not torch.equal(original, after[name].detach().cpu()):
                    raise RuntimeError("Test evaluation modified model state: " + name)
            after_buffers = dict(model.named_buffers())
            if set(buffers) != set(after_buffers):
                raise RuntimeError("Evaluation changed buffer keys")
            for name, original in buffers.items():
                if not torch.equal(original, after_buffers[name].detach().cpu()):
                    raise RuntimeError("Test evaluation modified buffer: " + name)
        finally:
            for module, mode in modes:
                module.training = mode
            torch.set_rng_state(cpu_rng)
            if cuda_rng is not None:
                torch.cuda.set_rng_state_all(cuda_rng)
            random.setstate(python_rng)
            np.random.set_state(numpy_rng)
