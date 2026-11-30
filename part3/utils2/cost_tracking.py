"""Measure what training and inference cost: time, GPU memory, GPU energy and FLOPs.

Time, memory and energy are measured on the real run. FLOPs are counted separately on a few batches
(counting slows a run down) and scaled by the number of padded tokens the run processed.
"""
import time
from contextlib import contextmanager
from itertools import islice

import torch
from torch.utils.flop_counter import FlopCounterMode


def _addmm_flops(acc_shape, a_shape, b_shape, *args, **kwargs):
    rows, inner = a_shape
    return 2 * rows * inner * b_shape[1]  # one multiplication and one addition per term, like PyTorch


# TRL's loss can add matrix products in place. PyTorch only counts the regular version of that operation.
EXTRA_FLOP_FORMULAS = {torch.ops.aten.addmm_: _addmm_flops}


def _energy_joules():
    """Total energy used by the current GPU so far, or None if NVML (nvidia-ml-py) is not available."""
    if not torch.cuda.is_available():
        return None
    try:
        import pynvml

        pynvml.nvmlInit()
        # Look the GPU up by UUID: NVML's numbering ignores CUDA_VISIBLE_DEVICES
        uuid = str(torch.cuda.get_device_properties(torch.cuda.current_device()).uuid)
        handle = pynvml.nvmlDeviceGetHandleByUUID(uuid if uuid.startswith("GPU-") else f"GPU-{uuid}")
        return pynvml.nvmlDeviceGetTotalEnergyConsumption(handle) / 1000  # millijoules -> joules
    except Exception:  # energy is optional: a missing package or an unsupported GPU must not stop a run
        return None


class CostMeter:
    """Stopwatch that also records peak GPU memory and energy. It can be paused and started again."""

    def __init__(self):
        self.seconds = 0.0
        self.energy_joules = 0.0
        self.peak_allocated = 0
        self.peak_reserved = 0
        self._started = None

    def start(self):
        if torch.cuda.is_available():
            torch.cuda.synchronize()  # wait for queued GPU work, which belongs to whatever ran before
            torch.cuda.reset_peak_memory_stats()
        self._started = (time.perf_counter(), _energy_joules())

    def stop(self):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            self.peak_allocated = max(self.peak_allocated, torch.cuda.max_memory_allocated())
            self.peak_reserved = max(self.peak_reserved, torch.cuda.max_memory_reserved())
        started, energy = self._started
        self._started = None
        self.seconds += time.perf_counter() - started
        now = _energy_joules()
        if energy is None or now is None:
            self.energy_joules = None
        elif self.energy_joules is not None:
            self.energy_joules += now - energy

    @contextmanager
    def paused(self):
        """Leave a block out of the measurements (does nothing if the meter is not running)."""
        running = self._started is not None
        if running:
            self.stop()
        try:
            yield
        finally:
            if running:
                self.start()

    def summary(self):
        on_gpu = torch.cuda.is_available()
        return {
            "device": torch.cuda.get_device_name() if on_gpu else "cpu",
            "seconds": self.seconds,
            "gpu_hours": self.seconds / 3600 if on_gpu else None,
            "peak_vram_allocated_gib": self.peak_allocated / 2**30 if on_gpu else None,
            "peak_vram_reserved_gib": self.peak_reserved / 2**30 if on_gpu else None,
            "energy_joules": self.energy_joules,
        }


def _count_flops(trainer, inputs, backward=True):
    """FLOPs of one training step on a batch, without the optimizer update."""
    model = trainer.model_wrapped
    model.train()
    model.zero_grad(set_to_none=True)
    try:
        # Use the trainer's own loss: TRL does not compute it the way a plain forward pass would
        with (FlopCounterMode(display=False, custom_mapping=EXTRA_FLOP_FORMULAS) as counter,
              trainer.compute_loss_context_manager()):
            loss = trainer.compute_loss(model, dict(inputs))
            if backward:
                loss.backward()
        return counter.get_total_flops()
    finally:
        model.zero_grad(set_to_none=True)


def profile_training_flops(trainer, num_batches=4):
    """Average training FLOPs per padded token, including any gradient-checkpointing recomputation."""
    flops = tokens = 0
    for batch in islice(trainer.get_train_dataloader(), num_batches):
        batch = trainer._prepare_inputs(batch)
        flops += _count_flops(trainer, batch)
        tokens += batch["input_ids"].numel()
    return flops / tokens


def compare_with_full_fine_tuning(trainer, num_examples=4):
    """Count FLOPs for LoRA and full fine-tuning on the same small batch.

    Full fine-tuning is only counted (forward + backward): no optimizer is created and no weight changes.
    """
    batch = trainer._prepare_inputs(next(iter(trainer.get_train_dataloader())))
    batch = {k: v[:num_examples] if isinstance(v, torch.Tensor) and v.ndim else v for k, v in batch.items()}
    model = trainer.model
    lora_forward = _count_flops(trainer, batch, backward=False)
    lora = _count_flops(trainer, batch)

    trainable = {name: p.requires_grad for name, p in model.named_parameters()}
    try:
        with model.disable_adapter():
            for name, p in model.named_parameters():
                p.requires_grad_("lora_" not in name)
            full_forward = _count_flops(trainer, batch, backward=False)
            full = _count_flops(trainer, batch)
    finally:
        for name, p in model.named_parameters():
            p.requires_grad_(trainable[name])
    return {
        "padded_tokens": batch["input_ids"].numel(),
        "lora_forward_flops": lora_forward,
        "lora_training_flops": lora,
        "full_forward_flops": full_forward,
        "full_training_flops": full,
        "lora_vs_forward": lora / lora_forward,
        "full_vs_forward": full / full_forward,
    }
