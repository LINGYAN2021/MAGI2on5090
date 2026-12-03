import logging
import os
import time

import torch

import comfy.memory_management

from .expert_pack_format import EXPERT_NAMES


def is_expert_key(key):
    return key.rsplit(".", 1)[-1] in EXPERT_NAMES


def resident_weight_bytes(model):
    tensors = dict(model.named_parameters())
    tensors.update(dict(model.named_buffers()))
    non_experts = sum(
        tensor.numel() * tensor.element_size()
        for name, tensor in tensors.items()
        if not is_expert_key(name)
    )
    largest_layer = 0
    for module in model.modules():
        if all(hasattr(module, name) for name in EXPERT_NAMES):
            largest_layer = max(
                largest_layer,
                sum(
                    getattr(module, name).numel() * getattr(module, name).element_size()
                    for name in EXPERT_NAMES
                ),
            )
    return non_experts + largest_layer


class ExpertStream:
    def __init__(self, model, device):
        self.model = model
        self.device = device
        self.entries = []
        self.modules = []
        self.loaded_module = None
        self.loaded_bytes = 0
        self.load_count = 0
        self.profile = []
        self.profile_enabled = os.environ.get("MAGI2_PROFILE_EXPERTS") == "1"

    def _set_tensor(self, module, name, value):
        if name in module._parameters:
            module._parameters[name].data = value
        else:
            module._buffers[name] = value

    def prepare(self):
        if self.entries:
            return
        resident_bytes = resident_weight_bytes(self.model)
        for _, module in self.model.named_modules():
            if not all(hasattr(module, name) for name in EXPERT_NAMES):
                continue
            entries = []
            for name in EXPERT_NAMES:
                source = getattr(module, name).detach()
                entries.append((name, source, tuple(source.shape)))
                self._set_tensor(module, name, torch.empty(0, dtype=source.dtype))
            self.entries.append((module, entries))
            self.modules.append(module)
        logging.info(
            "[MAGI-2] expert streaming prepared: %d MoE layers, %.2f GiB resident weights",
            len(self.modules), resident_bytes / 2**30,
        )

    def _load(self, module, entries):
        if self.loaded_module is not None:
            raise RuntimeError("MAGI-2 expert stream does not support concurrent forwards")
        stream = torch.cuda.current_stream(self.device) if self.device.type == "cuda" else None
        for name, source, shape in entries:
            value = torch.empty(shape, dtype=source.dtype, device=self.device)
            if not comfy.memory_management.read_tensor_file_slice_into(source, value, stream=stream):
                value.copy_(source)
            self._set_tensor(module, name, value)
        self.loaded_module = module
        self.load_count += 1
        self.loaded_bytes += sum(
            source.numel() * source.element_size() for _, source, _ in entries
        )

    def _unload(self, module, entries):
        for name, _, _ in entries:
            value = getattr(module, name)
            self._set_tensor(module, name, torch.empty(0, dtype=value.dtype, device=self.device))
        self.loaded_module = None

    def attach(self):
        for layer_index, (module, entries) in enumerate(self.entries):
            def forward(x, module=module, entries=entries, layer_index=layer_index):
                original = module.__class__.forward
                if self.profile_enabled and layer_index == 0:
                    torch.cuda.reset_peak_memory_stats(self.device)
                started = time.perf_counter()
                self._load(module, entries)
                if self.profile_enabled:
                    torch.cuda.synchronize(self.device)
                loaded = time.perf_counter()
                try:
                    output = original(module, x)
                    if self.profile_enabled:
                        torch.cuda.synchronize(self.device)
                        finished = time.perf_counter()
                        self.profile.append((layer_index, loaded - started, finished - loaded))
                        if layer_index == len(self.entries) - 1:
                            rows = self.profile[-len(self.entries):]
                            logging.info(
                                "[MAGI-2] expert timing: disk %.2fs, MoE forward %.2fs, peak %.2f/%.2f GiB",
                                sum(row[1] for row in rows),
                                sum(row[2] for row in rows),
                                torch.cuda.max_memory_allocated(self.device) / 2**30,
                                torch.cuda.max_memory_reserved(self.device) / 2**30,
                            )
                    return output
                finally:
                    self._unload(module, entries)

            module.forward = forward

    def close(self):
        for module, entries in self.entries:
            if module.__dict__.get("forward") is not None:
                del module.__dict__["forward"]
            for name, source, _ in entries:
                self._set_tensor(module, name, source)
        self.loaded_module = None
        self.entries = []
        self.modules = []

    def report(self):
        logging.info(
            "[MAGI-2] expert stream: %d layers loaded, %.2f GiB read",
            self.load_count, self.loaded_bytes / 2**30,
        )
        self.load_count = 0
        self.loaded_bytes = 0
