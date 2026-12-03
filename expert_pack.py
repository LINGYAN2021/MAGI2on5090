import logging
import os
import threading
import time

import torch

from .expert_pack_format import open_header
from .expert_stream import EXPERT_NAMES, ExpertStream


class PackedExpertStream(ExpertStream):
    def __init__(self, model, device, path):
        super().__init__(model, device)
        self.header, self.file = open_header(path)
        self.pack_path = os.fspath(path)
        self.cache = []
        self.staging = None
        self.staging_view = None
        self.prefetch_staging = None
        self.prefetch_view = None
        self.prefetch_file = None
        self.prefetch_thread = None
        self.prefetch_layer = None
        self.prefetch_ids = None
        self.prefetch_error = None
        self.stats_lock = threading.Lock()
        self.packed = None
        self.weight_buffers = {}
        self.hot_per_head = int(os.environ.get("MAGI2_EXPERT_CACHE_PER_HEAD", "128"))
        if not self.hot_per_head:
            budget = float(os.environ.get("MAGI2_EXPERT_CACHE_GB", "12")) * 2**30
            self.hot_per_head = int(budget / (self.header["layers"] * self.header["num_heads"] * self.header["record_size"]))
        self.hot_per_head = min(self.hot_per_head, self.header["experts_per_head"])
        self.disk_bytes = 0
        self.memory_bytes = 0
        self.disk_reads = 0

    def prepare(self):
        if self.entries:
            return
        modules = [module for module in self.model.modules() if all(hasattr(module, name) for name in EXPERT_NAMES)]
        if len(modules) != self.header["layers"]:
            raise ValueError("Expert pack layer count does not match the model")
        for module in modules:
            if module.num_heads != self.header["num_heads"] or module.num_experts != self.header["experts_per_head"]:
                raise ValueError("Expert pack head configuration does not match the model")
            for tensor in self.header["tensors"]:
                source = getattr(module, tensor["name"])
                if tensor["shape"] != list(source.shape) or getattr(torch, tensor["dtype"]) != source.dtype:
                    raise ValueError(f"Expert pack layout does not match {tensor['name']}")
        shape = (self.header["experts_per_layer"], self.header["record_size"])
        self.staging = torch.empty(shape, dtype=torch.uint8, pin_memory=self.device.type == "cuda")
        self.staging_view = memoryview(self.staging.numpy()).cast("B")
        if os.environ.get("MAGI2_PREFETCH", "1") == "1":
            self.prefetch_staging = torch.empty(shape, dtype=torch.uint8, pin_memory=self.device.type == "cuda")
            self.prefetch_view = memoryview(self.prefetch_staging.numpy()).cast("B")
            self.prefetch_file = open(self.pack_path, "rb", buffering=0)
            logging.info("[MAGI-2] expert prefetch: cold records for the next layer are read during current-layer compute")
        super().prepare()
        self.cache = [None] * len(self.entries)
        if os.environ.get("MAGI2_REUSE_EXPERT_BUFFER") == "1":
            self.packed = torch.empty(shape, dtype=torch.uint8, device=self.device)
            for name, _, source_shape in self.entries[0][1]:
                if name in ("W_gate", "W_up", "W_down"):
                    self.weight_buffers[name] = torch.empty(
                        (source_shape[0], source_shape[1], source_shape[2] * 2),
                        dtype=torch.bfloat16,
                        device=self.device,
                    )
        logging.info(
            "[MAGI-2] expert pack: %d experts/layer, %.3f MiB/expert, hot %d/head, cache budget %.2f GiB",
            self.header["experts_per_layer"],
            self.header["record_size"] / 2**20,
            self.hot_per_head,
            self.hot_per_head * self.header["num_heads"] * len(self.entries) * self.header["record_size"] / 2**30,
        )

    def _read(self, offset, view, file=None):
        file = self.file if file is None else file
        file.seek(offset)
        size = len(view)
        while view:
            count = file.readinto(view)
            if not count:
                raise OSError("Unexpected end of MAGI-2 expert pack")
            view = view[count:]
        with self.stats_lock:
            self.disk_bytes += size
            self.disk_reads += 1

    def _start_prefetch(self, layer_index):
        if self.prefetch_staging is None or self.prefetch_thread is not None or layer_index >= len(self.cache):
            return
        entry = self.cache[layer_index]
        if entry is None:
            return
        cache_ids, _ = entry
        cold = torch.ones(self.header["experts_per_layer"], dtype=torch.bool)
        cold[cache_ids] = False
        self.prefetch_ids = cold.nonzero().flatten()
        self.prefetch_layer = layer_index
        self.prefetch_error = None
        self.prefetch_thread = threading.Thread(target=self._prefetch_worker, args=(layer_index,), daemon=True)
        self.prefetch_thread.start()

    def _prefetch_worker(self, layer_index):
        try:
            ids = self.prefetch_ids
            boundaries = [0]
            if ids.numel() > 1:
                split = ids[1:] != ids[:-1] + 1
                boundaries.extend((split.nonzero().flatten() + 1).tolist())
            boundaries.append(ids.numel())
            record_size = self.header["record_size"]
            layer_offset = self.header["data_offset"] + layer_index * self.header["experts_per_layer"] * record_size
            for start, end in zip(boundaries, boundaries[1:]):
                self._read(
                    layer_offset + int(ids[start]) * record_size,
                    self.prefetch_view[start * record_size:end * record_size],
                    file=self.prefetch_file,
                )
        except BaseException as error:
            self.prefetch_error = error

    def _wait_prefetch(self, layer_index):
        if self.prefetch_layer != layer_index:
            return False
        self.prefetch_thread.join()
        self.prefetch_thread = None
        self.prefetch_layer = None
        if self.prefetch_error is not None:
            raise self.prefetch_error
        return True

    def _warm_cache(self, layer_index, module, global_ids):
        layer_size = self.header["experts_per_layer"] * self.header["record_size"]
        self._read(self.header["data_offset"] + layer_index * layer_size, self.staging_view[:layer_size])
        if self.hot_per_head == 0:
            ids = torch.empty(0, dtype=torch.long)
            self.cache[layer_index] = (ids, torch.empty((0, self.header["record_size"]), dtype=torch.uint8))
            return
        counts = torch.bincount(global_ids, minlength=module.flatten_num_experts).view(module.num_heads, module.num_experts)
        head_offsets = torch.arange(module.num_heads, device=counts.device).view(-1, 1) * module.num_experts
        ids = (counts.topk(self.hot_per_head, dim=1).indices + head_offsets).flatten().sort().values.cpu()
        self.cache[layer_index] = (ids, self.staging[ids].clone())

    def _load_active(self, layer_index, module, entries, active_ids, global_ids):
        if self.loaded_module is not None:
            raise RuntimeError("MAGI-2 expert stream does not support concurrent forwards")
        warm = self.cache[layer_index] is None
        if warm:
            self._warm_cache(layer_index, module, global_ids)
            count = active_ids.numel()
            for destination, source in enumerate(active_ids.cpu().tolist()):
                if destination != source:
                    self.staging[destination].copy_(self.staging[source])
        else:
            prefetched = self._wait_prefetch(layer_index) if self.prefetch_staging is not None else False
            cpu_ids = active_ids.cpu()
            cache_ids, cache = self.cache[layer_index]
            cold_positions = torch.searchsorted(self.prefetch_ids, cpu_ids) if prefetched else None
            positions = torch.searchsorted(cache_ids, cpu_ids)
            valid = positions < cache_ids.numel()
            positions = positions.clamp_max(max(cache_ids.numel() - 1, 0))
            hits = valid & (cache_ids[positions] == cpu_ids) if cache_ids.numel() else torch.zeros_like(cpu_ids, dtype=torch.bool)
            count = cpu_ids.numel()
            boundaries = [0]
            if count > 1:
                split = (hits[1:] != hits[:-1]) | (cpu_ids[1:] != cpu_ids[:-1] + 1)
                boundaries.extend((split.nonzero().flatten() + 1).tolist())
            boundaries.append(count)
            record_size = self.header["record_size"]
            layer_offset = self.header["data_offset"] + layer_index * self.header["experts_per_layer"] * record_size
            for start, end in zip(boundaries, boundaries[1:]):
                size = (end - start) * record_size
                if hits[start]:
                    position = int(positions[start])
                    self.staging[start:end].copy_(cache[position:position + end - start])
                    self.memory_bytes += size
                else:
                    position = int(cold_positions[start]) if prefetched else -1
                    if prefetched and position < self.prefetch_ids.numel() and self.prefetch_ids[position] == cpu_ids[start]:
                        self.staging[start:end].copy_(self.prefetch_staging[position:position + end - start])
                        self.memory_bytes += size
                    else:
                        self._read(layer_offset + int(cpu_ids[start]) * record_size, self.staging_view[start * record_size:start * record_size + size])
        packed = self.packed[:count] if self.packed is not None else torch.empty(
            (self.header["experts_per_layer"], self.header["record_size"]), dtype=torch.uint8, device=self.device
        )[:count]
        packed.copy_(self.staging[:count])
        for tensor, (name, _, shape) in zip(self.header["tensors"], entries):
            value = packed[:, tensor["offset"]:tensor["offset"] + tensor["size"]]
            value = value.view(getattr(torch, tensor["dtype"])).reshape(count, *shape[1:])
            self._set_tensor(module, name, value)
        module._expert_active_ids = active_ids
        self.loaded_module = module
        self.load_count += 1
        self.loaded_bytes += count * self.header["record_size"]

    def _unload(self, module, entries):
        super()._unload(module, entries)
        module._expert_active_ids = None

    def _reference_forward(self, module, entries, x_heads, topk_probs, topk_indices):
        from inference.flash_mh_moe import flash_mh_moe_fwd, flash_mh_moe_global_sort
        from inference.flash_mh_moe.nvfp4 import nvfp4_dequant_experts

        sources = {name: source for name, source, _ in entries}
        gather_ids, probs, offsets = flash_mh_moe_global_sort(topk_probs, topk_indices, module.num_experts)
        weights = []
        for name in ("W_gate", "W_up", "W_down"):
            weights.append(nvfp4_dequant_experts(
                sources[name].to(self.device),
                sources[name + "_bscale"].to(self.device),
                sources[name + "_scale"].to(self.device),
            ))
        output = flash_mh_moe_fwd(
            x_heads, gather_ids, probs, offsets, *weights,
            experts_per_head=module.num_experts,
        )
        del weights
        return output

    def attach(self):
        self.breakdown_enabled = os.environ.get("MAGI2_PROFILE_MOE_BREAKDOWN") == "1"
        breakdown = {"route": 0.0, "active": 0.0, "weights": 0.0}
        for layer_index, (module, entries) in enumerate(self.entries):
            module._expert_output = self.weight_buffers
            module._expert_output_capacity = self.header["experts_per_layer"]
            def flash_forward(x_heads, topk_probs, topk_indices, module=module, entries=entries, layer_index=layer_index):
                original = module.__class__._flash_forward
                global_ids = (topk_indices + torch.arange(module.num_heads, device=x_heads.device).view(-1, 1, 1) * module.num_experts).flatten()
                active_ids = torch.unique(global_ids, sorted=True)
                if layer_index == 0 and os.environ.get("MAGI2_EMPTY_CACHE_EXPERTS", "1") == "1":
                    torch.cuda.empty_cache()
                    if self.profile_enabled:
                        logging.info("[MAGI-2] expert cache clear: reserved %.2f GiB", torch.cuda.memory_reserved(self.device) / 2**30)
                if self.profile_enabled and layer_index == 0:
                    torch.cuda.reset_peak_memory_stats(self.device)
                disk_before = self.disk_bytes
                memory_before = self.memory_bytes
                started = time.perf_counter()
                self._load_active(layer_index, module, entries, active_ids, global_ids)
                if self.profile_enabled:
                    torch.cuda.synchronize(self.device)
                loaded = time.perf_counter()
                self._start_prefetch(layer_index + 1)
                try:
                    reference = None
                    if os.environ.get("MAGI2_DEBUG_EXPERT_REFERENCE") == "1":
                        reference = self._reference_forward(module, entries, x_heads, topk_probs, topk_indices)
                    output = original(module, x_heads, topk_probs, topk_indices)
                    if reference is not None:
                        difference = (output.float() - reference.float()).norm()
                        relative = (difference / reference.float().norm().clamp_min(1e-12)).item()
                        logging.info("[MAGI-2] layer %d sparse vs full: relative %.6g", layer_index, relative)
                        if relative > 0.02 or not torch.isfinite(output).all() or not torch.isfinite(reference).all():
                            dump_dir = os.path.join(os.environ.get("MAGI_ROOT", os.getcwd()), ".cache", "expert_debug")
                            os.makedirs(dump_dir, exist_ok=True)
                            torch.save({
                                "layer": layer_index,
                                "relative": relative,
                                "x_heads": x_heads.cpu(),
                                "topk_probs": topk_probs.cpu(),
                                "topk_indices": topk_indices.cpu(),
                                "actual": output.cpu(),
                                "reference": reference.cpu(),
                            }, os.path.join(dump_dir, f"layer{layer_index:02d}.pt"))
                            raise RuntimeError(f"Sparse expert mismatch at layer {layer_index}: {relative:.6g}")
                    if self.profile_enabled:
                        torch.cuda.synchronize(self.device)
                        finished = time.perf_counter()
                        self.profile.append((layer_index, loaded - started, finished - loaded, self.disk_bytes - disk_before, self.memory_bytes - memory_before))
                        if layer_index == len(self.entries) - 1:
                            rows = self.profile[-len(self.entries):]
                            logging.info(
                                "[MAGI-2] packed timing: load %.2fs (disk %.2f GiB, RAM %.2f GiB), MoE %.2fs, peak %.2f/%.2f GiB",
                                sum(row[1] for row in rows),
                                sum(row[3] for row in rows) / 2**30,
                                sum(row[4] for row in rows) / 2**30,
                                sum(row[2] for row in rows),
                                torch.cuda.max_memory_allocated(self.device) / 2**30,
                                torch.cuda.max_memory_reserved(self.device) / 2**30,
                            )
                            if self.breakdown_enabled:
                                logging.info(
                                    "[MAGI-2] MoE breakdown: route %.2fs, active %.2fs (dequant %.2fs), other %.2fs",
                                    breakdown["route"],
                                    breakdown["active"],
                                    breakdown["weights"],
                                    sum(row[2] for row in rows) - breakdown["route"] - breakdown["active"],
                                )
                                for key in breakdown:
                                    breakdown[key] = 0.0
                    return output
                finally:
                    self._unload(module, entries)

            if self.breakdown_enabled:
                original_route = module._route
                def route(x, original_route=original_route):
                    torch.cuda.synchronize(self.device)
                    started = time.perf_counter()
                    result = original_route(x)
                    torch.cuda.synchronize(self.device)
                    breakdown["route"] += time.perf_counter() - started
                    return result

                original_active = module.__class__._flash_forward_active
                def active(x_heads, topk_probs, topk_indices, active_ids, original_active=original_active, module=module):
                    torch.cuda.synchronize(self.device)
                    started = time.perf_counter()
                    result = original_active(module, x_heads, topk_probs, topk_indices, active_ids)
                    torch.cuda.synchronize(self.device)
                    breakdown["active"] += time.perf_counter() - started
                    return result

                original_weight = module._expert_weight
                def weight(name, original_weight=original_weight):
                    torch.cuda.synchronize(self.device)
                    started = time.perf_counter()
                    result = original_weight(name)
                    torch.cuda.synchronize(self.device)
                    breakdown["weights"] += time.perf_counter() - started
                    return result

                module._route = route
                module._flash_forward_active = active
                module._expert_weight = weight
            module._flash_forward = flash_forward

    def close(self):
        if self.prefetch_thread is not None:
            self.prefetch_thread.join()
            self.prefetch_thread = None
        if self.prefetch_file is not None:
            self.prefetch_file.close()
            self.prefetch_file = None
        if self.prefetch_view is not None:
            self.prefetch_view.release()
            self.prefetch_view = None
        self.prefetch_staging = None
        self.prefetch_ids = None
        self.prefetch_layer = None
        for module, _ in self.entries:
            if module.__dict__.get("_flash_forward") is not None:
                del module.__dict__["_flash_forward"]
            if getattr(self, "breakdown_enabled", False):
                for name in ("_route", "_expert_weight", "_flash_forward_active"):
                    if module.__dict__.get(name) is not None:
                        del module.__dict__[name]
            module._expert_active_ids = None
            module._expert_output = None
            module._expert_output_capacity = None
        super().close()
        self.cache.clear()
        self.weight_buffers.clear()
        self.packed = None
        if self.staging_view is not None:
            self.staging_view.release()
            self.staging_view = None
        self.staging = None
        self.file.close()

    def report(self):
        logging.info(
            "[MAGI-2] expert pack: %d layers, disk %.2f GiB in %d reads, RAM %.2f GiB",
            self.load_count,
            self.disk_bytes / 2**30,
            self.disk_reads,
            self.memory_bytes / 2**30,
        )
        self.load_count = 0
        self.loaded_bytes = 0
        self.disk_bytes = 0
        self.memory_bytes = 0
        self.disk_reads = 0
