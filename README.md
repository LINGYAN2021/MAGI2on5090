# comfyui-magi2-native（中文技术文档）

> **声明：此项目由KIMI K3.1PRO 完成。仅作参考。**

- **当前代码贡献者与维护者：LINGYAN2021**
- [原作者与相关 AI](CREDITS.md)
- [完整中文技术路线](docs/technical-route-zh.md)
- [来源、许可与免责声明](NOTICE.md)

本节点包可在 ComfyUI 进程内运行 **MAGI-2-preview**，不需要 Docker，也不需要独立 HTTP 推理服务。本项目重点验证 RTX 5090 32 GB 上的专家流式路径；完整显存路径只保留接口说明，不引用上游测试数据。

同一节点包提供两种使用方式：

1. **作为 ComfyUI 模型（推荐）**：注册 MAGI-2 模型类型，使原生 **Load Diffusion Model** 节点返回普通 `MODEL`。ComfyUI 负责模型管理，原生 Guider、采样器和 Wan2.2 VAE 均可使用。
2. **作为单节点流水线**：通过 **MAGI-2 Generate (native)** 调用完整推理流程，工作流更简洁。

双卡场景可使用服务版 `comfyui-magi2-api`，速度约为单卡的两倍。

## 1. 下载模型

预转换的 NVFP4 文件位于：

<https://huggingface.co/colinb83/MAGI-2-preview-NVFP4>

其中 `comfyui/` 已按 ComfyUI 的 `models/` 目录组织：

```bash
hf download colinb83/MAGI-2-preview-NVFP4 --include "comfyui/*" --local-dir magi2-dl
# 将 magi2-dl/comfyui/diffusion_models/* 和 magi2-dl/comfyui/vae/* 移入 ComfyUI 的 models/
hf download sand-ai/MAGI-2-preview --include "text_encoder/*" "stable-audio-open-1.0/*" "turbo_vae/*" --local-dir <ComfyUI>/models/magi2
```

将本仓库放入 ComfyUI 的 `custom_nodes/`，然后打开 `workflows/` 中的工作流。

## 2. 32 GB 显卡：专家流式卸载

设置 `MAGI2_STREAM_EXPERTS=1` 可启用 Preview 主模型的同步逐层流式路径；未设置时仍使用原来的完整显存常驻路径。

### 2.1 Windows 启动与磁盘位置

本仓库的 `start_magi2_stream.bat` 会自动完成以下设置：

- 启用专家流式卸载和 Dynamic VRAM；
- 使用隔离的 Transformers 5.5.4 与 Hugging Face Hub 1.5.0，不升级原 ComfyUI 的 Python 环境；
- 将模型、文本编码器、VAE、临时文件和缓存限制在测试盘内；
- 默认根目录为 `G:\MAGI`，可通过 `MAGI_ROOT` 修改；
- 临时目录、Triton/CUDA/Hugging Face/Python 缓存均位于 `%MAGI_ROOT%\.cache`。

隔离依赖位于 `magi2-streaming/python-packages`。

### 2.2 类 XTIER 三层缓存框架

**核心结果：采用类 XTIER 的三层缓存框架提高 GPU 利用率，20 步 540p 单次运行从约 32 分钟降至 23 分 25.829 秒（约 24 分钟），缩短约 27%。**

本项目借鉴 XTIER 的分层缓存思路，实现面向单张 RTX 5090 32 GB 的专家流式三级缓存，并非 XTIER 官方实现：

| 层级 | 位置 | 内容与作用 |
|---|---|---|
| L1 活跃工作区 | GPU | 当前层活跃专家的 NVFP4 权重；每块 768 个专家反量化为约 **1.41 GiB** BF16 工作区，避免整层 5.625 GiB 常驻 |
| L2 热专家与预取 | 系统内存 | 每头前 **128** 个热专家约 **28.48 GiB**；两个 pinned 缓冲区共约 **3.16 GiB**，后台预读下一层冷专家 |
| L3 冷专家 | G 盘 NVMe | 约 **56.95 GiB** 专家连续记录包；只读取当前路由未命中的冷专家，按连续区间访问 |

- 实际模型为 **12 头 × 256 专家、top-k=6**；每层共 3,072 个全局专家。
- 热专家从内存命中，冷专家由后台线程在当前层计算时预取；所有实际选中的专家仍参与计算，不通过丢弃专家提速。
- 活跃专家数作为 Triton 运行时参数，不再触发逐层重复编译；稀疏全局 ID 保持原有 head 映射。
- 每次完整前向边界默认清理未使用的 CUDA 缓存块（`MAGI2_EMPTY_CACHE_EXPERTS=1`），防止 reserved 持续累积。
- 每头 128 热专家、768 分块时 reserved 约 **22.5 GiB**，后半程约 **59–63 秒/步**。
- 首轮及缓存轮共 **72 次逐层全量对照通过**，相对误差平均 `8.47e-05`、最大 `1.62e-04`。
- 打包工具为 `tools/pack_experts.py`，额外占用约 **56.95 GiB** 磁盘，不包含模型权重于仓库中。启用方法见[中文技术路线](docs/technical-route-zh.md)。

### 2.3 最终 20 步验证结果

**RTX 5090 32 GB、540p（896×512）、20 步、Wan VAE：完整请求实测 23 分 25.829 秒。**

- 输出：`ComfyUI/output/MAGI-2/verified20_prefetch_00001_.mp4`，125 帧、12.5 fps、10 秒，H.264 + AAC 双声道 44.1 kHz。
- Prompt ID：`fc8b6fce-344d-48cd-8852-69995fd40637`。
- 使用正确路由、128 热专家、冷区预取、768 专家分块和前向边界缓存清理；后半程约 **59–63 秒/步**，reserved 稳定在约 **22.5 GiB**。
- 与未治理显存碎片时约 **70 分钟**相比缩短约 **67%**；与未启用预取时约 **32 分钟**相比缩短约 **27%**。
- 抽帧确认机器人结构、腿部运动、山脊、云海和日出正常，画质较错误路由版本明显恢复。

此前画质回退的确定原因是路由计算被改变：expert bias 应只作用于 sigmoid 后的选择分数，最终加权仍使用未加 bias 的概率。旧 16 步及错误路由的 20 步结果不再作为有效结论。当前结果仅为**单提示词实片验证**，不宣称通用生产级画质，也不再把 20 分钟作为硬性目标。

- 540p、20 步、Wan VAE 工作流为 `workflows/magi2_stream_540p20*.json`。
- 热缓存需要显式设置 `MAGI2_EXPERT_PACK`，未设置时保留原始流式路径。
- 2 步冒烟测试只用于链路验证，不作为画质依据。

对应文件：

| 用途 | UI 工作流 | API 工作流 |
|---|---|---|
| **20 步、540p、Wan VAE** | `workflows/magi2_stream_540p20.json` | `workflows/magi2_stream_540p20_api.json` |
| 2 步、256×256 冒烟测试 | `workflows/magi2_stream_smoke.json` | `workflows/magi2_stream_smoke_api.json` |

### 2.4 文本编码器与 VAE 内存管理

- 两个文本编码节点都应启用 `release_after_encode`，因为它们的执行顺序不固定。这样可确保在去噪前释放约 52 GB 文本编码器。
- 默认 20 步工作流使用 **Wan 全量分块 VAE**：空间 tile 256、overlap 32，时间 tile 32、overlap 8；加载音频 VAE 前应卸载 Wan VAE。
- 可选 **MAGI-2 Turbo VAE Decode** 需要 `models/magi2/turbo_vae/` 中的 `TurboV3-Wan22-TinyShallow_7_7.json` 和 `checkpoint.ckpt`；`ckpt_root` 留空时读取 `MAGI2_CKPT_ROOT`。`output_offload=true` 将解码后的数据分块收集到 CPU，限制显存占用，但不作为当前画质基准。
- 32 GB 显卡应使用 CPU 文本编码器；约 52 GB 的编码器本身无法完整放进 32 GB 显存。

### 2.5 当前限制

- 不支持流式路径 LoRA。
- 不支持 1080p Refiner 的流式卸载。
- 不支持并发前向。
- 未完成多提示词、正式画质基准或通用生产级验证。
- MoE 仍会将专家反量化为 BF16 后计算，并非全程原生 FP4 推理。

## 3. 系统内存与文本编码器选项

| **MAGI-2 Text Encode** 的 `text_encoder_device` | 内存占用 | 行为 |
|---|---|---|
| `cpu`（本项目默认） | 约 52 GB 文本编码器常驻系统内存 | 更换提示词时无需重新加载 |
| `gpu (low RAM)` | 编码器放在 GPU，主模型加载前释放 | 需要更多显存，主要面向大显存环境 |

- 本项目 64 GB 内存测试使用 `cpu`，并在编码后通过 `release_after_encode=true` 释放编码器。
- **MAGI-2 Unload Text Encoder** 可手动释放两种模式下的编码器。
- 本仓库不引用大显存环境下的文本编码器测试数据。

## 4. 模型工作流

需要放入 `models/` 的文件：

| 文件 | 目录 | 大小 | 来源 |
|---|---|---:|---|
| `magi2_preview_nvfp4_comfy.safetensors` | `diffusion_models` | 66.9 GiB | 由 NVFP4 checkpoint 经 `scripts/convert_comfy_checkpoint.py` 转换 |
| `magi2_refiner.safetensors`（仅 1080p） | `diffusion_models` | 12.6 GiB | 由原始 `refiner/` 分片经 `scripts/merge_safetensors.py` 合并 |
| `Wan2.2_VAE.pth` | `vae` | 2.8 GB | 原始发布文件，未修改 |

文本编码器 `text_encoder/`（52 GB）和音频 VAE `stable-audio-open-1.0/` 由 MAGI-2 节点读取。将它们放在 `models/magi2/` 即可；也可设置 `MAGI2_CKPT_ROOT`，或在节点中填写 `ckpt_root`。

每种工作流提供两种形式：

- `<name>.json`：可直接拖入 ComfyUI 编辑器，由 `tools/make_ui_workflow.py` 生成。
- `<name>_api.json`：用于通过 `/prompt` API 提交。

### 4.1 540p 主流程

对应 `workflows/magi2_model.json` 和 `magi2_model_api.json`：

```text
Load Diffusion Model（主模型）
MAGI-2 Text Encode（正向提示）
MAGI-2 Text Encode（官方负向提示）
        └─> MAGI-2 Guider（视频 CFG 5，音频 CFG 7）
Empty MAGI-2 Latent（896×512）
MAGI-2 Sigmas（100 步，shift 7）
MAGI-2 Sampler（UniPC）
RandomNoise
        └─> SamplerCustomAdvanced
latent ─> VAE Decode ─> Create Video ─> Save Video
latent ─> MAGI-2 Audio Decode
```

### 4.2 1080p 主流程

`workflows/magi2_model_1080p_api.json` 在上述流程基础上增加：

- 第二个 Load Diffusion Model：`magi2_refiner`；
- **MAGI-2 Refiner Latent**（1920×1088）；
- 原生 **CFGGuider**（CFG 2.0）；
- **MAGI-2 Sigmas**（5 步）与 **DisableNoise**；
- 第二个 SamplerCustomAdvanced。

视频使用细化后的 latent 解码，音频仍来自第一阶段。

### 4.3 说明

- 已验证原生 `euler` 采样器；MAGI-2 的采样与 sigma 节点可复现官方 UniPC 求解器和调度。
- **LTXVDualCFGGuider** 可替代 MAGI-2 Guider；后者额外支持 `cfg_rescale`。
- latent 是原生 VAE 空间中的音视频联合 latent。
- 默认情况下，两个 MAGI-2 模型都必须完整驻留 GPU；卸载时直接从文件恢复，不复制到系统内存。32 GB 流式路径仅对 Preview 的 NVFP4 专家张量放宽此限制。
- 图生视频使用 `workflows/magi2_model_i2v_api.json`：将首帧图像和 Wan2.2 VAE 接入文本编码节点。图像按引用条件参与生成，采用 letterbox 而不是裁剪。
- 模型工作流不使用 ComfyUI 原生文本编码器加载器，而是使用 MAGI-2 节点自己的编码器。

## 5. LoRA（完整显存路径）

工作流为 `workflows/magi2_model_lora.json`，使用原生 **LoraLoaderModelOnly**。

LoRA 键名遵循 ComfyUI 通用格式，即去掉权重名称中的 `.weight`：

```text
diffusion_model.block.layers.5.attention.linear_qkv.lora_A.weight   [rank, in]
diffusion_model.block.layers.5.attention.linear_qkv.lora_B.weight   [out, rank]
diffusion_model.block.layers.5.attention.linear_qkv.alpha
```

也支持 `lora_unet_block_layers_5_attention_linear_qkv.lora_down/up.weight`；`<parameter name>.diff` 可为任意浮点参数添加完整差值。

- **可修改部分**：注意力、MLP 线性层、路由、归一化和适配器，约 10 GiB BF16/FP32 权重。打包的 4-bit 专家张量不能应用差值，相关补丁会被跳过并记录警告。
- **精度**：LoRA 合并到 BF16 权重；本项目未在 32 GB 流式路径验证 LoRA 精度。
- **切换**：切换 LoRA 或调整强度会从磁盘重新加载模型权重。
- **实验训练器**：位于 `training/`，继承原始发布的训练适配器接口；本项目没有在 RTX 5090 32 GB 上验证训练器，也不引用上游训练性能数据。
- `tools/adapter_to_comfy_lora.py` 用于转换适配器格式。

### 完整显存路径测试范围

本仓库只记录 RTX 5090 32 GB 流式路径的本地测试数据。完整显存 LoRA、1080p Refiner 和更大显存环境的性能数据不在本项目测试范围内，因此本文不列相关数值。

## 6. 单节点流水线

### 6.1 环境要求

- 单节点流水线要求模型完整驻留 GPU，适用于远大于本项目 32 GB 的环境；本仓库没有在 RTX 5090 上验证该路径，也不引用大显存环境的测试数据。
- 权重：67 GiB NVFP4 checkpoint，以及原始发布中的 `text_encoder/`（52 GB）、`vae/`、`turbo_vae/`、`stable-audio-open-1.0/`（合计约 9 GB）；1080p 另需 `refiner/`（13 GB）。不需要原始的 213 GB `preview/`。
- `integration` 分支的 MAGI-2 fork 放在节点包的 `magi2_fork/` 中，或通过 `MAGI2_FORK_DIR` 指定。
- Python 依赖：ComfyUI 现有依赖，以及 `triton` 和 `transformers` 5.x。
- 不需要 `unfoldNd`、`diffusers`、`flash_attn` 或 MagiCompiler，fork 已包含回退实现。

### 6.2 节点

- **MAGI-2 Load (native, 1 GPU)**：参数包括 `ckpt_root`、`nvfp4_ckpt` 和 `mode`。空路径使用 `MAGI2_CKPT_ROOT` / `MAGI2_NVFP4_CKPT`；`mode` 可选 `540p` 或 `1080p`。
- **MAGI-2 Generate (native)**：输入提示词（纯文本或结构化 JSON）、seed、步数、分辨率、可选首帧、guidance 和 `keep_loaded`。`guidance=-1` 表示视频 5.0、音频 7.0。输出 `frames`、`audio`、`fps`，接入 **Create Video** 与 **Save Video**。
- **MAGI-2 Unload (native)**：释放显卡。

API 示例为 `workflows/magi2_native_api.json`。本仓库不提供该完整显存路径的上游测试数据；本项目实测均来自 RTX 5090 32 GB 流式工作流，见第 2.3 节和中文技术路线。

## 7. 其他限制

- 单节点流水线中的 MAGI-2 模型不是 ComfyUI model patcher。ComfyUI 无法感知其内存、驱逐模型，或对其应用原生采样器、调度器和 LoRA。运行其他大模型前请使用 **Unload**，或关闭 `keep_loaded`。
- fork 以顶层包名 `inference` 导入；同名自定义节点包会发生冲突。
- 节点会设置 `MAGI2_*` 环境变量，已有值优先；FP32 矩阵乘法只在 MAGI-2 执行期间切换为 TF32。
- 本项目使用前向边界 CUDA 缓存清理控制显存碎片；原始路径的显存行为不属于本项目测试数据。
- 当前模型只支持 **10 秒**视频。
