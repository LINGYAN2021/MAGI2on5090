# MAGI-2-preview 32 GB 本地流式推理技术路线

本文记录在单张 **RTX 5090 32 GB** 上运行 MAGI-2-preview NVFP4 的完整技术路径、关键取舍、验证结果和未采用方案。目标是公开可复现的工程记录，不代表 Sand AI 官方实现。

## 1. 目标与约束

- GPU：NVIDIA RTX 5090，32 GB 显存。
- CPU：AMD Ryzen 9 9950X。
- 内存：64 GB。
- 系统：Windows 10，WDDM。
- ComfyUI：0.46.4。
- PyTorch：2.13.0+cu130。
- 模型：`colinb83/MAGI-2-preview-NVFP4` 的 ComfyUI 单文件格式。
- 输出：固定 10 秒、带音频。
- 当前支持阶段：Preview 主模型，540p；1080p Refiner 未接入流式路径。

原始 ComfyUI 节点要求单张 96 GB 显卡，且主模型和 Refiner 必须完整驻留 GPU。32 GB 显存无法直接加载。

## 2. 模型结构与显存账本

主模型状态字典实际大小：

| 部分 | 大小 |
|---|---:|
| 完整主模型 | 66.896 GiB |
| 非专家权重 | 9.942 GiB |
| 36 层 NVFP4 专家编码与缩放 | 56.954 GiB |
| 单层专家编码与缩放 | 1.582 GiB |
| 单层专家反量化后的 BF16 工作区 | 5.625 GiB |

NVFP4 在这里是**存储格式**，不是全程原生 FP4 执行。原 MoE 内核会先把专家反量化为 BF16，再执行分组 GEMM。

因此完整加载的显存需求远大于 32 GB。32 GB 路径必须同时解决：

1. 不在 GPU 中保存全部 36 层专家；
2. 控制单层反量化工作区；
3. 避免 Windows WDDM 在显存贴顶后使用共享内存导致严重降速；
4. 文本编码器、视频 VAE、音频 VAE 不能与主模型同时争抢显存。

## 3. ComfyUI 集成

`magi2_comfy_model.py` 将 MAGI-2 注册为 ComfyUI 模型类型，并把原有 `ModelPatcher` 替换为 `MAGI2ModelPatcher`。

流式模式通过 `MAGI2_STREAM_EXPERTS=1` 启用。

关键处理：

- 模型仍在 `meta` 设备创建，权重从 safetensors 内存映射分配；
- 非专家权重移动到 GPU；
- 所有专家参数和缩放 buffer 替换为长度 0 的占位张量；
- `model_size()` 只报告实际常驻权重大小；
- 卸载时恢复原始 CPU 内存映射，不复制 67 GB 到系统内存。

`expert_stream.py` 管理 36 个 MoE 层：

- 进入 MoE 层前，从 safetensors 读取该层编码、block scale 和 per-expert scale；
- 将张量安装到模块参数和 buffer；
- MoE 计算结束后立即替换为空占位；
- 下一层重复加载。

文件读取优先使用 ComfyUI 的 `read_tensor_file_slice_into()`。Dynamic VRAM/Aimdo 可用时，它能把 safetensors 文件片段直接送入 GPU，避免先读入 67 GB 系统内存；不可用时回退为 CPU 内存映射拷贝。

## 4. 性能瓶颈与优化路径

### 4.1 初始同步流式版本

首次可工作的版本采用同步逐层读取：

- 540p 单次完整前向约 135 秒；
- 峰值 25.82 GiB allocated、30.70 GiB reserved；
- 每层磁盘读取约 0.51 秒，36 层合计约 18 秒；
- 真正瓶颈不是磁盘，而是显存压力下的计算。

在 WDDM 下，reserved 接近物理显存上限时，GPU 利用率可以显示 99%，但功耗只有约 120–140 W，实际处于高等待状态。

### 4.2 Windows 上禁用 `torch.compile`

上游模型含多个 `@torch.compile` 包装。在当前 Windows/PyTorch 2.13 环境中：

- 大 token 数下编译和缓存行为导致异常慢速与显存增长；
- 禁用后，相同小范围测试从数分钟降到十余秒。

实现通过 `MAGI2_NO_TORCH_COMPILE=1` 条件装饰：

- 裸装饰与带参数装饰均返回原函数；
- Linux 默认仍保留上游 `torch.compile` 行为；
- Windows 启动脚本默认禁用。

### 4.3 注意力后端

当前 Windows PyTorch 构建未启用私有 FlashAttention：

```text
RuntimeError: USE_FLASH_ATTENTION was not enabled for build.
```

cuDNN attention 可运行，但在 57.9k token 下需要巨大的临时工作区，540p 长时间无完成。

最终使用 PyTorch memory-efficient attention：

- 调用 `_scaled_dot_product_efficient_attention`；
- 必须请求 log-sum-exp，用于 MAGI-2 的 attention sink 修正；
- LSE 长度会被填充到 8 的倍数，必须切回真实 token 数；
- 支持按 query 分块，`MAGI2_SDPA_CHUNK=16384`；
- 分块与不分块的注意力输出逐位一致。

attention sink 的数学公式保持不变：

```text
out = attention(q, k, v) * sigmoid(lse - logsumexp(sink))
```

### 4.4 融合 SwiGLU7

原始 eager SwiGLU7 会创建多份大型 FP32 中间张量。

新增 Triton 单遍内核：

- 同时读取交错排列的 gate/linear 值；
- 执行原公式的 clamp、sigmoid、线性偏置；
- 直接写 BF16 输出；
- 不保存大型 FP32 中间数组。

数值检查：

- 与 eager 公式最大差异约 `6.1e-5`，属于 BF16 约一个量化间隔；
- 单次大矩阵峰值从约 7.07 GiB 降到 1.33 GiB；
- 热态执行速度快于 eager。

Windows 默认启用融合内核。

### 4.5 MoE 专家分块

这是本轮最大的实际提速来源。

最初每层一次性反量化全部 3,072 个全局专家，形成 5.625 GiB BF16 工作区。它与激活、注意力临时量叠加后再次触发 WDDM 显存压力。

优化后通过 `MAGI2_MOE_EXPERT_CHUNK=768` 按全局专家顺序分 4 块计算：

1. 先完成全局路由排序；
2. 对每块专家只反量化对应切片；
3. 对路由 token 切片执行原 MoE 内核；
4. 各块结果累加。

内核需要同时区分：

- **块内专家编号**：用于访问当前切片的权重和路由偏移；
- **全局专家编号**：用于计算注意力 head，避免把结果写到错误 head。

为此 `mh_moe_fwd` 新增 `experts_per_head` 与 `expert_id_offset` 参数；完整专家路径的默认参数保持原行为。

数值结果：

| 比较 | 相对 L2 误差 |
|---|---:|
| 完整模式自身重复运行 | `2.62e-5` |
| 两半分块 vs 完整模式 | `4.32e-5` |
| 768 专家分块 vs 完整模式 | `3.33e-4` |

原模型流水线自身的运行波动约为 `8e-3` 相对误差，因此分块误差显著低于模型原有噪声。

完整 540p 前向结果：

| 指标 | 优化前 | 优化后 |
|---|---:|---:|
| 单次完整前向 | 约 135 秒 | **43.62 秒** |
| 峰值 allocated | 25.82 GiB | **22.51 GiB** |
| 峰值 reserved | 30.70 GiB | **28.82 GiB** |
| 每层加载 | 约 0.51 秒 | 约 0.51 秒 |

连续两次完整 40 层前向为 41.35 秒和 45.25 秒（使用 1536 专家块），差异属于热缓存和系统波动。

### 4.6 文本编码器提前释放

MAGI-2 的 Qwen3.5 文本编码器约 52 GB。

新增 `release_after_encode`：

- 两个文本编码节点都启用，避免依赖 ComfyUI 不保证的节点执行顺序；
- 文本向量写回 CPU 后立即释放编码器；
- 去噪阶段不再同时保留 52 GB 权重；
- 代价仅是约 0.5 秒的本地 mmap 重载。

Windows 32 GB 显卡必须使用 `text_encoder_device=cpu`；约 52 GB 的编码器本身无法完整放进 32 GB 显存。

### 4.7 VAE 解码

32 GB 显卡不能使用完整时间并行 VAE 解码。ComfyUI 原生完整 `VAEDecode` 在测试中通过 WDDM 超分配合计达到约 61 GiB，随后音频 VAE 无法加载。

最终使用 `VAEDecodeTiled`：

- 空间 tile：256；
- 空间 overlap：32；
- 时间 tile：32；
- 时间 overlap：8。

视频解码后显式卸载 Wan VAE，再加载 Stable Audio Open VAE。256 帧输出的分块视频解码实测约 2.68 秒。

## 5. 未采用方案

公开记录这些失败路线，避免重复踩坑。

### 5.1 异步下一层预取

实现过：

- 单工作线程；
- 独立 CUDA stream；
- 当前层计算时预读下一层；
- 双缓冲约增加 1.58 GiB。

结果：

- 前 8 层同步版 8.57 秒；
- 异步版 31.28 秒；
- reserved 增至 30.87 GiB。

并发文件读取和计算相互干扰，收益远小于显存压力成本，最终移除。

### 5.2 cuDNN 大序列注意力

540p 下运行超过 10 分钟无完成，显存贴满，已放弃。

### 5.3 MoE Triton 块参数调整

真实 MoE 内核默认配置单层约 0.061 秒，不是主要瓶颈。增大 block 会触发 shared memory 超限。分块后默认配置足够，无需继续调参。

### 5.4 原地 eager SwiGLU

独立大矩阵测试很快，但完整模型的非连续视图下超过 5 分钟，已移除。

## 6. 实际端到端验证

### 6.1 2 步 256×256 冒烟

目的：验证文件链路，不作为质量基准。

- 自动文本编码、正负 CFG、2 步 UniPC；
- 输出 125 帧、10 秒；
- H.264 视频、AAC 双声道 44.1 kHz；
- 音视频时长一致。

### 6.2 540p、20 步、结构化提示词

参数：

- 896×512；
- 20 步；
- seed 42；
- 视频 CFG 5.0，音频 CFG 7.0；
- 结构化提示词覆盖机器人外观、镜头、光线、时间轴和声音设计；
- 输出 125 帧、10 秒；
- 实测总耗时 **31 分 32 秒**；
- 抽帧确认机器人、岩石山脊、云海、日出和横向运动已形成；
- 音频非静音，平均音量 -34.7 dB，峰值 -15.4 dB。

该测试证明早期 2 步结果差主要来自采样步数不足，而不是流式卸载破坏了模型。

## 7. 运行环境变量

Windows 默认值由 `fork_env.py` 设置：

| 环境变量 | 默认值 | 作用 |
|---|---|---|
| `MAGI2_STREAM_EXPERTS` | 由启动脚本设置 `1` | 启用专家流式 |
| `MAGI2_NO_TORCH_COMPILE` | Windows `1` | 避免当前环境的编译异常 |
| `MAGI2_SDPA_BACKEND` | Windows `efficient` | memory-efficient attention |
| `MAGI2_SDPA_CHUNK` | Windows `16384` | query 分块 |
| `MAGI2_MOE_EXPERT_CHUNK` | Windows `768` | 专家分块 |
| `MAGI2_MOE_QUANT` | `nvfp4` | NVFP4 专家格式 |
| `MAGI2_MOE_FP8` | `1` | 非 NVFP4 路径的 FP8 选项 |
| `MAGI2_CFG_SEQUENTIAL` | `1` | 正负 CFG 顺序执行 |

启动脚本同时把 `TEMP`、`TMP`、`HF_HOME`、`TORCH_HOME`、`TRITON_CACHE_DIR`、`CUDA_CACHE_PATH`、`PYTHONPYCACHEPREFIX` 等指向 `%MAGI_ROOT%\.cache`，防止测试数据写入其他磁盘。

## 8. 复现步骤

1. 按主 README 下载三个模型文件和文本/音频编码器。
2. 将仓库放入 ComfyUI 的 `custom_nodes/`。
3. 在独立目录安装 Transformers 5.x 和 Hugging Face Hub 1.x，避免升级原 ComfyUI 环境。
4. 根据实际路径修改 `start_magi2_stream.bat` 中的 `MAGI_ROOT`。
5. 启动服务后打开 `workflows/magi2_stream_smoke.json` 做链路测试。
6. 再做 `workflows/magi2_stream_540p20.json` 画质测试。
7. 使用 32 GB 显卡时保持 CPU 文本编码器和分块 VAE。

## 9. 当前限制与后续方向

未支持：

- 流式路径 LoRA；
- 1080p Refiner；
- 并发前向；
- 原生 FP4 GEMM；
- 正式画质基准和大规模提示词评测。

后续可能方向：

- 将 NVFP4 解码融合进 MoE GEMM，进一步去掉 BF16 专家工作区；
- 为 Refiner 增加独立分块/流式路径；
- 支持 LoRA 与流式专家共存；
- 使用更大系统内存缓存全部专家，减少重复磁盘读取；
- 在 Linux/Hopper 或 96 GB 显卡上与官方实现做逐项数值和性能对照。

## 10. 代码入口

| 文件 | 作用 |
|---|---|
| `expert_stream.py` | 逐层专家加载、安装、释放和显存统计 |
| `magi2_comfy_model.py` | ComfyUI 模型注册、流式 ModelPatcher、卸载恢复 |
| `nodes_model.py` | 文本编码、latent、Guider、采样、音频解码节点 |
| `fork_env.py` | Windows 默认环境与隔离导入 |
| `vendor/magi2/inference/model/magi2_preview.py` | 注意力、SwiGLU7、MoE 分块等核心修改 |
| `vendor/magi2/inference/flash_mh_moe/triton/mh_moe_fwd.py` | 全局专家 head 映射与 MoE Triton 内核 |
| `workflows/magi2_stream_540p20*.json` | 540p 结构化提示词工作流 |
| `workflows/magi2_stream_smoke*.json` | 低成本链路验证工作流 |
| `start_magi2_stream.bat` | 单机 Windows 启动、缓存隔离和流式开关 |
