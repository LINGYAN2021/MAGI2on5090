# MAGI-2-preview 32 GB 本地流式推理技术路线

本文记录在单张 **RTX 5090 32 GB** 上运行 MAGI-2-preview NVFP4 的完整技术路径、关键取舍、验证结果和未采用方案。目标是公开可复现的工程记录，不代表 Sand AI 官方实现。

> **结果复核：** 此前路由优化曾错误改变 expert bias 的作用位置，因此 16 步 18 分 50 秒及受其影响的对比结果不再作为有效画质或提速结论。正确逻辑是 `sigmoid(router_logits) + expert_bias` 只用于 top-k 选择，最终加权仍使用未加 bias 的概率。当前重新以 20 步和 Wan 全量 VAE 验证，质量优先，不强制 20 分钟时限。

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

实际 MoE 配置以 `vendor/magi2/configs/magi2_preview.json` 为准：每层 **12 个头，每头 256 个专家，共 3,072 个全局专家，top-k=6**。此前将 24×128 当作配置的分析不作为依据；权重打包器和运行时均按实际模型配置校验。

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

最终 Windows 默认路径为 `vendor/magi2/inference/model/triton_attention.py` 中的 Triton 融合 sink 内核：

- 每个 query block 在线扫描全部 key，FP32 保存 softmax 最大值和分母；
- 分母按 `sum(exp(qk - max)) + exp(sink - max)` 计算，sink 与 key 共用最终 max；
- query 与 key 长度独立处理，避免两者不等长时误扫；
- `BLOCK_M=128`、`BLOCK_N=64`、8 warps、2 stages；
- BF16 概率与 V 做点积，不生成完整注意力矩阵或完整 LSE 张量；
- 不依赖 PyTorch 私有 FlashAttention。

真实 q/k/v 与 FP32 全量 softmax 参考的相对 L2 误差约 `0.0018`。整模型输出对原后端存在约 2.6% 的相对差异，因此不能只凭单点误差判断画质，仍需实片验证。

此前 768 专家分块路径中，原 memory-efficient attention 单层约 0.488 秒，Triton 单层约 0.209 秒；完整 540p 前向由约 43.62 秒降至 36.5–37.6 秒。该数据用于说明注意力优化，不是最终全专家配置的独立性能承诺。

上游 sink 处理可表示为：

```text
out = attention(q, k, v) * sigmoid(lse - logsumexp(sink))
```

融合内核将 sink 视为零值 V 的虚拟 key，直接计入 softmax 分母，避免另建完整 LSE 路径。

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

### 4.5 从专家分块回到全专家计算

最终配置为 `MAGI2_MOE_EXPERT_CHUNK=0`，即一次计算每层的全部 3,072 个全局专家，而不是关闭专家计算。它与融合 MHC、Triton sink attention、融合 SwiGLU7 组合使用，是本次 18 分 50 秒实片的实际路径。

此前为降低 BF16 反量化工作区，曾通过 `MAGI2_MOE_EXPERT_CHUNK=768` 将专家分为 4 块：

1. 先完成全局路由排序；
2. 对每块专家只反量化对应切片；
3. 对路由 token 切片执行原 MoE 内核；
4. 各块结果累加。

分块实现必须区分块内专家编号和全局专家编号，后者用于映射注意力 head。`mh_moe_fwd` 的 `experts_per_head` 与 `expert_id_offset` 参数保留这一能力，其他显卡仍可选择正整数分块，但本机默认不再分块。

早期分块数值验证：

| 比较 | 相对 L2 误差 |
|---|---:|
| 完整模式自身重复运行 | `2.62e-5` |
| 两半分块 vs 完整模式 | `4.32e-5` |
| 768 专家分块 vs 完整模式 | `3.33e-4` |

早期 768 分块路径曾将完整前向从约 135 秒降至 43.62 秒，峰值从 25.82 GiB allocated / 30.70 GiB reserved 降至 22.51 GiB / 28.82 GiB。上述内存数据属于该历史路径，不能当作最终全专家配置的峰值。

最终选择说明减少单个算子的工作区不等于端到端最快：还需考虑重复分块开销、其他中间张量及 WDDM 显存压力。路由选择使用独立的加 bias 分数张量，最终概率加权保持未加 bias 的原始值；不再用原位修改节省这块内存。

### 4.6 文本编码器提前释放

MAGI-2 的 Qwen3.5 文本编码器约 52 GB。

新增 `release_after_encode`：

- 两个文本编码节点都启用，避免依赖 ComfyUI 不保证的节点执行顺序；
- 文本向量写回 CPU 后立即释放编码器；
- 去噪阶段不再同时保留 52 GB 权重；
- 代价仅是约 0.5 秒的本地 mmap 重载。

Windows 32 GB 显卡必须使用 `text_encoder_device=cpu`；约 52 GB 的编码器本身无法完整放进 32 GB 显存。

### 4.7 融合 MHC 归一化与投影

`vendor/magi2/inference/model/mhc_fused.py` 将原先分开的 RMS、按模态权重缩放和 `phi_fused` 矩阵乘法合并到 Triton 内核，避免生成约 **2.65 GiB** 的 FP32 归一化中间张量。

- 两次读取输入，先累计平方和，再计算归一化后的投影；
- 点积使用 `input_precision="ieee"`；
- 专用内核目前固定 `D=12288`、输出 24 列，内部填充到 32 列；
- 仅在 Windows 推理模式、FP32 MHC 和匹配的 RMS 模块下默认启用，原 PyTorch 路径仍保留。

该优化的重点是减少中间张量和显存压力，而非改变 MHC 的数学结构。

### 4.8 视频与音频 VAE 解码

当前以 **Wan 全量分块 VAE** 作为画质参照：空间 tile 256、overlap 32，时间 tile 32、overlap 8。原生完整 `VAEDecode` 曾在 WDDM 超分配合计约 61 GiB 后无法继续加载音频 VAE，因此不能在 32 GB 显卡上直接使用。

**MAGI-2 Turbo VAE Decode** 作为可选加速路径：

- 加载 `models/magi2/turbo_vae/TurboV3-Wan22-TinyShallow_7_7.json` 和同目录的 `checkpoint.ckpt`；
- 以 BF16 权重和 latent 解码；
- `output_offload=true` 将解码输出分块收集到 CPU，限制 GPU 占用；
- 解码结果转换到 `[0, 1]`，再交给 ComfyUI 视频节点；
- 音频仍由 Stable Audio Open VAE 解码。

当前验收采用 Wan 单输出，Turbo 节点保留为可选项，但不纳入默认 20 步工作流。此前 16 步、20 分 33 秒与 18 分 50 秒的对照受路由回归影响，只保留为历史耗时记录，不作为画质依据。

### 4.9 类 XTIER 三层专家缓存

针对每次前向重复读取约 56.95 GiB 专家的问题，借鉴 XTIER 的分层缓存思路，实现三级缓存，并非 XTIER 官方实现：

| 层级 | 存储 | 实现 |
|---|---|---|
| L1 | GPU 活跃工作区 | 当前层活跃 NVFP4 专家；每块 768 个专家，BF16 工作区约 1.41 GiB |
| L2 | 系统内存 | 每头 128 个热专家约 28.48 GiB；两个 pinned 缓冲区共 3.16 GiB，用于热命中和下一层冷专家预取 |
| L3 | G 盘 NVMe | 专家连续记录包约 56.95 GiB；只读取当前路由未命中的冷专家 |

- `tools/pack_experts.py` 将每层 9 个 NVFP4 张量按全局专家重新排列，每个记录 **552,972 字节**；不修改权重字节，原 safetensors 文件保留。
- `source_layers` 保存每层、每个张量的真实绝对 `data_offsets`，不得假定层间等距；层间还夹有路由和其他权重。
- 打包文件约 **56.954 GiB**，需要额外磁盘空间，不包含在代码仓库中。
- 全局编号为 `global_expert = head * 256 + expert`，配置为 12 头、每头 256 个专家。索引由层号、全局专家号和固定记录大小直接定位，避免逐张量小读取。
- 第一次前向读取整层并按当前路由建立热表；每头保留前 128 个热专家，热表约 **28.48 GiB**。热表随当前生成动态建立，不写死某个提示词的专家编号。
- 另用两个共约 **3.16 GiB** 的 pinned 暂存区。热专家从内存复制，冷专家由独立线程在当前层计算时预取，未命中再回退到打包文件连续读取。
- 后续前向只上传实际活跃的专家，并通过稀疏全局 ID 映射计算。所有 top-k 选中的专家都保留，未命中缓存不代表跳过计算。
- 不使用跨层简单 LRU，避免 36 层循环导致热数据反复换出。
- 活跃专家数不作为 Triton 编译常量，避免每层因数量不同重新编译；二分查找深度按完整专家数固定。
- 默认按固定容量分配、随层释放的缓冲区，只写活跃前缀，避免尺寸变化造成碎片，也避免在注意力阶段长期占用工作区。`MAGI2_REUSE_EXPERT_BUFFER=1` 仅用于显存更充裕场景的持久预留；实测全容量持久预留曾使 reserved 达到 32.25 GiB，32 GB 默认不启用。

消除按活跃专家数重复编译后，分项短测的 MoE 时间由约 8.63 秒降至缓存轮 **2.54 秒**；按需分配时首轮约 **2.69 秒**，峰值 **25.76 GiB allocated / 26.03 GiB reserved**。这些是带同步分项计时的短测数据，不代替完整 20 步端到端结果。

初版打包器曾错误假定层间等距，导致第 1 层起读错权重并产生 NaN；对应的黑帧、低读盘量和低显存数据全部作废。修正后按逐层真实偏移重新打包和验收。全部 36 层已按真实偏移抽样验证字节一致；第 1 层全部 3,072 个专家的 9 个张量均逐字节一致，真实 GPU 反量化无 NaN，稀疏 MoE 与全量参考的相对误差约 `8.09e-05`。稀疏映射单专家场景逐位一致，多专家场景与原后端波动同量级，独立冷热缓存生命周期检查通过。首轮及缓存轮共 72 次逐层全量对照已完成，平均相对误差 `8.47e-05`、最大 `1.62e-04`。最终类 XTIER 三层缓存配置的 20 步 Wan 实片实测 **23 分 25.829 秒**，较约 32 分钟缩短约 27%，见第 6.6 节。热缓存仍为可选优化路径，不替代未设置专家包时的兼容回退，也不代表通用生产级认证。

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

### 5.5 连续大块 I/O 合并

尝试过合并专家读取范围以减少文件操作，但真实前向没有形成有效收益。最终仍使用简单的逐层同步加载、计算和释放，不保留额外预取复杂度。

## 6. 实际端到端验证

### 6.1 2 步 256×256 冒烟

目的：验证文件链路，不作为质量基准。

- 自动文本编码、正负 CFG、2 步 UniPC；
- 输出 125 帧、10 秒；
- H.264 视频、AAC 双声道 44.1 kHz；
- 音视频时长一致。

### 6.2 540p、20 步、结构化提示词

参数为 896×512、20 步、seed 42、视频 CFG 5.0、音频 CFG 7.0。结构化提示词覆盖机器人外观、镜头、光线、时间轴和声音设计。

- 输出 125 帧、10 秒；
- 实测总耗时 **31 分 32 秒**；
- 抽帧确认机器人、岩石山脊、云海、日出和横向运动已形成；
- 音频非静音，平均音量 -34.7 dB，峰值 -15.4 dB。

该测试用于早期画质验证，并非当前最快配置。

### 6.3 路由修复与专家缓存的数值验证

修正打包偏移后，使用真实 540p 输入逐层比较稀疏缓存路径与原始全量专家路径：

- 首轮 36 层及缓存命中轮 36 层，共 **72 次对照全部通过**；
- 相对误差最小 `4.64e-05`、平均 `8.47e-05`、最大 `1.62e-04`；
- 第 1 层全部 3,072 个专家的 9 个张量均逐字节一致，打包视图反量化与原权重一致；
- Wan 冒烟输出 `packed_debug2_00001_.mp4` 成功生成，但该 1 步结果只用于链路验证，不代表可用画质；
- 初版打包偏移错误产生的黑帧、低读盘量和低显存数据全部排除，不作为性能结果。

正式验收采用相同机器人提示词、seed 42、20 步、896×512 和 Wan 全量分块 VAE，不再强制 20 分钟时限。单提示词验证不等于通用生产级画质认证。

### 6.4 20 步 Wan 实片与显存碎片

`verified20_dynamic_00001_.mp4` 已完成：896×512、125 帧、12.5 fps、10 秒，H.264 + AAC 双声道 44.1 kHz。抽帧确认机器人结构、腿部运动、山脊、云海和日出正常，明显好于错误路由的版本，说明画质修复有效。

但该次完整 `/prompt` 耗时 **4,205.128 秒（约 70 分钟）**，不能作为理想生产性能。allocated 约 26 GiB，而 reserved 后半程增长至约 29.88 GiB，采样逐步变慢，符合不同活跃专家数造成缓冲区尺寸变化和显存碎片累积的现象。

随后改为**固定容量、随层释放**的缓冲区，只写活跃前缀，不在注意力等阶段长期保留全量工作区，并在每次完整前向边界通过 `MAGI2_EMPTY_CACHE_EXPERTS=1` 清理未使用的 CUDA 缓存块。3 步短测中，reserved 稳定在约 **26.3–26.4 GiB**，平均约 **93 秒/步**，优于此前后半程约 200 秒/步。完整 20 步复测用于确认该收益能否保持。

### 6.5 最终稳定复测

`verified20_stable_00001_.mp4` 使用正确路由、热专家缓存、运行时专家数量和前向边界缓存清理，完成 20 步、896×512、Wan VAE 实片：

- 完整请求耗时 **1,919.746 秒（31 分 59.746 秒，约 32 分钟）**；ComfyUI 日志为 31 分 57 秒；
- Prompt ID：`22ffd3da-b4ec-410a-8bb9-b3b0f1f31d8e`；
- 后半程约 **87–89 秒/步**，没有前次逐步恶化至约 200 秒/步的现象；
- reserved 约 **26.4 GiB**，前向边界清理后约 **18.7 GiB**；
- 输出为 125 帧、12.5 fps、10 秒，H.264 + AAC 双声道 44.1 kHz；
- 抽帧确认机器人结构、腿部运动、山脊、云海和日出正常，与错误路由版本相比画质明显恢复。

| 配置 | 完整请求耗时 | 说明 |
|---|---:|---|
| 未治理显存碎片的 20 步 Wan | 4,205.128 秒 | 后半程 reserved 持续上升 |
| **稳定配置的 20 步 Wan** | **1,919.746 秒** | **约降低 54%，后半程稳定** |

该结果只覆盖单个机器人提示词，不构成通用生产级画质或性能认证。`MAGI2_EMPTY_CACHE_EXPERTS` 在热缓存路径默认启用，可显式设为 `0` 关闭；未设置 `MAGI2_EXPERT_PACK` 时仍使用原始流式路径。

### 6.6 类 XTIER 三层缓存、预取与 GPU 利用率

最终采用类 XTIER 的三层缓存框架，针对整体 GPU 利用率长期偏低的问题，进一步比较热表容量、反量化工作区和数据预取：

- 每头 128 个热专家时，热表约 **28.48 GiB**。缓存轮示例磁盘读取由每头 64 时的约 **37.27 GiB** 降至 **23.25 GiB**，但端到端每步仅从约 90 秒降至 85 秒，说明只扩大热表并不足够。
- 每块 768 个专家时，BF16 工作区约 **1.41 GiB**，不再为整层保留约 5.625 GiB。实测 reserved 约 **22.5 GiB**，MoE 仍约 **2.5 秒**，共享内存从任务管理器观察到的约 2.2 GiB 降至短测采样的约 74 MiB。分块不丢弃任何选中的专家。
- `MAGI2_PREFETCH=1` 使用独立线程、文件句柄和 pinned 缓冲区，在当前层计算时预读下一层的非热专家。前台先查热表，再读已完成的预取缓冲区，未命中才回退到磁盘。
- 64 热专家加预取的缓存轮加载约 **18.8 秒**；128 热专家加预取和 768 分块后约 **13.2 秒**，短测第三步约 **76 秒/步**。
- 一组五次 GPU 利用率采样为 100%、28%、99%、63%、99%，平均约 **78%**。这只是短测采样，不代表所有阶段都能维持高利用率；系统内存余量一度约 7.8 GiB，因此不再扩大热表。

最终完整 20 步复测 `verified20_prefetch_00001_.mp4` 已通过：完整请求 **1,405.829 秒（23 分 25.829 秒）**，Prompt ID 为 `fc8b6fce-344d-48cd-8852-69995fd40637`。后半程约 **59–63 秒/步**，reserved 稳定在约 **22.5 GiB**。输出为 896×512、125 帧、12.5 fps、10 秒，H.264 + AAC 双声道 44.1 kHz；抽帧确认机器人结构、腿部运动、山脊、云海和日出正常。与未启用预取时约 32 分钟相比再缩短约 **27%**，与未治理显存碎片时约 70 分钟相比缩短约 **67%**。预取和分块只改变数据调度与工作区大小，不改变原始路由或专家选择。该结果仍属于单提示词验证，不构成通用生产级认证。

## 7. 运行环境变量

Windows 默认值由 `fork_env.py` 设置，已有环境变量优先：

| 环境变量 | 默认值 | 作用 |
|---|---|---|
| `MAGI2_STREAM_EXPERTS` | 由启动脚本设置 `1` | 启用专家流式 |
| `MAGI2_NO_TORCH_COMPILE` | Windows `1` | 避免当前环境的编译异常 |
| `MAGI2_SDPA_BACKEND` | Windows `triton` | Triton 融合 sink attention |
| `MAGI2_SDPA_CHUNK` | Windows `16384` | 非 Triton 后端的 query 分块；Triton 内核不使用 |
| `MAGI2_MOE_EXPERT_CHUNK` | 原始路径 `0`；热缓存稀疏路径默认 `768` | 分块反量化以控制 BF16 工作区；可显式覆盖 |
| `MAGI2_MHC_FUSED` | Windows `1` | 融合 MHC 归一化与 `phi_fused` 计算 |
| `MAGI2_MOE_QUANT` | `nvfp4` | NVFP4 专家格式 |
| `MAGI2_MOE_FP8` | `1` | 非 NVFP4 路径的 FP8 选项 |
| `MAGI2_CFG_SEQUENTIAL` | `1` | 正负 CFG 顺序执行 |
| `MAGI2_EXPERT_PACK` | 未设置 | 可选专家包路径；设置后启用打包缓存路径 |
| `MAGI2_EXPERT_CACHE_PER_HEAD` | 热缓存路径默认 `128` | 每层每头缓存的热专家数；较低内存可降至 `64` |
| `MAGI2_EXPERT_CACHE_GB` | `12` | 显式指定每头数量为 `0` 时使用的内存预算 |
| `MAGI2_REUSE_EXPERT_BUFFER` | `0` | 可选持久预留；默认固定容量、随层释放，控制碎片和峰值 |
| `MAGI2_EMPTY_CACHE_EXPERTS` | 热缓存路径默认 `1` | 每次完整前向边界清理未使用的 CUDA 缓存块；可显式设为 `0` 关闭 |
| `MAGI2_PREFETCH` | 热缓存路径默认 `1` | 当前层计算时预读下一层的非热专家；可显式设为 `0` 关闭 |
| `MAGI2_PROFILE_EXPERTS` | 未设置 | `1` 时记录每层加载与 MoE 时间 |
| `MAGI2_DEBUG_EXPERT_REFERENCE` | 未设置 | `1` 时逐层计算全量参考，仅用于调试，耗时不计入正常性能 |

启动脚本同时把 `TEMP`、`TMP`、`HF_HOME`、`TORCH_HOME`、`TRITON_CACHE_DIR`、`CUDA_CACHE_PATH`、`PYTHONPYCACHEPREFIX` 等指向 `%MAGI_ROOT%\.cache`，防止测试数据写入其他磁盘。

## 8. 复现步骤

1. 按主 README 下载主模型、Wan VAE、文本编码器和音频 VAE；Turbo VAE 仅在选用该解码器时需要。
2. 将仓库放入 ComfyUI 的 `custom_nodes/`。
3. 在独立目录安装 Transformers 5.5.4 和 Hugging Face Hub 1.5.0，避免升级原 ComfyUI 环境。
4. 根据实际路径修改 `start_magi2_stream.bat` 中的 `MAGI_ROOT`，保持缓存和输出在测试盘。
5. 如需实验热缓存，在仓库根目录执行以下命令生成专家包，预留约 57 GiB 额外磁盘空间：

   ```bash
   python tools/pack_experts.py \
     <ComfyUI>/models/diffusion_models/magi2_preview_nvfp4_comfy.safetensors \
     <ComfyUI>/models/diffusion_models/magi2_preview_nvfp4_experts.magi2experts
   ```

   将 `MAGI2_EXPERT_PACK` 指向生成的文件，并将 `MAGI2_EXPERT_CACHE_PER_HEAD` 设为 `128`、`MAGI2_MOE_EXPERT_CHUNK` 设为 `768`、`MAGI2_EMPTY_CACHE_EXPERTS` 和 `MAGI2_PREFETCH` 设为 `1`。内存不足时可将热表降为 `64`。未设置 `MAGI2_EXPERT_PACK` 时保留原逐层流式路径。
6. 启动服务后，可用 `workflows/magi2_stream_smoke.json` 做低成本链路测试。
7. 使用 `workflows/magi2_stream_540p20.json` 进行 20 步、540p、Wan VAE 生成；API 对应 `workflows/magi2_stream_540p20_api.json`。
8. 保持 CPU 文本编码器和两个文本编码节点的 `release_after_encode=true`。只有使用 Turbo VAE 时才需要设置其 `output_offload=true`。

耗时依赖具体硬件、磁盘缓存和同时运行的程序。复现画质或速度时应保留工作流的提示词、seed、步数、CFG 和解码器设置。打包器记录原文件头哈希和逐层真实偏移；更换模型文件后应重新生成专家包。

## 9. 当前限制与后续方向

未支持：

- 流式路径 LoRA；
- 1080p Refiner 流式卸载；
- 并发前向；
- 原生 FP4 GEMM；
- 正式画质基准和大规模提示词评测。

后续可能方向：

- 将 NVFP4 解码融合进 MoE GEMM，进一步去掉 BF16 专家工作区；
- 为 Refiner 增加独立分块/流式路径；
- 支持 LoRA 与流式专家共存；
- 在 Linux/Hopper 或 96 GB 显卡上与官方实现做逐项数值和性能对照。

## 10. 代码入口

| 文件 | 作用 |
|---|---|
| `expert_stream.py` | 逐层专家同步加载、安装、释放和显存统计 |
| `expert_pack_format.py` | 专家包格式、逐层真实偏移和完整性检查 |
| `expert_pack.py` | 热专家表、冷专家连续读取、稀疏加载和可选全量对照 |
| `tools/pack_experts.py` | 不修改权重字节的专家连续打包工具 |
| `magi2_comfy_model.py` | ComfyUI 模型注册、流式 ModelPatcher、卸载恢复 |
| `nodes_model.py` | 文本编码、latent、Guider、采样、Turbo VAE 和音频解码节点 |
| `fork_env.py` | Windows 默认环境与隔离导入 |
| `vendor/magi2/inference/model/magi2_preview.py` | 注意力、SwiGLU7、MHC 和 MoE 分支接入 |
| `vendor/magi2/inference/model/triton_attention.py` | Triton 融合 sink attention |
| `vendor/magi2/inference/model/mhc_fused.py` | 融合 MHC 归一化与投影 |
| `vendor/magi2/inference/flash_mh_moe/route.py` | 原始路由选择分数与未偏置概率加权 |
| `vendor/magi2/inference/flash_mh_moe/nvfp4.py` | 支持打包视图步长的 NVFP4 反量化 |
| `vendor/magi2/inference/flash_mh_moe/triton/mh_moe_fwd.py` | 稀疏全局专家 ID 到 head 的映射与 MoE 内核 |
| `workflows/magi2_stream_540p20*.json` | 20 步、540p、Wan VAE 工作流 |
| `workflows/magi2_stream_smoke*.json` | 低成本链路验证工作流 |
| `start_magi2_stream.bat` | 单机 Windows 启动、缓存隔离和流式开关 |
