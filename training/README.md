# MAGI-2-preview LoRA 训练接口

**实验性功能。** 本目录继承原始发布的训练适配器接口，本项目没有在 RTX 5090 32 GB 上验证训练器，也不引用原项目的训练性能数据。

可训练非专家权重上的低秩适配器，包括注意力和 MLP 线性层；也可选择路由、归一化等原生参数组。114B 专家库保持冻结的 4-bit NVFP4 形式。支持视频、静帧和音频，带声音的视频可联合训练画面与声音。

## 文件

| 文件 | 作用 |
|---|---|
| `train_precompute.py` | 视频/静帧与字幕 -> 缓存 latent 和文本特征 |
| `train.py` | 训练器 |
| `train_loss_probe.py` | 前向检查缓存样本的 loss |
| `train_probe.py` | 测量指定输入尺寸的训练步时间与显存 |
| `../tools/adapter_to_comfy_lora.py` | 将适配器转换为 ComfyUI LoRA |
| `../vendor/magi2/inference/train/` | 专家内核反向、LoRA 和 loss |

脚本从 `../vendor/magi2` 或 `MAGI2_FORK_DIR` 导入 MAGI-2 代码。训练器面向完整显存环境，大于本项目验证的 32 GB。

## 依赖与数据

- 使用 NVFP4 checkpoint 的分片形式，而不是 ComfyUI 单文件；还需要 `text_encoder/`、`vae/` 和 `stable-audio-open-1.0/`。
- 需要 `ffmpeg`、`ffprobe` 和 `scipy` 准备数据。
- 本项目未验证训练器在普通 Python 环境或 32 GB 显存下的运行。

所有命令使用以下环境：

```text
MAGI2_CKPT_ROOT=<release dir>   MAGI2_NVFP4_CKPT=<nvfp4 shard dir>
MAGI2_NO_DIST=1  MAGI2_NO_MAGI_COMPILER=1  MAGI2_MOE_FP8=1  MAGI2_MOE_QUANT=nvfp4
MAGI2_MOE_AUTOGRAD=1  MAGI2_LAYER_CHECKPOINT=1
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
```

## 1. 准备数据

媒体目录中每个文件旁边放字幕：`name.mp4` + `name.txt`，或 MAGI-2 的结构化 `name.json`。视频最长 10 秒，可带或不带声音；静帧用于学习外观。

```bash
python training/train_precompute.py --data <clips dir>  --out cache/vid    --size 448x256
python training/train_precompute.py --data <stills dir> --out cache/stills --size 896x512
```

文本特征是数据准备中最慢的部分；`--text-device cuda` 可把文本编码器放到 GPU。

## 2. 训练

```bash
python training/train.py --cache cache/vid cache/stills --out runs/my_lora \
    --schedule video:2500,image:1000,video:2500 \
    --lora attn+mlp --rank 16 --lr 1e-4 --save-every 250 --last-every 50
```

- `--schedule kind:steps,...` 支持 `video`、`image`、`mixed`。
- `--lora attn | attn+mlp | all | none`，以及 `--rank`。
- `--native router,norms,sinks,mhc,adapters` 可训练对应原生参数组，并使用 `--native-lr`。
- `--resume runs/my_lora/adapter_last.safetensors` 可继续训练，包括优化器状态。
- 显存不足时可使用 `--gpu-mem-fraction` 和 `--max-latent-frames` 限制占用。

本项目不提供训练速度、显存峰值或收敛效果的数值；这些属于未在当前 32 GB 环境验证的内容。

## 3. 使用适配器

ComfyUI 中先转换，再使用原生 **LoraLoaderModelOnly** 节点：

```bash
python tools/adapter_to_comfy_lora.py runs/my_lora/adapter_006000.safetensors my_lora.safetensors \
    --base <magi2_preview_nvfp4_comfy.safetensors>
```

训练过原生参数组时需要 `--base`。ComfyUI 将 LoRA 合并到 BF16 权重。也可通过 `MAGI2_ADAPTER=<adapter file>` 在 MAGI-2 自己的流水线中不合并加载。

## 实现说明

- 推理专家内核原本只有前向；`moe_autograd.py` 为内核输入和路由概率提供手写反向。专家权重视为常量，反向时按层重新反量化。
- 40 层使用梯度检查点，同一时间只保留一层激活。
- 目标函数对视频和音频 latent 做共享噪声水平的 flow matching；字幕按 `--dropout` 丢弃以保留 guidance 能力。

## 限制

- 单 GPU、batch size 1。
- 专家权重本身不参与训练。
- 本项目未验证训练器在 RTX 5090 32 GB 上的可用性。
