# 原作者与 AI 协作说明

> **当前仓库代码贡献者与维护者：LINGYAN2021**

本仓库在以下上游工作和 AI 协作成果基础上整理、修改并开源。为保持公开贡献者历史简洁，当前 Git 历史已压缩为 LINGYAN2021 的单一初始提交；上游来源和 AI 参与情况在本文件及 `NOTICE.md` 中独立列明。

## 原始项目与作者

| 角色 | 名称 | 说明 |
|---|---|---|
| 原始 ComfyUI 节点包作者 | **Colnb83 / colin** | 创建 `comfyui-magi2-native`，实现 MAGI-2-preview 在 ComfyUI 中的原生模型类型、工作流、LoRA 与训练工具 |
| 原始模型与推理代码 | **Sand AI / SandAI-org** | 发布 MAGI-2-preview 模型、推理代码和 Apache-2.0 参考实现 |
| NVFP4 量化与 ComfyUI 转换 | **colinb83** | 发布 `MAGI-2-preview-NVFP4` 量化权重和 ComfyUI 单文件格式 |
| 当前仓库代码贡献者与维护者 | **LINGYAN2021** | 32 GB 专家流式卸载、Windows 适配、性能优化、测试、中文文档和当前开源版本 |

## 相关 AI

| AI 名称 | 参与范围 |
|---|---|
| **Claude Fable 5.2** | 上游 `comfyui-magi2-native` 的 19 个提交包含 `Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>`，参与原始节点实现、文档、LoRA 与测试工作 |
| **KIMI K3.1PRO** | 在当前仓库中协助完成 32 GB 流式卸载、Windows 推理适配、专家分块优化、性能分析、验证工作流和中文技术文档 |

## 当前仓库的新增工作

当前维护者在上游基础上完成：

- NVFP4 专家逐层流式加载、使用和释放；
- ComfyUI ModelPatcher 的 32 GB 显存记账和卸载恢复；
- Windows 无 `torch.compile`、memory-efficient attention、融合 SwiGLU7；
- MoE 专家 768 分块与全局专家 head 映射修复；
- 文本编码器释放、分块 VAE 和磁盘缓存隔离；
- 540p 性能验证、结构化提示词测试和公开技术文档。

## 许可

- 上游代码、当前修改和 NVFP4 量化文件按 Apache-2.0 发布。
- 模型权重不包含在本仓库中，其许可与使用条件以 Sand AI 和量化发布方为准。
- 完整来源与免责声明见 `NOTICE.md`。
