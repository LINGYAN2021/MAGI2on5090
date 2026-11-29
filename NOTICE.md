# 声明、来源与许可

> **声明：此项目由KIMI K3.1PRO 完成。仅作参考。**

本项目是实验性参考实现，不提供任何明示或暗示的可靠性、适用性或结果质量保证。使用者应自行评估硬件、软件、许可证、模型输出和运行风险。

## 上游来源

- 原始 ComfyUI 节点包：`Colnb83/comfyui-magi2-native`，Apache-2.0。
- MAGI-2-preview 推理代码：Sand AI `SandAI-org/MAGI-2-preview`，Apache-2.0。
- NVFP4 量化与转换：`colinb83/MAGI-2-preview-NVFP4`，模型卡声明 Apache-2.0。
- MAGI-2 原始模型：Sand AI `sand-ai/MAGI-2-preview`；权重和第三方组件的许可以上游仓库为准。
- Wan2.2 VAE、Stable Audio Open VAE 及其他第三方组件保留其原始版权与许可，详见对应上游发布。

本仓库包含对上述上游代码的修改和新增实现，修改部分同样按 Apache-2.0 发布。仓库不包含模型权重；权重需从上游仓库获取并遵守其许可。

## 第三方代码

`vendor/magi2/` 中的代码来自 Sand AI 的 Apache-2.0 推理实现，并包含本项目为 32 GB 流式运行所做的修改。原始版权声明保留在对应文件中。

## AI 参与说明

本仓库的流式卸载、Windows 运行适配、性能分析、工作流和中文文档由 KIMI K3.1PRO 在用户指导下生成和修改。所有结果均应视为实验性工程记录，而不是官方实现或生产级保证。
