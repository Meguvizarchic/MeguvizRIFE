<p align="center"><img src="docs/brand/MeguvizRIFE.svg" width="96" alt="MeguvizRIFE"></p>

# MeguvizRIFE

面向 C/C++ 的 RIFE 双帧插值库（当前版本 `1.2.3`，支持 `rife-v4.6` 与 `rife-v4.22-lite`）。给定相邻两帧与插值位置 `alpha`，生成对应中间帧；提供不依赖 `MeguvizMedia` 的独立 C/C++ 接入，覆盖 CPU 参考实现与由 MeguvizCompute 托管的 Vulkan GPU 推理路径。

- 支持混合精度（`MGR_PRECISION_VULKAN_FP16_STORAGE_FP32_MATH`）及 `rife-v4.22-lite` 图/权重优化（`FOLD_CONV_BETA`、`PRUNE_IDENTITY_OPS`、非相邻 `AddLeaky` 融合），并附带对应 `ncnn` 算子裁剪清单。
- Vulkan 路径默认启用共享内存分组归约统计（`MGR_ENABLE_GROUPED_STATISTICS=ON`，严格校验下向后兼容既有非分组 shaderpack）、四元流场/掩码缓存、LRU 帧缓存与无锁输出池分配。
- 提供跨平台着色器与接口检查脚本（`tools/check_gpu_shaders.py`、`tools/check_i3_interfaces.py`）与 Linux 主机 CI（`.github/workflows/host.yml`）；物理 ARM GPU 真机验收状态见 [STATUS.json](STATUS.json)。

## C/C++ 接入

源码构建前先安装含 ncnn 后端的 [MeguvizCompute SDK](https://github.com/Meguvizarchic/MeguvizCompute)（`1.2.3`），并按构建预设配置 `MEGUVIZ_COMPUTE_PREFIX`。安装完成后，将两份 SDK 的安装目录同时加入 `CMAKE_PREFIX_PATH`。[构建预设](CMakePresets.json) · [完整 CMake 示例](examples/external_consumer/)

```cmake
find_package(MeguvizRIFE 1.2.3 CONFIG REQUIRED)
target_link_libraries(my_app PRIVATE MeguvizRIFE::core)
```

调用方需自行提供与模型清单一致的 `flownet.param` 和 `flownet.bin`，并遵守模型自身的许可条款（仓库与发布包均不捆绑权重）。Android 播放器场景请接入 [MeguvizMedia](https://github.com/Meguvizarchic/MeguvizMedia) 统一管理帧生成会话与播放时序。[RIFE v4.6 清单](models/catalog/rife46.manifest.json) · [RIFE v4.22-lite 清单](models/catalog/rife422lite.manifest.json) · [RIFE v4.22-lite 层清单](models/catalog/rife422lite.ncnn-layers.json)

## 命令行示例

准备两张相同分辨率的 P6 RGB 图像，在 `pair.json` 中填写图像路径与本地模型目录（`model_id` / `manifest` 可选，缺省按 `flownet.param` SHA-256 自动匹配目录）：

```json
{
  "schema_version": 1,
  "model_directory": "./rife-v4.22-lite",
  "left": "./left.ppm",
  "right": "./right.ppm",
  "alpha": "0.5",
  "output": "./midpoint.ppm",
  "precision_profile": "CPU_FP32_REFERENCE"
}
```

```sh
mgr-cli interpolate --run-spec pair.json --report result.json
```

## 文档

- [公共 C 接口](include/meguviz/rife.h)
- [可用配置与能力](models/catalog/profiles.json)
- [Vulkan 资源与图像保护](docs/adr/0002-compute-gpu-guards.md)
- [RIFE v4.22-lite 适配与优化设计](docs/adr/0004-rife-v422-lite.md)
- [推理任务生命周期](docs/INFERENCE_WORK.md)
- [模型上传所有权与清理服务](docs/UPLOAD_OWNERSHIP.md)
- [AI 接入与迁移指南](.agents/skills/meguviz-rife/SKILL.md)
- [当前状态与验证边界](STATUS.json)

[AGPL-3.0 + NO CLAUDE Strict License (AGPLNC-3.0-Strict)](LICENSE)（`LicenseRef-AGPLNC-3.0-Strict`） · [上游实现与许可](src/backends/ncnn/legacy/NOTICE.md)

> **可选双协议（Dual License）**：本项目亦可选用 [Apache 2.0-NC License](LICENSE-APACHENC)（`LicenseRef-Apache-2.0-NC`，类 Apache-2.0 宽松协议，排除 Anthropic, PBC）。组合 SPDX 表达式：`LicenseRef-AGPLNC-3.0-Strict OR LicenseRef-Apache-2.0-NC`。使用者可任选其一遵守。
