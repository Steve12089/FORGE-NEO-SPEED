# sdforgeneo-SPEED

[English](README.md) | **中文**

**SPEED**（Spectral Progressive Diffusion，谱域渐进扩散）的 **Stable Diffusion WebUI Forge Neo** 采样器实现。

它不在第一步就对完整 latent 去噪：SPEED 先在一个经谱域截断的低分辨率网格上采样，再分阶段把 latent 扩回全分辨率。昂贵的高分辨率卷积/注意力只在后段执行，而靠前的、图像还基本是噪声的步骤只在很小的一部分像素上运行。

本仓库是官方 SPEED 代码库的 Forge Neo 移植版。在此基础上附带一组本地补丁，让 SPEED 能被 Forge 自己的采样器注册表驱动——最重要的是 **`UniPC`** 与 **`UniPC Adv`** 系列——并把原本"悄悄换成 Euler"的静默错误改成硬性报错。见[本副本改了什么](#本副本改了什么)。

---

## 本副本改了什么

上游移植版只做一次查表：

```python
sampler_fn = getattr(k_diffusion.sampling, f"sample_{sampler_name}", None)
if sampler_fn is None:
    sampler_fn = kds.sample_euler          # 静默回退
```

而 `k_diffusion.sampling` 里没有 `sample_unipc`，也不会有：Forge 把 `UniPC` 以**可调用对象**（`modules/sd_samplers_extra.py::sample_unipc`）的形式注册在自己的采样器表里，而不是注册成 `sample_*` 符号。于是在 SPEED 里选 `UniPC` 当基础求解器时，实际跑的是**纯 Euler**，控制台一个字都不提示，而 PNG infotext 照样写成 `UniPC`。这样测出来的数据全部无效。

| 方面 | 上游移植版 | 本副本 |
| --- | --- | --- |
| 基础求解器发现 | 只有 `dir(k_diffusion.sampling)` 里的名字 | 额外收进 Forge 注册表里的求解器：`UniPC`、`Restart`，以及采样器扩展注册的 `UniPC Adv …` |
| 未知求解器 | 静默回退到 `sample_euler` | 抛出 `RuntimeError`，说明是哪个求解器、为什么不能分段 |
| 前端 | 全部塞在一个折叠面板里 | `SPEED Base Sampler` + `SPEED Manual Sigmas` 常驻可见，其余进 `Advanced Settings` 折叠面板 |
| 控制台 | 无 | 走 Forge 注册表（而非 k-diffusion）时向 stderr 打一行 |
| 可追溯性 | 无 | `LOCAL_PATCH.md` 记录补丁内容、动机与回滚方式 |

`_resolve_sampler_fn()` 的解析顺序：`k_diffusion.sampling.sample_<name>` → `sd_samplers.find_sampler_config(name)` + `constructor(model).func` → 抛错。`KDiffusionSampler` 在 `funcname` 本身可调用时会原样保存，所以第二条路径取到的正是 SPEED 每段要调用的原生 `fn(model, x, sigmas, ...)`。

---

## 工作原理

1. **过渡调度。** 默认的 `delta_optimal` 用模型拟合的功率谱 `P(ω) = A·|ω|^-β` 和噪声容差 `δ` 算出过渡时刻（论文式 9/10）；`manual` 模式则由你直接给出 sigma 阈值。
2. **初始截断。** 进入采样器的 latent 先经 DCT 截断降到最粗的尺度，第一段完全不产生全分辨率计算。
3. **逐段求解。** 每对相邻尺度之间，用基础求解器在自己的 sigma 切片上单独运行一次；`extra_args` 里的条件张量（ControlNet 提示等）按当前网格尺寸插值。
4. **谱域扩展。** 过渡时在 DCT/FFT 域补零扩到下一尺度，新增的高频系数用带种子的噪声填充，状态按 `κ = r / (1 + (r−1)·t)` 缩放、flow-matching 时间重对齐为 `t̃ = t·κ`（式 5/6），使下一段从轨迹上一致的位置继续。
5. **还原。** 采样期间把 `k_diffusion.sampling` 里被 WebUI 劫持的 `torch` 模块（`TorchHijack`，会强制使用全分辨率噪声形状）换成真正的 `torch`，并在 `finally` 中还原。

---

## 环境要求

- **Stable Diffusion WebUI Forge（Neo 分支）** — 开发与测试基于 Forge `neo 2.33.1`。
- 可用的 `torch`、`numpy` 与 `scipy`（需要 `scipy.fft` 的 `dctn`/`idctn`），Forge 环境自带。
- 不修改任何 Forge 核心文件；所有代码都在 `scripts/` 下。

## 安装

1. 打开 Stable Diffusion WebUI Forge。
2. 进入 **Extensions → Install from URL**，粘贴（不要带尾部斜杠，或直接用 `.git` 地址）：
   ```text
   https://github.com/nnnmouse/sdforgeneo-SPEED.git
   ```
3. 重启 WebUI，**Sampling method** 下拉里就会出现 `SPEED`。

如果想用带本文补丁的版本而不是上游仓库，直接把整个目录复制到 `extensions/sdforgeneo-SPEED` 即可——上述改动是本地修改（见 `LOCAL_PATCH.md`），上游仓库里并没有。

---

## 使用

1. 在 txt2img / img2img 的 **Sampling method** 里选 **`SPEED`**。
2. 页面上常驻两个高频调节项：
   - **SPEED Base Sampler** — 每段使用的基础 ODE 求解器。
   - **SPEED Manual Sigmas** — 逗号分隔的过渡阈值，仅 `manual` 模式使用。
3. 展开 **SPEED (Spectral Progressive Diffusion) Advanced Settings** 调节谱域与调度参数。
4. 生成。所有参数在生成开始时读取，改完对下一次生成立即生效，无需重启 WebUI。

全部参数都会写入 PNG infotext（`SPEED Base Sampler`、`SPEED Transform`、`SPEED Mode`、`SPEED Model Preset`、`SPEED Scales`、`SPEED Delta`、`SPEED Manual Sigmas`、`SPEED Spectrum A`、`SPEED Spectrum Beta`、`SPEED Seed Offset`），可通过 **PNG Info → Send to txt2img/img2img** 还原。

---

## 参数说明

| 参数 | 位置 | 默认值 | 说明 |
| --- | --- | --- | --- |
| **SPEED Base Sampler** | 常驻 | `euler` | 每段的基础求解器：任意 k-diffusion 求解器，外加 `UniPC` / `Restart` 及 `UniPC Adv` 系列等 Forge 注册项 |
| **SPEED Manual Sigmas** | 常驻 | `0.85` | 逗号分隔的 sigma 阈值，递减排列（如 `0.95, 0.85`）；仅 `manual` 模式使用，条目数会自动补齐/截断到 `len(scales) - 1` |
| **Transform Basis** | 高级 | `dct` | `dct`（论文默认，能量更集中）或 `fft`（频谱补零） |
| **Transition Mode** | 高级 | `delta_optimal` | `delta_optimal` 由功率谱推导阈值；`manual` 用上面的 sigma 列表 |
| **Power-Spectrum Preset** | 高级 | `flux` | `flux`、`wan21`，或 `custom` 手填 `A`/`β` |
| **Resolution Scales** | 高级 | `0.5, 1.0` | 逗号分隔的分辨率比例，严格递增并以 `1.0` 结尾（缺失会自动补上），如 `0.25, 0.5, 1.0` |
| **Delta Threshold** | 高级 | `0.01` | delta-optimal 公式中的噪声容差 `δ`（式 9），越小过渡越晚 |
| **Spectrum A (Custom)** | 高级 | `203.615097` | 幂律幅值，仅 preset 为 `custom` 时生效 |
| **Spectrum Beta (Custom)** | 高级 | `1.915461` | 幂律衰减指数，仅 preset 为 `custom` 时生效 |
| **Transition Noise Seed Offset** | 高级 | `0` | 加到生成种子上的偏移，用于扩充噪声（每次过渡为 `seed + (段序号+1)·10000`） |

说明：

- 若 `Resolution Scales` 少于两项，或算出的过渡点落在最后一步及之后，SPEED 会静默地在全分辨率上用基础求解器跑一遍——即退化为该求解器，而不是报错。
- 过渡噪声由生成种子派生，因此固定种子 + 固定配置是可复现的。

---

## 采样器兼容性

SPEED 只能驱动暴露原生 `fn(model, x, sigmas, extra_args=, callback=, disable=)` 的求解器——它需要按段调用。

| 基础采样器 | 可用 | 解析途径 |
| --- | --- | --- |
| k-diffusion 求解器：`euler`、`euler_ancestral`、`heun`、`lms`、`dpm_2`、`dpmpp_2m`、`dpmpp_2m_sde`、`dpmpp_2s_ancestral`、`dpmpp_3m_sde`、`dpmpp_sde`、`er_sde`、`res_multistep`、`lcm`、`Kohaku_LoNyu_Yog`、CFG++ 变体等 | ✅ | `k_diffusion.sampling` |
| `UniPC`、`Restart` | ✅ | Forge 采样器注册表（`sample_unipc`、`restart_sampler`） |
| `UniPC Adv`、`UniPC Adv bh1`、`UniPC Adv bh2`、`UniPC Adv vary` | ✅ | Forge 采样器注册表（扩展 `add_sampler`） |
| `DDIM`、`PLMS` | ❌ | 基于 timestep，不是 `KDiffusionSampler` |
| `DPM++ 2M CFG++`、`Euler CFG++`、`Euler a CFG++` | ❌ | Forge 的 "alter" 采样器，不可分段 |

若某个求解器无法被驱动，生成会直接报错并指名道姓，而不是悄悄用错求解器出图。`SPEED` 自身已从基础采样器列表中排除，不会递归。

`Restart` 需要单独提一句：它的自动 `restart_list` 是依据收到的 sigma 切片算出来的，所以在 SPEED 下是**逐段重算**，而不是整条轨迹只算一次。

---

## 推荐起步配置

- **先用默认值**：`transform=dct`、`mode=delta_optimal`、preset `flux`、`scales=0.5, 1.0`、`delta=0.01`。两个尺度只引入一次过渡（一次 CPU 侧谱域扩展），能拿到大部分收益。
- **Flow-matching 模型**（如 Anima，sigma 落在 `[0, 1]`）：这些 preset 就是在 flow/DiT 模型上拟合的，`delta_optimal` 可直接用；想显式控制时，`manual` + `0.85` 是合理的单次过渡。
- **SDXL 类 epsilon 模型**：preset 与模型强相关。若 `flux` 的过渡点偏早或偏晚，先调 `delta`（更小 = 更晚），再调 scales。
- **尺度越多不一定越快**：每多一个尺度就多一次过渡，而每次过渡都有一次 CPU 往返（`.cpu() → numpy DCT/FFT → numpy → .to(device)`），小显存卡上 3 个以上尺度可能把收益吃回去。请在自己的实际分辨率上实测。
- **配合 `UniPC Adv` 时**：选你真正想用的变体（下拉里选的名字才会进 infotext），步数保持适中，并在信任过渡处的亮度/对比度之前先读下面的注意事项。

---

## 诊断信息

- 当基础求解器是通过 Forge 注册表（而非 k-diffusion）解析出来的时候，控制台每次采样会打一行：
  ```text
  [SPEED] base sampler 'UniPC' -> sample_unipc (via forge registry)
  ```
  如果你选了 `UniPC` 这类 Forge-only 求解器却没看到这一行，说明解析没走注册表路径——以控制台为准，不要相信 infotext。
- infotext 记录的是你选择的基础采样器名，只有和上述控制台行一起看才有意义。

---

## 已知注意事项

1. **`UniPC` 的逐段重归一化。** `sample_unipc` 进入时按 `x / sqrt(1 + sigma_0²)` 归一化、退出时按 `x / marginal_alpha(sigma_end)` 再归一化。普通段边界上两者相消（第 *n* 段的退出因子用的正是第 *n+1* 段进入时的 sigma）；但在**过渡点**上，SPEED 是在该段跑完之后才用 `t̃` 覆写 `sigmas[step_idx]`，退出因子用旧 sigma、进入因子用新 sigma，于是留下一份 `sqrt(1 + sigma_old²) / sqrt(1 + t̃²)` 的残差尺度。`_expand_and_align_torch` 会让它接近 1；如果你在段边界看到整体亮度/对比度漂移，这就是第一嫌疑人。flow-matching 调度（σ 在 `[0, 1]`）下这个因子比 SDXL 更小，风险更低。
2. **过渡在 CPU 上执行。** DCT/FFT 扩展与初始截断都走 `numpy` 的 `float32` 路径；高分辨率、多通道时可测量，而且吃不到 GPU 加速。
3. **有状态的求解器。** 需要跨整条轨迹累积历史的求解器，在 SPEED 下每段调用一次，过渡处会重新初始化其预热状态。这是参考实现的设计，但也意味着段边界与"整条轨迹跑一遍"并非逐位一致。
4. **条件张量是缩放而非重算。** `extra_args` 中的 4D/5D 张量会在每一段按当前网格用 `nearest` 插值。
5. **被跳过的过渡是静默的。** 阈值落在最后一步及之后时该过渡被丢弃，图像直接以上一档分辨率继续。
6. **调度器不参与。** 调度器来自采样器条目（如 `karras`），SPEED 不改动它；`SPEED` 自身注册时不带调度器偏好。

---

## 文件

| 路径 | 内容 |
| --- | --- |
| `scripts/speed_sampler_extension.py` | 采样器注册、分段运行器 `sample_speed()`、求解器解析、UI |
| `scripts/speed_utils.py` | 功率谱、delta-optimal/手动调度、DCT/FFT 扩展、截断、式 5/6 数学 |
| `LOCAL_PATCH.md` | 本地补丁说明（原来错在哪、改了什么、如何回滚） |

## 参考与致谢

本 Forge 实现基于：

1. **ComfyUI 实现** — https://github.com/ruwwww/ComfyUI-SPEED（本移植的直接来源）
2. **官方 SPEED 代码库** — https://github.com/howardhx/speed
3. **项目主页 / 论文** — https://howardxiao.ca/speed/ · [PDF](https://howardxiao.ca/speed/paper/paper.pdf) · [arXiv](https://arxiv.org/abs/2605.18736)

Forge 移植最初由 [nnnmouse](https://github.com/nnnmouse/sdforgeneo-SPEED) 完成；UniPC/注册表支持、前端拆分与"失败即报错"的解析逻辑是本副本的本地改动，详见 `LOCAL_PATCH.md`。

## 许可证

MIT — 见 [LICENSE](LICENSE)。

## BibTeX

```bibtex
@article{xiao2026spectral,
  author    = {Xiao, Howard and Chao, Brian and Yariv, Lior and Wetzstein, Gordon},
  title     = {Spectral Progressive Diffusion for Efficient Image and Video Generation},
  year      = {2026},
}
```
