# sdforgeneo-SPEED

**English** | [中文](README.zh.md)

**SPEED** (Spectral Progressive Diffusion) as a selectable sampler for **Stable Diffusion WebUI Forge Neo**.

Instead of denoising the full latent from the very first step, SPEED starts on a spectrally truncated, much smaller grid and expands the latent back to full resolution in stages. The expensive high-resolution convolutions/attention only run for the later steps, while the early steps — where the image is still mostly noise — run on a fraction of the pixels.

This repository is a Forge Neo port of the official SPEED codebase. On top of the port it carries a small local patch set that makes SPEED drivable by Forge's own sampler registry — most importantly **`UniPC`** and the **`UniPC Adv`** family — and that turns a previously silent wrong-sampler fallback into a hard error. See [What this copy changes](#what-this-copy-changes).

---

## What this copy changes

The upstream port resolves the base solver with a single lookup:

```python
sampler_fn = getattr(k_diffusion.sampling, f"sample_{sampler_name}", None)
if sampler_fn is None:
    sampler_fn = kds.sample_euler          # silent fallback
```

`k_diffusion.sampling` has no `sample_unipc` and never will: Forge registers `UniPC` as a **callable** (`modules/sd_samplers_extra.py::sample_unipc`) in its own sampler table, not as a `sample_*` symbol. Choosing `UniPC` as the SPEED base solver therefore ran **plain Euler** without printing anything, while the PNG infotext still recorded `UniPC`. Any measurement taken that way is worthless.

| Area | Upstream port | This copy |
| --- | --- | --- |
| Base solver discovery | only names found by `dir(k_diffusion.sampling)` | also Forge-registered solvers: `UniPC`, `Restart`, and sampler-extension entries such as `UniPC Adv …` |
| Unknown solver | silently falls back to `sample_euler` | raises `RuntimeError` naming the solver and why it cannot be segmented |
| UI | one collapsed accordion with everything | `SPEED Base Sampler` + `SPEED Manual Sigmas` always visible; the rest in an `Advanced Settings` accordion |
| Console | none | one stderr line when the Forge registry (rather than k-diffusion) drives the segments |
| Verification trail | none | `LOCAL_PATCH.md` documents the patch, its rationale and how to revert |

Resolution order in `_resolve_sampler_fn()`: `k_diffusion.sampling.sample_<name>` → `sd_samplers.find_sampler_config(name)` + `constructor(model).func` → raise. `KDiffusionSampler` stores a callable `funcname` as-is, so the second path hands back exactly the raw `fn(model, x, sigmas, ...)` that SPEED needs to call per segment.

---

## How it works

1. **Transition schedule.** With `delta_optimal` (the default) the transition times come from the model's fitted power spectrum `P(ω) = A·|ω|^-β` and a noise tolerance `δ` (Eq. 9/10 of the paper). With `manual` you supply the sigma thresholds yourself.
2. **Initial truncation.** The incoming latent is DCT-truncated down to the coarsest scale, so no full-resolution work happens in the first segment.
3. **Per-segment solve.** For each pair of adjacent scales the base solver is called on its own sigma slice, with the conditional tensors in `extra_args` (ControlNet hints etc.) interpolated to the current grid size.
4. **Spectral expansion.** At a transition the latent is zero-padded in the DCT/FFT domain up to the next scale, the new high-frequency coefficients are filled with seeded noise, and the state is rescaled by `κ = r / (1 + (r−1)·t)` with the flow-matching time re-aligned to `t̃ = t·κ` (Eq. 5/6), so the next segment starts from a consistent point on the trajectory.
5. **Restore.** WebUI's hijacked `torch` module inside `k_diffusion.sampling` (the `TorchHijack` that forces full-resolution noise shapes) is swapped out for the real `torch` during sampling, then restored in a `finally` block.

---

## Requirements

- **Stable Diffusion WebUI Forge (Neo branch)** — developed and tested against Forge `neo 2.33.1`.
- `torch`, `numpy` and `scipy` with functional `scipy.fft` (`dctn`/`idctn`), all of which a Forge install already provides.
- No changes to any core Forge file; everything lives in `scripts/`.

## Installation

1. Open your Stable Diffusion WebUI Forge interface.
2. Go to **Extensions → Install from URL** and paste (no trailing slash, or use the `.git` URL):
   ```text
   https://github.com/nnnmouse/sdforgeneo-SPEED.git
   ```
3. Restart the WebUI. `SPEED` appears in the **Sampling method** dropdown.

To use this patched copy instead of the upstream repository, clone/copy the folder into `extensions/sdforgeneo-SPEED` directly — the changes described above are local (see `LOCAL_PATCH.md`) and are not in the upstream repository.

---

## Usage

1. Pick **`SPEED`** in the main **Sampling method** dropdown of txt2img/img2img.
2. Two frequently-tuned controls stay visible on the page:
   - **SPEED Base Sampler** — the ODE solver used for every segment.
   - **SPEED Manual Sigmas** — comma-separated transition thresholds, used in `manual` mode only.
3. Open **SPEED (Spectral Progressive Diffusion) Advanced Settings** for the spectral and scheduling options.
4. Generate. All settings are read when a generation starts, so changes apply to the very next run without restarting the WebUI.

Everything is written to the PNG infotext (`SPEED Base Sampler`, `SPEED Transform`, `SPEED Mode`, `SPEED Model Preset`, `SPEED Scales`, `SPEED Delta`, `SPEED Manual Sigmas`, `SPEED Spectrum A`, `SPEED Spectrum Beta`, `SPEED Seed Offset`) and is restored by **PNG Info → Send to txt2img/img2img**.

---

## Settings reference

| Parameter | UI location | Default | Description |
| --- | --- | --- | --- |
| **SPEED Base Sampler** | always visible | `euler` | Solver driving each segment: any k-diffusion solver, plus Forge entries such as `UniPC` / `Restart` and the `UniPC Adv` variants |
| **SPEED Manual Sigmas** | always visible | `0.85` | Comma-separated sigma thresholds, decreasing (e.g. `0.95, 0.85`); only used in `manual` mode. Extra/missing entries are padded/truncated to `len(scales) - 1` |
| **Transform Basis** | Advanced | `dct` | `dct` (paper default, compact energy) or `fft` (padded spectrum) |
| **Transition Mode** | Advanced | `delta_optimal` | `delta_optimal` derives thresholds from the power spectrum; `manual` uses the sigma list |
| **Power-Spectrum Preset** | Advanced | `flux` | `flux`, `wan21`, or `custom` for hand-entered `A`/`β` |
| **Resolution Scales** | Advanced | `0.5, 1.0` | Comma-separated fractions, strictly increasing, ending at `1.0` (auto-appended); e.g. `0.25, 0.5, 1.0` |
| **Delta Threshold** | Advanced | `0.01` | Noise tolerance `δ` in the delta-optimal formula (Eq. 9); smaller = later transitions |
| **Spectrum A (Custom)** | Advanced | `203.615097` | Power-law amplitude; only read when preset is `custom` |
| **Spectrum Beta (Custom)** | Advanced | `1.915461` | Power-law exponent; only read when preset is `custom` |
| **Transition Noise Seed Offset** | Advanced | `0` | Offset added to the generation seed for the expansion noise (`seed + (segment+1)·10000` per transition) |

Notes:

- If `Resolution Scales` has fewer than two entries, or the computed transition would fall on or past the last sigma, SPEED silently runs the base solver once at full resolution — i.e. it degrades to that solver rather than failing.
- Transition noise is derived from the generation seed, so a fixed seed plus a fixed config is reproducible.

---

## Sampler compatibility

SPEED can only drive a solver that exposes a raw `fn(model, x, sigmas, extra_args=, callback=, disable=)` — it has to call it once per segment.

| Base sampler | Works | How it is resolved |
| --- | --- | --- |
| k-diffusion solvers: `euler`, `euler_ancestral`, `heun`, `lms`, `dpm_2`, `dpmpp_2m`, `dpmpp_2m_sde`, `dpmpp_2s_ancestral`, `dpmpp_3m_sde`, `dpmpp_sde`, `er_sde`, `res_multistep`, `lcm`, `Kohaku_LoNyu_Yog`, CFG++ variants, … | ✅ | `k_diffusion.sampling` |
| `UniPC`, `Restart` | ✅ | Forge sampler registry (`sample_unipc`, `restart_sampler`) |
| `UniPC Adv`, `UniPC Adv bh1`, `UniPC Adv bh2`, `UniPC Adv vary` | ✅ | Forge sampler registry (extension `add_sampler`) |
| `DDIM`, `PLMS` | ❌ | timestep-based, not `KDiffusionSampler` |
| `DPM++ 2M CFG++`, `Euler CFG++`, `Euler a CFG++` | ❌ | Forge "alter" samplers, not segmentable |

If a solver cannot be driven, the generation fails with an explicit message instead of producing images with the wrong solver. `SPEED` itself is excluded from the base-sampler list, so there is no recursion.

`Restart` deserves a note: its automatic `restart_list` is computed from the sigma slice it receives, so with SPEED it is recomputed per segment rather than once for the whole trajectory.

---

## Recommended starting points

- **Defaults first**: `transform=dct`, `mode=delta_optimal`, preset `flux`, `scales=0.5, 1.0`, `delta=0.01`. Two scales capture most of the saving with one transition (one CPU-side spectral expansion).
- **Flow-matching models** (e.g. Anima, where sigmas live in `[0, 1]`): the presets were fitted on flow/DiT models, so `delta_optimal` works; if you prefer explicit control, `manual` with `0.85` is a reasonable single transition.
- **SDXL-style epsilon models**: presets are model-specific. If `flux` puts the transition too early or too late, tune `delta` first (smaller = later), then the scales.
- **More scales ≠ faster**: each extra scale adds a transition, and each transition costs a CPU round-trip (`.cpu() → numpy DCT/FFT → numpy → .to(device)`), so 3+ scales can eat the gain on a small GPU. Measure at your real resolution.
- **With `UniPC Adv`**: pick the variant you actually want (the name in the dropdown is what lands in the infotext), keep steps moderate, and read the caveat below before trusting brightness/contrast across the boundary.

---

## Diagnostics

- When the Forge registry (not k-diffusion) resolves the base solver, the console prints one line per sampling call:
  ```text
  [SPEED] base sampler 'UniPC' -> sample_unipc (via forge registry)
  ```
  If you do not see this line and you selected a Forge-only solver such as `UniPC`, the sampler resolution did not take the registry path — check the console, do not trust the infotext.
- The infotext records the base sampler name you selected, which is only meaningful together with that console line.

---

## Known caveats

1. **Per-segment renormalisation with `UniPC`.** `sample_unipc` normalises the state on entry (`x / sqrt(1 + sigma_0²)`) and on exit (`x / marginal_alpha(sigma_end)`). Across a normal boundary those cancel, because segment *n*'s exit factor uses the sigma segment *n+1* enters with. At a *transition* SPEED patches `sigmas[step_idx]` with `t̃` after the segment has finished, so the pair no longer matches exactly; the residual scale factor is `sqrt(1 + sigma_old²) / sqrt(1 + t̃²)`, which `_expand_and_align_torch` keeps close to 1. If you see global brightness/contrast drift exactly at the segment boundary, this is the first suspect. It is smaller for flow-matching schedulers (σ in `[0, 1]`) than for SDXL.
2. **Transitions run on the CPU.** The DCT/FFT expansion and the initial truncation go through `numpy` in `float32`; at high resolution with many channels this is measurable, and it does not benefit from GPU acceleration.
3. **Stateful solvers.** Solvers that carry history across the whole trajectory are called once per segment, so their warm-up state is re-initialised at each transition. That is by design in the reference implementation, but it does mean segment boundaries are not bit-identical to a full-trajectory run.
4. **Conditioning is resized, not recomputed.** 4D/5D tensors inside `extra_args` are resized to the current grid with `nearest` interpolation at every segment.
5. **Skipped transitions are silent.** If a threshold lands on/past the last step, that transition is dropped and the image simply continues at the previous resolution.
6. **Sampler schedules.** The scheduler comes from the sampler entry (e.g. `karras`) and is not modified by SPEED; `SPEED` itself registers with no scheduler preference.

---

## Files

| Path | Content |
| --- | --- |
| `scripts/speed_sampler_extension.py` | sampler registration, the segmented `sample_speed()` runner, solver resolution, UI |
| `scripts/speed_utils.py` | power spectrum, delta-optimal/manual schedules, DCT/FFT expansion, truncation, Eq. 5/6 math |
| `LOCAL_PATCH.md` | the local-forge patch explained (what was wrong, what changed, how to revert) |

## References & credits

This Forge implementation is adapted from:

1. **ComfyUI implementation** — https://github.com/ruwwww/ComfyUI-SPEED (direct port source)
2. **Official SPEED codebase** — https://github.com/howardhx/speed
3. **Project page / paper** — https://howardxiao.ca/speed/ · [PDF](https://howardxiao.ca/speed/paper/paper.pdf) · [arXiv](https://arxiv.org/abs/2605.18736)

Original port to Forge by [nnnmouse](https://github.com/nnnmouse/sdforgeneo-SPEED); the UniPC/registry support, the UI split and the fail-loud resolution are local changes documented in `LOCAL_PATCH.md`.

## License

MIT — see [LICENSE](LICENSE).

## BibTeX

```bibtex
@article{xiao2026spectral,
  author    = {Xiao, Howard and Chao, Brian and Yariv, Lior and Wetzstein, Gordon},
  title     = {Spectral Progressive Diffusion for Efficient Image and Video Generation},
  year      = {2026},
}
```
