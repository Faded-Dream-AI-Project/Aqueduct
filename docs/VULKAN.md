# Vulkan compute backend

## Design

- **Runtime-loaded**: `libvulkan.so.1` is `dlopen`ed on demand. Machines
  without Vulkan simply never touch the code path (CPU device is the default).
- **Opt-in**: `--device vulkan` or `AQUEDUCT_DEVICE=vulkan` activates it;
  broken drivers can't take the CPU path down.
- **Embedded shaders**: SPIR-V binaries live in `src/aq_vk_spv.h`
  (regenerate with `make shaders`, needs glslangValidator). Users need no
  shader compiler.
- **vulkan1.0 target**: maximum driver compatibility.

## Shaders

| shader | work | notes |
| --- | --- | --- |
| `matmul.comp` | 8×8 tiled matmul | shared-memory staging, K-unrolled; specialization constant for `Bᵀ` |
| `elementwise.comp` | scale/add/mul/gelu/silu/silu·gate/sigmoid | 64-wide |
| `softmax.comp` | row softmax | two-pass block reduction, optional pre-scale |

## Op coverage (v0.1)

`matmul_f32` (both transpose variants) and `scale_f32` dispatch to Vulkan;
all other ops run the CPU kernels through the same `aq_device_ops` vtable.
Since matmul is ~90% of transformer FLOPs, this routes most compute to the
GPU while keeping the long tail of small ops on cheap CPU paths.

## Buffers

Three grow-on-demand host-visible staging buffers (a, b, out) with
`vkMapMemory`; each dispatch copies in, records, submits, waits, copies out.
Device-local pipelining is future work (v0.2 plan: persistent buffers +
async submit with fences per step).

## Device selection

discrete > integrated > CPU (llvmpipe). `AQUEDUCT_VK_ANY=1` accepts any
device (useful for software rasterizers in CI).

## Driver notes (v0.2 field report)

- Device-level procs MUST be fetched via `vkGetDeviceProcAddr` — Mesa's
  validating loader aborts when `vkGetInstanceProcAddr` receives a `VkDevice`,
  and returning NULL-instance for anything but `vkCreateInstance` is rejected
  by newer loaders.
- Host-visible, non-coherent memory types exist in the wild: flush after
  copy-in and invalidate before copy-out, unconditionally.
- Reusing one command buffer across submits via `vkResetCommandBuffer`, and
  resetting descriptor pools between fence-wait and queue-idle, both caused
  in-driver corruption/crashes on llvmpipe; per-dispatch allocation of both
  is cheap and safe.
- **llvmpipe (software Vulkan) is not a supported compute target**: the
  matmul shader is exact in isolated single-dispatch programs, but driven
  from a full training loop the driver computes wrong edge-tile values and
  crashes inside fence/descriptor calls. The test suite skips correctness
  checks on CPU-type Vulkan devices; run on real GPUs.
