# Aqueduct

**Train, fine-tune, and RL models on hardware that was never meant for them.**
Aqueduct streams weights, gradients, and optimizer state **layer by layer**
through a small memory budget (4 GB or less). Pure C99. Vulkan compute.
**No CUDA, no ROCm, no vendor lock-in.**

```
aqueduct train --corpus data.txt --out model.aqt --vocab 512 --budget 4G
aqueduct finetune --model model.aqt --data sft.tsv --lora-rank 8
aqueduct rl --model model.aqt --steps 50
aqueduct generate --model model.aqt --prompt "the aqueduct" --tokens 64
```

## What's inside

| Layer | Files | What it does |
| --- | --- | --- |
| Foundation | `src/aq_core.[ch]` | budget-accounted allocator (canaries, poison, live/peak tracking), logging, mmap, CRC-64, xoshiro RNG, string builder |
| Tensors | `src/aq_tensor.[ch]` | dense f32 tensors, views, strided ops, pthread pool, blocked CPU kernels |
| Autograd | `src/aq_autograd.[ch]` | tape-based reverse-mode autodiff; per-node saved activations; stream-aware backward callback |
| Model | `src/aq_model.[ch]` | GPT pre-norm transformer: RoPE, GQA, SwiGLU/GELU, tied embeddings; AdamW/Adam/SGD with warmup+cosine |
| **Streaming** | `src/aq_stream.[ch]` | **the layer pump**: deload/load layer weights through spill files, activation spilling, budget watcher, RESIDENT/STREAM/ACTCHAIN modes |
| Format | `src/aq_format.[ch]` | `.aqt` container: 64B header, JSON metadata, 80B tensor directory, CRC-64 per tensor, f32/f16/q8_0 quantization, mmap zero-copy reads |
| Tokenizer | `src/aq_tokenizer.[ch]` | byte-level BPE trainer/encoder/decoder, stored inside the `.aqt` |
| Training | `src/aq_train.[ch]` | pretraining, SFT with prompt-loss masking, LoRA adapters, REINFORCE with group-relative advantage (GRPO-style), sampling generation |
| Vulkan | `src/aq_vk.c`, `src/shaders/*.comp` | dlopen'd Vulkan 1.0 backend, SPIR-V tiled matmul + elementwise + softmax shaders (embedded, no glslang needed to build) |

## The layer pump (why this exists)

A training step normally holds **4× model size** in RAM (weights + grads +
Adam m/v) **plus activations**. Aqueduct's stream engine treats each
transformer block as a movable unit:

1. **Forward** — load layer *i*, spill its input activation, run it, **free
   its weights**; move to *i+1*.
2. **Backward** — walk the tape in reverse; **reload layer *i*** just before
   its nodes execute, deload when done (ACTCHAIN mode).
3. **Optimizer** — per-layer grads+moments stream from spill files.

Peak RAM ≈ one layer's training state + spilled activation edges, not the
whole model. Verified: STREAM-mode gradients are **bit-identical** to
RESIDENT-mode (see `tests/test_stream.c`).

Modes (auto-selected from `--budget`):
- `RESIDENT` — everything in RAM (fastest).
- `STREAM` — layer-by-layer weights, spilled activations.
- `ACTCHAIN` — also recompute/spill activation chains for ultra-low budgets.

## Build

```
make            # CPU-only if no Vulkan headers; Vulkan if libvulkan-dev present
make test       # unit + integration tests
make shaders    # regenerate SPIR-V (needs glslangValidator)
```

No dependencies beyond libc/pthreads/dl. Vulkan is optional at build time
**and** runtime (dlopen'd; `--device vulkan` opts in).

## The `.aqt` format

Single self-contained file: model + tokenizer + metadata.

```
[64B header]  "AQUEDUCT" magic, version, counts, CRCs
[JSON metadata] arch, dims, tokenizer info
[tensor directory] 80B entries: name, qtype, shape, offset, nbytes, CRC-64
[tensor data] f32 | f16 | q8_0 (32-value blocks, f16 scale)
```

`aqueduct inspect --model m.aqt` prints the full table with CRC status;
`aqueduct quantize --type q8_0` rewrites at ~27% of f32 size.

## Tests (all green)

- `test_autograd` — numeric gradient checks (matmul+CE, LN, GELU, SiLU-gate, f16)
- `test_model` — full-block gradient checks vs finite differences, `.aqt`
  round-trip parity, training convergence (3.43 → 0.05)
- `test_stream` — STREAM vs RESIDENT gradient **equality (0 diff)**, streamed
  training convergence, load/deload counters
- `test_tokenizer` — BPE training, round-trip, `.aqt` storage survival

## Status (v0.2)

Done since v0.1, all verified by tests:
- **ACTCHAIN completes**: optimizer moments (Adam m/v) and gradients now
  spill per layer and reload per layer; peak memory stays at ~one layer of
  training state end-to-end (see `tests/test_stream.c`).
- **Fixed save-time heap-use-after-free**: `aq_gpt_save` reloads deloaded
  layers first (found by ASan).
- **Fixed optimizer param ordering**: params are collected in true module
  order (DFS); the previous stack-based order broke the streamed per-layer
  optimizer ranges.
- **Fixed tokenizer heap overflow**: `--vocab < 257` corrupted memory;
  now rejected with a clear error.
- **RL is verifiable**: prompt-aware reward API, group-accumulated updates,
  greedy evaluation metric; `tests/test_rl.c` shows greedy reward rising
  0.00 -> 0.25 (chance 0.06) on a successor-mapping task.
- **Vulkan fixes**: missing `&dci` in vkCreateDevice (the v0.1 segfault),
  spec-compliant two-stage proc resolution (NULL-instance for globals,
  `vkGetDeviceProcAddr` for device procs), coherent-memory
  flush/invalidate, per-dispatch command buffers and fences, NULL-source
  memcpy guard, barrier-uniform edge tiles in matmul.comp.
- Vulkan `matmul_at_b` now routes to the verified CPU kernel (v0.1 shipped
  an empty function — silently wrong gradients); a dedicated
  `matmul_atb.comp` shader is embedded for real GPUs once validated there.

Known gaps: **software Vulkan (llvmpipe) is not a supported compute
target** — isolated single-dispatch programs are exact, but the full
dispatch path hits in-driver corruption (crash sites move between
fence/descriptor calls; core-dump backtraces point inside
`libvulkan_lvp.so`). Real GPUs are the target; the test suite skips
correctness on CPU-type Vulkan devices with a clear message.

## License

MIT (see LICENSE).
