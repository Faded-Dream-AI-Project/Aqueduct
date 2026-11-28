// aq_vk.h — optional Vulkan compute backend (dlopen'd at runtime).
// Compiled out entirely when AQ_WITH_VULKAN == 0. The backend multiplexes a
// small ring of staging buffers and dispatches tiled matmul / elementwise
// SPIR-V compute shaders; tensors stay host-visible so layer streaming can
// move them between RAM and VRAM transparently.
#ifndef AQ_VK_H
#define AQ_VK_H

#include "aq_core.h"
#include "aq_tensor.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct aq_vk_ctx aq_vk_ctx;

// Create a Vulkan compute device. Returns NULL on failure with a human-
// readable reason in errbuf ("no Vulkan loader", "no device", ...).
// Prefer discrete > integrated > CPU (llvmpipe) unless AQUEDUCT_VK_ANY=1
// forces acceptance of any device (needed for software rasterizers... which
// we actually want for CI/boxes without GPUs).
aq_vk_ctx *aq_vk_init(const char **detail, char *errbuf, size_t errlen);
void       aq_vk_destroy(aq_vk_ctx *vk);

// Wrap in an aq_device.
aq_device *aq_vk_device_try(const char **detail, char *errbuf, size_t errlen);

// Human-readable info for logging / `aqueduct devices`.
void aq_vk_info(const aq_vk_ctx *vk, char *buf, size_t len);

// Returns non-NULL name if Vulkan compiled in, else NULL.
const char *aq_vk_backend_name(void);

#ifdef __cplusplus
}
#endif
#endif // AQ_VK_H
