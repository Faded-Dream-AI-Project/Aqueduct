// aq_vk_stub.c — no-op Vulkan backend used when built without Vulkan
// headers (AQ_WITH_VULKAN == 0). Keeps the rest of the code free of #ifdefs.
#include "aq_vk.h"

const char *aq_vk_backend_name(void) { return NULL; }

aq_vk_ctx *aq_vk_init(const char **detail, char *errbuf, size_t errlen) {
    (void)detail;
    if (errbuf && errlen) snprintf(errbuf, errlen,
        "this build has no Vulkan support (vulkan/vulkan.h was not found at "
        "build time; install libvulkan-dev and rebuild)");
    return NULL;
}

void aq_vk_destroy(aq_vk_ctx *vk) { (void)vk; }

aq_device *aq_vk_device_try(const char **detail, char *errbuf, size_t errlen) {
    (void)detail; (void)errbuf; (void)errlen;
    return NULL;
}

void aq_vk_info(const aq_vk_ctx *vk, char *buf, size_t len) {
    (void)vk;
    if (buf && len) snprintf(buf, len, "vulkan: not built");
}
