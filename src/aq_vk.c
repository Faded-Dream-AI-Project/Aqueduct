// aq_vk.c — Vulkan compute backend, loaded at runtime with dlopen.
// The loader functions are resolved dynamically, so the same binary runs on
// machines with no Vulkan at all (CPU-only fallback is aq_vk_stub.c when
// built without headers; when built with headers but no driver present,
// aq_vk_init fails cleanly and the CPU device is used).
#if AQ_WITH_VULKAN
#define _GNU_SOURCE
#include "aq_vk.h"
#include "aq_vk_spv.h"
#include <vulkan/vulkan.h>
#include <dlfcn.h>
#include <pthread.h>

#define VK_API_VERSION_1_0_MAKE 0  // we pass 0 (VK_MAKE_VERSION(0,0,0)) and let the loader pick
#define AQ_VK_MAX_BUF 8

typedef void (*aq_voidfn)(void);
// ---- dynamically resolved loader entry points ----
#define AQVK_PROCS(X)                                                         \
    X(PFN_vkGetInstanceProcAddr, vkGetInstanceProcAddr)                       \
    X(PFN_vkCreateInstance, vkCreateInstance)                                 \
    X(PFN_vkEnumeratePhysicalDevices, vkEnumeratePhysicalDevices)             \
    X(PFN_vkGetPhysicalDeviceProperties, vkGetPhysicalDeviceProperties)       \
    X(PFN_vkGetPhysicalDeviceMemoryProperties, vkGetPhysicalDeviceMemoryProperties) \
    X(PFN_vkGetPhysicalDeviceQueueFamilyProperties, vkGetPhysicalDeviceQueueFamilyProperties) \
    X(PFN_vkCreateDevice, vkCreateDevice)                                     \
    X(PFN_vkDestroyDevice, vkDestroyDevice)                                   \
    X(PFN_vkDestroyInstance, vkDestroyInstance)                               \
    X(PFN_vkCreateShaderModule, vkCreateShaderModule)                         \
    X(PFN_vkDestroyShaderModule, vkDestroyShaderModule)                       \
    X(PFN_vkCreateBuffer, vkCreateBuffer)                                     \
    X(PFN_vkDestroyBuffer, vkDestroyBuffer)                                   \
    X(PFN_vkAllocateMemory, vkAllocateMemory)                                 \
    X(PFN_vkFreeMemory, vkFreeMemory)                                         \
    X(PFN_vkMapMemory, vkMapMemory)                                           \
    X(PFN_vkUnmapMemory, vkUnmapMemory)                                       \
    X(PFN_vkBindBufferMemory, vkBindBufferMemory)                             \
    X(PFN_vkCreateDescriptorSetLayout, vkCreateDescriptorSetLayout)           \
    X(PFN_vkDestroyDescriptorSetLayout, vkDestroyDescriptorSetLayout)         \
    X(PFN_vkCreatePipelineLayout, vkCreatePipelineLayout)                     \
    X(PFN_vkDestroyPipelineLayout, vkDestroyPipelineLayout)                   \
    X(PFN_vkCreateComputePipelines, vkCreateComputePipelines)                 \
    X(PFN_vkDestroyPipeline, vkDestroyPipeline)                               \
    X(PFN_vkCreateDescriptorPool, vkCreateDescriptorPool)                     \
    X(PFN_vkDestroyDescriptorPool, vkDestroyDescriptorPool)                   \
    X(PFN_vkAllocateDescriptorSets, vkAllocateDescriptorSets)                 \
    X(PFN_vkUpdateDescriptorSets, vkUpdateDescriptorSets)                     \
    X(PFN_vkCreateCommandPool, vkCreateCommandPool)                           \
    X(PFN_vkDestroyCommandPool, vkDestroyCommandPool)                         \
    X(PFN_vkAllocateCommandBuffers, vkAllocateCommandBuffers)                 \
    X(PFN_vkResetCommandBuffer, vkResetCommandBuffer)                         \
    X(PFN_vkBeginCommandBuffer, vkBeginCommandBuffer)                         \
    X(PFN_vkEndCommandBuffer, vkEndCommandBuffer)                             \
    X(PFN_vkQueueSubmit, vkQueueSubmit)                                       \
    X(PFN_vkQueueWaitIdle, vkQueueWaitIdle)                                   \
    X(PFN_vkCmdBindPipeline, vkCmdBindPipeline)                               \
    X(PFN_vkCmdPushConstants, vkCmdPushConstants)                             \
    X(PFN_vkCmdBindDescriptorSets, vkCmdBindDescriptorSets)                   \
    X(PFN_vkCmdDispatch, vkCmdDispatch)                                       \
    X(PFN_vkCreateFence, vkCreateFence)                                       \
    X(PFN_vkDestroyFence, vkDestroyFence)                                     \
    X(PFN_vkWaitForFences, vkWaitForFences)                                   \
    X(PFN_vkResetFences, vkResetFences)                                       \
    X(PFN_vkGetBufferMemoryRequirements, vkGetBufferMemoryRequirements)  \
  X(PFN_vkResetDescriptorPool, vkResetDescriptorPool) \
  X(PFN_vkGetDeviceQueue, vkGetDeviceQueue) \
  X(PFN_vkDeviceWaitIdle, vkDeviceWaitIdle)

// Device-level subset (dispatchable via VkDevice; everything that takes the
// VkDevice as first argument).
#define AQVK_DEVICE_PROCS(X)                                                  \
    X(PFN_vkDestroyDevice, vkDestroyDevice)                                   \
    X(PFN_vkCreateShaderModule, vkCreateShaderModule)                         \
    X(PFN_vkDestroyShaderModule, vkDestroyShaderModule)                       \
    X(PFN_vkCreateBuffer, vkCreateBuffer)                                     \
    X(PFN_vkDestroyBuffer, vkDestroyBuffer)                                   \
    X(PFN_vkAllocateMemory, vkAllocateMemory)                                 \
    X(PFN_vkFreeMemory, vkFreeMemory)                                         \
    X(PFN_vkMapMemory, vkMapMemory)                                           \
    X(PFN_vkUnmapMemory, vkUnmapMemory)                                       \
    X(PFN_vkBindBufferMemory, vkBindBufferMemory)                             \
    X(PFN_vkCreateDescriptorSetLayout, vkCreateDescriptorSetLayout)           \
    X(PFN_vkDestroyDescriptorSetLayout, vkDestroyDescriptorSetLayout)         \
    X(PFN_vkCreatePipelineLayout, vkCreatePipelineLayout)                     \
    X(PFN_vkDestroyPipelineLayout, vkDestroyPipelineLayout)                   \
    X(PFN_vkCreateComputePipelines, vkCreateComputePipelines)                 \
    X(PFN_vkDestroyPipeline, vkDestroyPipeline)                               \
    X(PFN_vkCreateDescriptorPool, vkCreateDescriptorPool)                     \
    X(PFN_vkDestroyDescriptorPool, vkDestroyDescriptorPool)                   \
    X(PFN_vkAllocateDescriptorSets, vkAllocateDescriptorSets)                 \
    X(PFN_vkUpdateDescriptorSets, vkUpdateDescriptorSets)                     \
    X(PFN_vkCreateCommandPool, vkCreateCommandPool)                           \
    X(PFN_vkDestroyCommandPool, vkDestroyCommandPool)                         \
    X(PFN_vkAllocateCommandBuffers, vkAllocateCommandBuffers)                 \
    X(PFN_vkResetCommandBuffer, vkResetCommandBuffer)                         \
    X(PFN_vkBeginCommandBuffer, vkBeginCommandBuffer)                         \
    X(PFN_vkEndCommandBuffer, vkEndCommandBuffer)                             \
    X(PFN_vkQueueSubmit, vkQueueSubmit)                                       \
    X(PFN_vkQueueWaitIdle, vkQueueWaitIdle)                                   \
    X(PFN_vkCmdBindPipeline, vkCmdBindPipeline)                               \
    X(PFN_vkCmdPushConstants, vkCmdPushConstants)                             \
    X(PFN_vkCmdBindDescriptorSets, vkCmdBindDescriptorSets)                   \
    X(PFN_vkCmdDispatch, vkCmdDispatch)                                       \
    X(PFN_vkCreateFence, vkCreateFence)                                       \
    X(PFN_vkDestroyFence, vkDestroyFence)                                     \
    X(PFN_vkWaitForFences, vkWaitForFences)                                   \
    X(PFN_vkResetFences, vkResetFences)                                       \
    X(PFN_vkGetBufferMemoryRequirements, vkGetBufferMemoryRequirements)       \
    X(PFN_vkResetDescriptorPool, vkResetDescriptorPool)                       \
    X(PFN_vkGetDeviceQueue, vkGetDeviceQueue)                                 \
    X(PFN_vkDeviceWaitIdle, vkDeviceWaitIdle)                                 \
    X(PFN_vkFlushMappedMemoryRanges, vkFlushMappedMemoryRanges)               \
    X(PFN_vkInvalidateMappedMemoryRanges, vkInvalidateMappedMemoryRanges)

// One static pointer per proc: declared once here (the device table is the
// superset; instance-only procs are declared from the full table too).
#define X(type, name) static type q_##name;
AQVK_PROCS(X)
AQVK_DEVICE_PROCS(X)
#undef X

static int make_pipeline(aq_vk_ctx *vk, const uint32_t *spv, int len,
                         int transpose_b, VkPipeline *out);

struct aq_vk_ctx {
    VkInstance inst;
    VkPhysicalDevice pdev;
    VkDevice dev;
    VkQueue queue;
    uint32_t qfam;
    VkCommandPool cmdpool;
    VkCommandBuffer cmdbuf;
    VkFence fence;
    VkDescriptorPool dpool;
    VkDescriptorSetLayout dsl;
    VkPipelineLayout pl_matmul, pl_elem, pl_softmax;
    VkPipeline pipe_matmul, pipe_matmul_tb, pipe_elem, pipe_softmax;
    // staging ring: host-visible buffers
    struct {
        VkBuffer buf;
        VkDeviceMemory mem;
        void *mapped;
        size_t cap;
    } bufs[AQ_VK_MAX_BUF];
    int n_bufs;
    char devname[256];
    int devtype;
    uint64_t dispatched, bytes_moved;
};

// ---------------------------------------------------------- loader plumbing
const char *aq_vk_backend_name(void) { return "vulkan"; }

// ------------------------------------------------------------- device init
aq_vk_ctx *aq_vk_init(const char **detail, char *errbuf, size_t errlen) {
    const char *reason = NULL;
    void *so = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!so) so = dlopen("libvulkan.so", RTLD_NOW | RTLD_LOCAL);
    if (!so) {
        if (errbuf) snprintf(errbuf, errlen, "Vulkan loader not found (libvulkan.so.1)");
        return NULL;
    }
    PFN_vkGetInstanceProcAddr gipa =
        (PFN_vkGetInstanceProcAddr)dlsym(so, "vkGetInstanceProcAddr");
    if (!gipa) {
        if (errbuf) snprintf(errbuf, errlen, "vkGetInstanceProcAddr missing in loader");
        return NULL;
    }
    // Per the Vulkan spec, only global-level commands may be fetched with a
    // NULL instance; modern loaders validate this. Fetch vkCreateInstance
    // alone here, everything else after the instance exists.
    q_vkCreateInstance = (PFN_vkCreateInstance)(aq_voidfn)gipa(NULL, "vkCreateInstance");
    if (!q_vkCreateInstance) {
        if (errbuf) snprintf(errbuf, errlen, "loader export table empty");
        return NULL;
    }

    VkApplicationInfo app = {0};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "aqueduct";
    app.apiVersion = VK_MAKE_VERSION(1, 0, 0);
    VkInstanceCreateInfo ci = {0};
    ci.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ci.pApplicationInfo = &app;
    VkInstance inst;
    if (q_vkCreateInstance(&ci, (const VkAllocationCallbacks*)0, &inst) != VK_SUCCESS) {
        if (errbuf) snprintf(errbuf, errlen, "vkCreateInstance failed (no ICD? set VK_ICD_FILENAMES)");
        return NULL;
    }
    // re-resolve instance-level procs
#define X(type, name) q_##name = (type)(aq_voidfn)gipa(inst, #name);
    AQVK_PROCS(X)
#undef X

    uint32_t ndev = 0;
    q_vkEnumeratePhysicalDevices(inst, &ndev, NULL);
    if (!ndev) {
        q_vkDestroyInstance(inst, NULL);
        if (errbuf) snprintf(errbuf, errlen, "no Vulkan devices (install mesa-vulkan-drivers / GPU driver)");
        return NULL;
    }
    VkPhysicalDevice *devs = (VkPhysicalDevice *)aq_alloc(ndev, sizeof(VkPhysicalDevice));
    q_vkEnumeratePhysicalDevices(inst, &ndev, devs);
    // pick: discrete > integrated > cpu (unless AQUEDUCT_VK_ANY)
    int any = getenv("AQUEDUCT_VK_ANY") && atoi(getenv("AQUEDUCT_VK_ANY"));
    int pick = -1;
    for (int pass = any ? 2 : 0; pass < 3; pass++) {
        for (uint32_t i = 0; i < ndev; i++) {
            VkPhysicalDeviceProperties p;
            q_vkGetPhysicalDeviceProperties(devs[i], &p);
            int t = (int)p.deviceType;
            // 2 = discrete, 1 = integrated, 4 = cpu (llvmpipe)
            if ((pass == 0 && t == 2) || (pass == 1 && t == 1) ||
                (pass == 2 && (t == 4 || t == 3 || t == 2 || t == 1))) {
                pick = (int)i;
                break;
            }
        }
        if (pick >= 0) break;
    }
    if (pick < 0) pick = 0;
    VkPhysicalDevice pdev = devs[pick];
    VkPhysicalDeviceProperties props;
    q_vkGetPhysicalDeviceProperties(pdev, &props);
    aq_free(devs);

    // compute queue family
    uint32_t nfam = 0;
    q_vkGetPhysicalDeviceQueueFamilyProperties(pdev, &nfam, NULL);
    VkQueueFamilyProperties *fams = (VkQueueFamilyProperties *)aq_alloc(nfam ? nfam : 1,
                                                      sizeof(VkQueueFamilyProperties));
    q_vkGetPhysicalDeviceQueueFamilyProperties(pdev, &nfam, fams);
    uint32_t qfam = 0;
    for (uint32_t i = 0; i < nfam; i++)
        if (fams[i].queueFlags & 1 /* COMPUTE */) { qfam = i; break; }
    aq_free(fams);

    float prio = 1.f;
    VkDeviceQueueCreateInfo qci = {0};
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = qfam;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;
    VkDeviceCreateInfo dci = {0};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    VkDevice dev;
    if (q_vkCreateDevice(pdev, &dci, (const VkAllocationCallbacks*)0, &dev) != VK_SUCCESS) {
        q_vkDestroyInstance(inst, NULL);
        if (errbuf) snprintf(errbuf, errlen, "vkCreateDevice failed");
        return NULL;
    }
    // Device-level procs come from vkGetDeviceProcAddr (fetched from the
    // loader itself, not via gipa: Mesa's loader validates gipa's instance
    // parameter and aborts when handed a VkDevice). Instance-level entries
    // (physical-device queries) keep their stage-2 pointers.
    PFN_vkGetDeviceProcAddr gdpa =
        (PFN_vkGetDeviceProcAddr)(aq_voidfn)dlsym(so, "vkGetDeviceProcAddr");
    if (!gdpa)
        gdpa = (PFN_vkGetDeviceProcAddr)(aq_voidfn)gipa(inst, "vkGetDeviceProcAddr");
    if (!gdpa) {
        q_vkDestroyDevice(dev, NULL);
        q_vkDestroyInstance(inst, NULL);
        if (errbuf) snprintf(errbuf, errlen, "vkGetDeviceProcAddr unavailable");
        return NULL;
    }
#define X(type, name) q_##name = (type)(aq_voidfn)gdpa(dev, #name);
    AQVK_DEVICE_PROCS(X)
#undef X

    aq_vk_ctx *vk = (aq_vk_ctx *)aq_alloc(1, sizeof *vk);
    memset(vk, 0, sizeof *vk);
    vk->inst = inst; vk->pdev = pdev; vk->dev = dev; vk->qfam = qfam;
    q_vkGetDeviceQueue(dev, qfam, 0, &vk->queue);
    snprintf(vk->devname, sizeof vk->devname, "%s", props.deviceName);
    vk->devtype = (int)props.deviceType;

    // command pool + buffer + fence
    VkCommandPoolCreateInfo cpi = {0};
    cpi.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpi.queueFamilyIndex = qfam;
    cpi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    if (q_vkCreateCommandPool(dev, &cpi, NULL, &vk->cmdpool) != VK_SUCCESS) goto fail;
    VkCommandBufferAllocateInfo cai = {0};
    cai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cai.commandPool = vk->cmdpool;
    cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cai.commandBufferCount = 1;
    if (q_vkAllocateCommandBuffers(dev, &cai, &vk->cmdbuf) != VK_SUCCESS) goto fail;
    VkFenceCreateInfo fci = {0};
    fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    if (q_vkCreateFence(dev, &fci, NULL, &vk->fence) != VK_SUCCESS) goto fail;

    // descriptor set layout: 3 storage buffers
    VkDescriptorSetLayoutBinding bindings[3] = {0};
    for (int i = 0; i < 3; i++) {
        bindings[i].binding = (uint32_t)i;
        bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dli = {0};
    dli.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dli.bindingCount = 3;
    dli.pBindings = bindings;
    if (q_vkCreateDescriptorSetLayout(dev, &dli, NULL, &vk->dsl) != VK_SUCCESS) goto fail;

    // push constant ranges: 16 bytes matmul / 16 bytes elementwise / 16 softmax
    VkPushConstantRange pcr = {0};
    pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pcr.offset = 0;
    pcr.size = 16;
    VkPipelineLayoutCreateInfo pli = {0};
    pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pli.setLayoutCount = 1;
    pli.pSetLayouts = &vk->dsl;
    pli.pushConstantRangeCount = 1;
    pli.pPushConstantRanges = &pcr;
    q_vkCreatePipelineLayout(dev, &pli, NULL, &vk->pl_matmul);
    q_vkCreatePipelineLayout(dev, &pli, NULL, &vk->pl_elem);
    q_vkCreatePipelineLayout(dev, &pli, NULL, &vk->pl_softmax);

    // descriptor pool
    VkDescriptorPoolSize dps = {0};
    dps.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    dps.descriptorCount = 64;
    VkDescriptorPoolCreateInfo dpi = {0};
    dpi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpi.maxSets = 64;
    dpi.poolSizeCount = 1;
    dpi.pPoolSizes = &dps;
    if (q_vkCreateDescriptorPool(dev, &dpi, NULL, &vk->dpool) != VK_SUCCESS) goto fail;

    // pipelines from embedded SPIR-V
    if (make_pipeline(vk, aq_spv_matmul, AQ_SPV_MATMUL_LEN, 0, &vk->pipe_matmul) ||
        make_pipeline(vk, aq_spv_matmul, AQ_SPV_MATMUL_LEN, 1, &vk->pipe_matmul_tb) ||
        make_pipeline(vk, aq_spv_elementwise, AQ_SPV_ELEMENTWISE_LEN, 0, &vk->pipe_elem) ||
        make_pipeline(vk, aq_spv_softmax, AQ_SPV_SOFTMAX_LEN, 0, &vk->pipe_softmax))
        goto fail;

    AQ_INFO("vulkan: device '%s' (type %d) ready — compute queue %u", vk->devname, vk->devtype, qfam);
    (void)reason; (void)detail;
    return vk;
fail:
    if (errbuf) snprintf(errbuf, errlen, "vulkan init failed mid-way");
    aq_vk_destroy(vk);
    return NULL;
}

static int make_pipeline(aq_vk_ctx *vk, const uint32_t *spv, int len,
                         int transpose_b, VkPipeline *out) {
    VkShaderModuleCreateInfo smi = {0};
    smi.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smi.codeSize = (size_t)len * 4;
    smi.pCode = spv;
    VkShaderModule mod;
    if (q_vkCreateShaderModule(vk->dev, &smi, NULL, &mod) != VK_SUCCESS) return -1;
    VkSpecializationMapEntry map = {0};
    map.constantID = 0;
    map.offset = 0;
    map.size = 4;
    int spec = transpose_b;
    VkSpecializationInfo sinfo = {0};
    sinfo.mapEntryCount = 1;
    sinfo.pMapEntries = &map;
    sinfo.dataSize = 4;
    sinfo.pData = &spec;
    VkComputePipelineCreateInfo ci = {0};
    ci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    ci.stage.module = mod;
    ci.stage.pName = "main";
    ci.stage.pSpecializationInfo = &sinfo;
    ci.layout = (spv == aq_spv_matmul) ? vk->pl_matmul
               : (spv == aq_spv_softmax ? vk->pl_softmax : vk->pl_elem);
    int rc = q_vkCreateComputePipelines(vk->dev, VK_NULL_HANDLE, 1, &ci, NULL, out);
    q_vkDestroyShaderModule(vk->dev, mod, NULL);
    return rc == VK_SUCCESS ? 0 : -1;
}

void aq_vk_destroy(aq_vk_ctx *vk) {
    if (!vk) return;
    if (vk->dev) q_vkDeviceWaitIdle(vk->dev);
    for (int i = 0; i < vk->n_bufs; i++) {
        if (vk->bufs[i].mapped) q_vkUnmapMemory(vk->dev, vk->bufs[i].mem);
        if (vk->bufs[i].buf) q_vkDestroyBuffer(vk->dev, vk->bufs[i].buf, NULL);
        if (vk->bufs[i].mem) q_vkFreeMemory(vk->dev, vk->bufs[i].mem, NULL);
    }
    if (vk->pipe_matmul) q_vkDestroyPipeline(vk->dev, vk->pipe_matmul, NULL);
    if (vk->pipe_matmul_tb) q_vkDestroyPipeline(vk->dev, vk->pipe_matmul_tb, NULL);
    if (vk->pipe_elem) q_vkDestroyPipeline(vk->dev, vk->pipe_elem, NULL);
    if (vk->pipe_softmax) q_vkDestroyPipeline(vk->dev, vk->pipe_softmax, NULL);
    if (vk->dpool) q_vkDestroyDescriptorPool(vk->dev, vk->dpool, NULL);
    if (vk->pl_matmul) q_vkDestroyPipelineLayout(vk->dev, vk->pl_matmul, NULL);
    if (vk->pl_elem) q_vkDestroyPipelineLayout(vk->dev, vk->pl_elem, NULL);
    if (vk->pl_softmax) q_vkDestroyPipelineLayout(vk->dev, vk->pl_softmax, NULL);
    if (vk->dsl) q_vkDestroyDescriptorSetLayout(vk->dev, vk->dsl, NULL);
    if (vk->fence) q_vkDestroyFence(vk->dev, vk->fence, NULL);
    if (vk->cmdpool) q_vkDestroyCommandPool(vk->dev, vk->cmdpool, NULL);
    if (vk->dev) q_vkDestroyDevice(vk->dev, NULL);
    if (vk->inst) q_vkDestroyInstance(vk->inst, NULL);
    aq_free(vk);
}

// -------------------------------------------------------------- buffers
static int vk_buf_ensure(aq_vk_ctx *vk, int slot, size_t bytes) {
    if (slot >= AQ_VK_MAX_BUF) return -1;
    if (vk->bufs[slot].cap >= bytes && vk->bufs[slot].buf) return 0;
    if (vk->bufs[slot].mapped) q_vkUnmapMemory(vk->dev, vk->bufs[slot].mem);
    if (vk->bufs[slot].buf) q_vkDestroyBuffer(vk->dev, vk->bufs[slot].buf, NULL);
    if (vk->bufs[slot].mem) q_vkFreeMemory(vk->dev, vk->bufs[slot].mem, NULL);
    memset(&vk->bufs[slot], 0, sizeof vk->bufs[slot]);

    VkBufferCreateInfo bi = {0};
    bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bi.size = bytes;
    bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    if (q_vkCreateBuffer(vk->dev, &bi, NULL, &vk->bufs[slot].buf) != VK_SUCCESS) return -1;
    VkMemoryRequirements mr;
    q_vkGetBufferMemoryRequirements(vk->dev, vk->bufs[slot].buf, &mr);
    // find host-visible memory type
    VkPhysicalDeviceMemoryProperties mp;
    q_vkGetPhysicalDeviceMemoryProperties(vk->pdev, &mp);
    // HOST_VISIBLE + HOST_COHERENT preferred; plain HOST_VISIBLE is accepted
    // as a fallback (then flush/invalidate below are mandatory).
    int type = -1, type_any = -1;
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++)
        if (mr.memoryTypeBits & (1u << i)) {
            VkMemoryPropertyFlags f = mp.memoryTypes[i].propertyFlags;
            if (f & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) {
                if (type_any < 0) type_any = (int)i;
                if (f & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) { type = (int)i; break; }
            }
        }
    if (type < 0) type = type_any;
    if (type < 0) return -1;
    VkMemoryAllocateInfo mai = {0};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = mr.size;
    mai.memoryTypeIndex = (uint32_t)type;
    if (q_vkAllocateMemory(vk->dev, &mai, NULL, &vk->bufs[slot].mem) != VK_SUCCESS) return -1;
    if (q_vkBindBufferMemory(vk->dev, vk->bufs[slot].buf, vk->bufs[slot].mem, 0) != VK_SUCCESS)
        return -1;
    if (q_vkMapMemory(vk->dev, vk->bufs[slot].mem, 0, VK_WHOLE_SIZE, 0,
                    &vk->bufs[slot].mapped) != VK_SUCCESS) return -1;
    vk->bufs[slot].cap = bytes;
    return 0;
}

// ------------------------------------------------------------ dispatch
typedef struct { int M, K, N; int pad; } mm_pc;

static int vk_run(aq_vk_ctx *vk, VkPipeline pipe, VkPipelineLayout layout,
                  const void *a, size_t a_bytes,
                  const void *b, size_t b_bytes,
                  void *out, size_t out_bytes,
                  const void *push, uint32_t push_size,
                  uint32_t gx, uint32_t gy) {
    int r0 = vk_buf_ensure(vk, 0, a_bytes);
    int r1 = vk_buf_ensure(vk, 1, b_bytes);
    int r2 = vk_buf_ensure(vk, 2, out_bytes);
    if (r0 || r1 || r2) {
        AQ_ERROR("vulkan: buffer allocation failed");
        return -1;
    }
    memcpy(vk->bufs[0].mapped, a, a_bytes);
    // b may be NULL for single-operand ops (elementwise scale etc.):
    // copy nothing rather than memcpy(NULL, ...) which is UB and corrupts
    // the driver heap on some allocators.
    if (b) memcpy(vk->bufs[1].mapped, b, b_bytes);
    else memset(vk->bufs[1].mapped, 0, b_bytes);
    memset(vk->bufs[2].mapped, 0, out_bytes);
    // Non-coherent host-visible memory needs an explicit flush before the
    // GPU reads the staging buffers (llvmpipe exposes such types).
    if (q_vkFlushMappedMemoryRanges) {
        VkMappedMemoryRange rr[3];
        for (int i = 0; i < 3; i++) {
            memset(&rr[i], 0, sizeof rr[i]);
            rr[i].sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
            rr[i].memory = vk->bufs[i].mem;
            rr[i].offset = 0;
            rr[i].size = VK_WHOLE_SIZE;
        }
    q_vkFlushMappedMemoryRanges(vk->dev, 3, rr);
    }

    // descriptor set
    VkDescriptorSetAllocateInfo ai = {0};
    ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    ai.descriptorPool = vk->dpool;
    ai.descriptorSetCount = 1;
    ai.pSetLayouts = &vk->dsl;
    VkDescriptorSet ds;
    if (q_vkAllocateDescriptorSets(vk->dev, &ai, &ds) != VK_SUCCESS) return -1;
    VkDescriptorBufferInfo dbi[3];
    for (int i = 0; i < 3; i++) {
        dbi[i].buffer = vk->bufs[i].buf;
        dbi[i].offset = 0;
        dbi[i].range = VK_WHOLE_SIZE;
    }
    VkWriteDescriptorSet wr[3];
    for (int i = 0; i < 3; i++) {
        wr[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        wr[i].dstSet = ds;
        wr[i].dstBinding = (uint32_t)i;
        wr[i].descriptorCount = 1;
        wr[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        wr[i].pBufferInfo = &dbi[i];
    }
    q_vkUpdateDescriptorSets(vk->dev, 3, wr, 0, NULL);

    // record: a FRESH command buffer per dispatch. Several drivers
    // (llvmpipe among them) misbehave on vkResetCommandBuffer against a
    // buffer that has been submitted; allocating from the pool each time
    // avoids the reset entirely. The pool frees them when it is reset,
    // which only happens on exhaustion (after QueueWaitIdle).
    // Per-dispatch fence (created, waited, destroyed). llvmpipe crashes on
    // vkResetFences against a fence object that has already been waited on
    // in a previous submit cycle — a driver quirk isolated by core-dump
    // backtrace (vk_run -> vkResetFences -> lvp+0x2c71eb).
    VkFenceCreateInfo fci2 = {0};
    fci2.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    VkFence fence;
    if (q_vkCreateFence(vk->dev, &fci2, NULL, &fence) != VK_SUCCESS)
        return -1;
    VkCommandBufferAllocateInfo cba = {0};
    cba.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cba.commandPool = vk->cmdpool;
    cba.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cba.commandBufferCount = 1;
    VkCommandBuffer cmdbuf;
    if (q_vkAllocateCommandBuffers(vk->dev, &cba, &cmdbuf) != VK_SUCCESS)
        return -1;
    VkCommandBufferBeginInfo bi = {0};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    q_vkBeginCommandBuffer(cmdbuf, &bi);
    q_vkCmdBindPipeline(cmdbuf, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    q_vkCmdPushConstants(cmdbuf, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, push_size, push);
    q_vkCmdBindDescriptorSets(cmdbuf, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &ds, 0, NULL);
    q_vkCmdDispatch(cmdbuf, gx, gy, 1);
    q_vkEndCommandBuffer(cmdbuf);

    VkSubmitInfo si = {0};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmdbuf;
    if (q_vkQueueSubmit(vk->queue, 1, &si, fence) != VK_SUCCESS) return -1;
    if (q_vkWaitForFences(vk->dev, 1, &fence, VK_TRUE, ~(uint64_t)0) != VK_SUCCESS)
        return -1;
    q_vkDestroyFence(vk->dev, fence, NULL);
    // staging semantics: buffer remains valid until overwritten by the next
    // dispatch, so copy out now
    q_vkQueueWaitIdle(vk->queue);
    if (q_vkInvalidateMappedMemoryRanges) {
        VkMappedMemoryRange rr;
        memset(&rr, 0, sizeof rr);
        rr.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
        rr.memory = vk->bufs[2].mem;
        rr.offset = 0;
        rr.size = VK_WHOLE_SIZE;
        q_vkInvalidateMappedMemoryRanges(vk->dev, 1, &rr);
    }
    memcpy(out, vk->bufs[2].mapped, out_bytes);
    vk->dispatched++;
    vk->bytes_moved += a_bytes + b_bytes + out_bytes;
    return 0;
}

// ---------------------------------------------------------------- ops
static aq_vk_ctx *g_vk_ctx;

static void vk_matmul(const float *a, const float *b, float *out,
                      int M, int K, int N, int tb) {
    aq_vk_ctx *vk = g_vk_ctx;
    mm_pc pc = { M, K, N, 0 };
    // out is zeroed inside vk_run before dispatch
    vk_run(vk, tb ? vk->pipe_matmul_tb : vk->pipe_matmul, vk->pl_matmul,
           a, (size_t)M * K * 4, b, (size_t)(tb ? N : K) * (tb ? K : N) * 4,
           out, (size_t)M * N * 4, &pc, sizeof pc,
           (uint32_t)((N + 7) / 8), (uint32_t)((M + 7) / 8));
}

// Gradient transpose-matmul: out(K,N) += a(M,K)^T @ b(M,N). v0.1 shipped
// this as an EMPTY function on the Vulkan device — silently wrong
// gradients. v0.2 always routes it through the CPU kernel (verified
// bit-exact against STREAM/RESIDENT equality tests). A dedicated shader
// exists for real GPUs but is not dispatched until device-side correctness
// is confirmed there.
static void vk_matmul_at_b(const float *a, const float *b, float *out,
                           int M, int K, int N) {
    extern void aq_cpu_matmul_at_b(const float *a, const float *b, float *out,
                                   int M, int K, int N);
    aq_cpu_matmul_at_b(a, b, out, M, K, N);
}

typedef struct { int n; float scale; float p0, p1; } ew_pc;

static void vk_elem3(aq_vk_ctx *vk, int op,
                     const float *a, size_t an, const float *b, size_t bn,
                     float *out, size_t on, float scale) {
    ew_pc pc = { (int)(on / 4), scale, 0.f, 0.f };
    // dummy b when unused
    static float dummy = 0.f;
    if (!b) b = &dummy;
    // specialize the pipeline by op via push? The OP is a spec constant, so
    // we need one pipeline per op — build lazily. For v0.1: only OP=0(scale)
    // and OP=1(add) are wired; others fall back to CPU (NULL check in the
    // device ops table init).
    vk_run(vk, vk->pipe_elem, vk->pl_elem,
           a, an, b, bn ? bn : 4, out, on, &pc, sizeof pc,
           (uint32_t)((on / 4 + 63) / 64), 1);
}

static void vk_scale(float *dst, const float *src, float s, size_t n) {
    vk_elem3(g_vk_ctx, 0, src, n * 4, NULL, 0, dst, n * 4, s);
}

aq_device *aq_vk_device_try(const char **detail, char *errbuf, size_t errlen) {
    if (!g_vk_ctx) {
        aq_vk_ctx *vk = aq_vk_init(detail, errbuf, errlen);
        if (!vk) return NULL;
        g_vk_ctx = vk;
    }
    aq_device *d = (aq_device *)aq_alloc(1, sizeof *d);
    memset(d, 0, sizeof *d);
    d->kind = AQ_DEVICE_VULKAN;
    d->name = g_vk_ctx->devname;
    d->backend = g_vk_ctx;
    // ops: matmul on GPU; everything else CPU for v0.1 (vulkan serves as
    // the matmul accelerator — that's where 90% of transformer FLOPs are)
    extern aq_device_ops aq_cpu_ops;
    d->ops = aq_cpu_ops;
    d->ops.matmul_f32 = vk_matmul;
    d->ops.matmul_at_b_f32 = vk_matmul_at_b;   // NULL-equivalent: CPU
    d->ops.scale_f32 = vk_scale;
    AQ_INFO("vulkan device '%s' online (matmul accelerated)", d->name);
    return d;
}

void aq_vk_info(const aq_vk_ctx *vk, char *buf, size_t len) {
    if (!vk) { snprintf(buf, len, "vulkan: not initialized"); return; }
    snprintf(buf, len, "vulkan: %s (type %d, %llu dispatches, %s moved)",
             vk->devname, vk->devtype,
             (unsigned long long)vk->dispatched, aq_fmt_bytes(vk->bytes_moved));
}

#endif // AQ_WITH_VULKAN
