// vkmin.c — absolute minimal single-dispatch reproduction using Aqueduct's
// embedded elementwise SPIR-V. Built outside the project tree to isolate the
// loader/pipeline/dispatch path from Aqueduct's device layer.
#define _GNU_SOURCE
#include <stdio.h>
#include <math.h>
#include <stdlib.h>
#include <stdlib.h>
#include <string.h>
#include <dlfcn.h>
#include <vulkan/vulkan.h>
#include "aq_vk_spv.h"
#include "aq_core.h"
#include "aq_tensor.h"
#include "aq_vk.h"

typedef void (*aq_voidfn)(void);



int main(void) {
    // mimic test_vk environment: Aqueduct core + FULL aq_vk_init first
    aq_memstats_init();
    aq_log_level_set(AQ_LOG_ERROR);
    aq_device_cpu();
    {
        char err[512]; const char *det = NULL;
        aq_vk_ctx *aq = aq_vk_init(&det, err, sizeof err);
        printf("aq_vk_init: %s\n", aq ? "ok" : err);
        if (aq) aq_vk_destroy(aq);
    }
    void *so = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
    PFN_vkGetInstanceProcAddr gipa =
        (PFN_vkGetInstanceProcAddr)(aq_voidfn)dlsym(so, "vkGetInstanceProcAddr");
    PFN_vkCreateInstance q_createI =
        (PFN_vkCreateInstance)(aq_voidfn)gipa(NULL, "vkCreateInstance");
    VkApplicationInfo app = {0};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.apiVersion = VK_MAKE_VERSION(1, 0, 0);
    VkInstanceCreateInfo ci = {0};
    ci.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ci.pApplicationInfo = &app;
    VkInstance inst;
    q_createI(&ci, NULL, &inst);
    PFN_vkEnumeratePhysicalDevices q_enum =
        (PFN_vkEnumeratePhysicalDevices)(aq_voidfn)gipa(inst, "vkEnumeratePhysicalDevices");
    uint32_t nd = 0;
    q_enum(inst, &nd, NULL);
    VkPhysicalDevice pds[4];
    q_enum(inst, &nd, pds);
    PFN_vkGetPhysicalDeviceMemoryProperties gmp =
        (PFN_vkGetPhysicalDeviceMemoryProperties)(aq_voidfn)gipa(inst, "vkGetPhysicalDeviceMemoryProperties");
    VkPhysicalDeviceMemoryProperties mpp;
    gmp(pds[0], &mpp);
    for (uint32_t i = 0; i < mpp.memoryTypeCount; i++)
        printf("heap%u type%u flags=%#x\n", mpp.memoryTypes[i].heapIndex, i,
               mpp.memoryTypes[i].propertyFlags);
    PFN_vkCreateDevice q_createD =
        (PFN_vkCreateDevice)(aq_voidfn)gipa(inst, "vkCreateDevice");
    float prio = 1.f;
    VkDeviceQueueCreateInfo qci = {0};
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = 0;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;
    VkDeviceCreateInfo dci = {0};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    VkDevice dev;
    q_createD(pds[0], &dci, NULL, &dev);
    PFN_vkGetDeviceProcAddr gdpa =
        (PFN_vkGetDeviceProcAddr)(aq_voidfn)dlsym(so, "vkGetDeviceProcAddr");
#define D(n) static PFN_vk##n q_##n;
    D(CreateShaderModule)
    D(CreatePipelineLayout)
    D(CreateComputePipelines)
    D(CreateBuffer)
    D(AllocateMemory)
    D(MapMemory)
    D(BindBufferMemory)
    D(GetBufferMemoryRequirements)
    D(CreateDescriptorSetLayout)
    D(CreateDescriptorPool)
    D(AllocateDescriptorSets)
    D(UpdateDescriptorSets)
    D(CreateCommandPool)
    D(AllocateCommandBuffers)
    D(BeginCommandBuffer)
    D(EndCommandBuffer)
    D(GetDeviceQueue)
    D(QueueSubmit)
    D(WaitForFences)
    D(CreateFence)
    D(ResetFences)
    D(UnmapMemory)
    D(DestroyBuffer)
    D(FreeMemory)
    D(CmdBindPipeline)
    D(CmdPushConstants)
    D(CmdBindDescriptorSets)
    D(CmdDispatch)
    D(FlushMappedMemoryRanges)
    D(InvalidateMappedMemoryRanges)
    D(QueueWaitIdle)
    D(ResetDescriptorPool)
#undef D
#define ASSIGN(n) q_##n = (PFN_vk##n)(aq_voidfn)gdpa(dev, "vk" #n);
    ASSIGN(CreateShaderModule) ASSIGN(CreatePipelineLayout) ASSIGN(CreateComputePipelines)
    ASSIGN(CreateBuffer) ASSIGN(AllocateMemory) ASSIGN(MapMemory) ASSIGN(BindBufferMemory)
    ASSIGN(GetBufferMemoryRequirements) ASSIGN(CreateDescriptorSetLayout) ASSIGN(CreateDescriptorPool)
    ASSIGN(AllocateDescriptorSets) ASSIGN(UpdateDescriptorSets) ASSIGN(CreateCommandPool)
    ASSIGN(AllocateCommandBuffers) ASSIGN(BeginCommandBuffer) ASSIGN(EndCommandBuffer)
    ASSIGN(GetDeviceQueue) ASSIGN(QueueSubmit) ASSIGN(WaitForFences) ASSIGN(CreateFence)
    ASSIGN(ResetFences) ASSIGN(UnmapMemory) ASSIGN(DestroyBuffer) ASSIGN(FreeMemory) ASSIGN(CmdBindPipeline) ASSIGN(CmdPushConstants) ASSIGN(CmdBindDescriptorSets)
    ASSIGN(CmdDispatch) ASSIGN(FlushMappedMemoryRanges) ASSIGN(InvalidateMappedMemoryRanges)
    ASSIGN(QueueWaitIdle)
    ASSIGN(ResetDescriptorPool)


    VkShaderModuleCreateInfo smi = {0};
    smi.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smi.codeSize = AQ_SPV_MATMUL_LEN * 4;
    smi.pCode = aq_spv_matmul;
    VkShaderModule mod;
    printf("shader rc=%d\n", (int)q_CreateShaderModule(dev, &smi, NULL, &mod));

    VkPushConstantRange pcr = {0};
    pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pcr.offset = 0;
    pcr.size = 16;
    VkDescriptorSetLayoutBinding b[3];
    for (int i = 0; i < 3; i++) {
        b[i].binding = (uint32_t)i;
        b[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        b[i].descriptorCount = 1;
        b[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dli = {0};
    dli.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dli.bindingCount = 3;
    dli.pBindings = b;
    VkDescriptorSetLayout dsl;
    q_CreateDescriptorSetLayout(dev, &dli, NULL, &dsl);
    VkPipelineLayoutCreateInfo pli = {0};
    pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pli.setLayoutCount = 1;
    pli.pSetLayouts = &dsl;
    pli.pushConstantRangeCount = 1;
    pli.pPushConstantRanges = &pcr;
    VkPipelineLayout pl;
    q_CreatePipelineLayout(dev, &pli, NULL, &pl);

    VkSpecializationMapEntry me = {0};
    me.constantID = 0;
    me.offset = 0;
    me.size = 4;
    int spec = getenv("MM_TB") ? atoi(getenv("MM_TB")) : 0;
    VkSpecializationInfo si = {0};
    si.mapEntryCount = 1;
    si.pMapEntries = &me;
    si.dataSize = 4;
    si.pData = &spec;
    VkComputePipelineCreateInfo cpi = {0};
    cpi.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpi.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpi.stage.module = mod;
    cpi.stage.pName = "main";
    cpi.stage.pSpecializationInfo = &si;
    cpi.layout = pl;
    // Build FOUR pipelines like aq_vk_init does (mm spec0, mm spec1,
    // elem spec0, softmax spec0) sharing one spec-info struct per call.
    VkPipeline pipes[4];
    const uint32_t *blobs[4] = { aq_spv_matmul, aq_spv_matmul, aq_spv_elementwise, aq_spv_softmax };
    int lens[4] = { AQ_SPV_MATMUL_LEN, AQ_SPV_MATMUL_LEN, AQ_SPV_ELEMENTWISE_LEN, AQ_SPV_SOFTMAX_LEN };
    int specs[4] = { 0, 1, 0, 0 };
    VkPipelineLayout pls[4] = { pl, pl, pl, pl };
    for (int i = 0; i < 4; i++) {
        smi.codeSize = (size_t)lens[i] * 4;
        smi.pCode = blobs[i];
        q_CreateShaderModule(dev, &smi, NULL, &mod);
        spec = specs[i];
        cpi.layout = pls[i];
        VkResult r = q_CreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpi, NULL, &pipes[i]);
        printf("pipeline[%d] spec=%d rc=%d\n", i, specs[i], (int)r);
    }
    VkPipeline pipe = pipes[0];   // matmul, TRANSPOSE_B=0
    VkResult prc = 0;

    struct { VkBuffer buf; VkDeviceMemory mem; float *mapped; } bufs[3];
    memset(bufs, 0, sizeof bufs);
    size_t sizes[3] = {0, 0, 0};


    VkDescriptorPoolSize dps = {0};
    dps.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    dps.descriptorCount = 64;
    VkDescriptorPoolCreateInfo dpi = {0};
    dpi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpi.maxSets = 64;
    dpi.poolSizeCount = 1;
    dpi.pPoolSizes = &dps;
    VkDescriptorPool dp;
    q_CreateDescriptorPool(dev, &dpi, NULL, &dp);
    VkDescriptorSetAllocateInfo ai = {0};
    ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    ai.descriptorPool = dp;
    ai.descriptorSetCount = 1;
    ai.pSetLayouts = &dsl;
    VkDescriptorSet ds;
    q_AllocateDescriptorSets(dev, &ai, &ds);
    VkDescriptorBufferInfo dbi[3];
    for (int i = 0; i < 3; i++) {
        dbi[i].buffer = bufs[i].buf;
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
    q_UpdateDescriptorSets(dev, 3, wr, 0, NULL);

    // two dispatches in one process to reproduce cross-dispatch decay
    for (int pass = 0; pass < 2; pass++) {
    int M = 37, K = 51, N = 29;
    int tb = 0;
    size_t want[3] = { (size_t)M * K * 4,
                       (size_t)(tb ? N : K) * (tb ? K : N) * 4,
                       (size_t)M * N * 4 };
    for (int sl = 0; sl < 3; sl++) {
        if (bufs[sl].buf && sizes[sl] >= want[sl]) continue;
        if (bufs[sl].mapped) q_UnmapMemory(dev, bufs[sl].mem);
        if (bufs[sl].buf) q_DestroyBuffer(dev, bufs[sl].buf, NULL);
        if (bufs[sl].mem) q_FreeMemory(dev, bufs[sl].mem, NULL);
        memset(&bufs[sl], 0, sizeof bufs[sl]);
        sizes[sl] = want[sl];
        VkBufferCreateInfo bi = {0};
        bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bi.size = want[sl];
        bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        q_CreateBuffer(dev, &bi, NULL, &bufs[sl].buf);
        VkMemoryRequirements mr;
        q_GetBufferMemoryRequirements(dev, bufs[sl].buf, &mr);
        int type = -1;
        for (uint32_t i = 0; i < mpp.memoryTypeCount; i++)
            if ((mr.memoryTypeBits & (1u << i)) &&
                (mpp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)) {
                type = (int)i;
                if (mpp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) break;
            }
        VkMemoryAllocateInfo mai = {0};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize = mr.size;
        mai.memoryTypeIndex = (uint32_t)type;
        q_AllocateMemory(dev, &mai, NULL, &bufs[sl].mem);
        q_BindBufferMemory(dev, bufs[sl].buf, bufs[sl].mem, 0);
        q_MapMemory(dev, bufs[sl].mem, 0, VK_WHOLE_SIZE, 0, (void **)&bufs[sl].mapped);
    }
    VkCommandPoolCreateInfo cpi2 = {0};
    cpi2.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpi2.queueFamilyIndex = 0;
    VkCommandPool cp;
    q_CreateCommandPool(dev, &cpi2, NULL, &cp);
    VkCommandBufferAllocateInfo cai = {0};
    cai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cai.commandPool = cp;
    cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cai.commandBufferCount = 1;
    VkCommandBuffer cb;
    q_AllocateCommandBuffers(dev, &cai, &cb);
    struct { int M, K, N; float scale; } push = { M, K, N, 1.0f };
    VkFenceCreateInfo fci = {0};
    fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    VkFence fence;
    q_CreateFence(dev, &fci, NULL, &fence);
    q_ResetFences(dev, 1, &fence);
    VkCommandBufferBeginInfo bi = {0};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    q_BeginCommandBuffer(cb, &bi);
    q_CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    q_CmdPushConstants(cb, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, &push);
    q_CmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, NULL);
    q_CmdDispatch(cb, (uint32_t)((N + 7) / 8), (uint32_t)((M + 7) / 8), 1);
    q_EndCommandBuffer(cb);

    VkMappedMemoryRange rr[3];
    for (int i = 0; i < 3; i++) {
        memset(&rr[i], 0, sizeof rr[i]);
        rr[i].sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
        rr[i].memory = bufs[i].mem;
        rr[i].offset = 0;
        rr[i].size = VK_WHOLE_SIZE;
    }
    printf("flush rc=%d\n", (int)q_FlushMappedMemoryRanges(dev, 3, rr));

    VkQueue queue;
    q_GetDeviceQueue(dev, 0, 0, &queue);
    VkSubmitInfo si2 = {0};
    si2.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si2.commandBufferCount = 1;
    si2.pCommandBuffers = &cb;
    printf("submit rc=%d\n", (int)q_QueueSubmit(queue, 1, &si2, fence));
    printf("wait rc=%d\n", (int)q_WaitForFences(dev, 1, &fence, VK_TRUE, ~(uint64_t)0));

    VkMappedMemoryRange ro = {0};
    ro.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
    ro.memory = bufs[2].mem;
    ro.offset = 0;
    ro.size = VK_WHOLE_SIZE;
    q_InvalidateMappedMemoryRanges(dev, 1, &ro);

    // C reference
    float *ref = malloc((size_t)M * N * 4);
    for (int m = 0; m < M; m++)
        for (int n = 0; n < N; n++) {
            double acc = 0;
            for (int k = 0; k < K; k++)
                acc += (double)bufs[0].mapped[m * K + k] *
                       (tb ? bufs[1].mapped[n * K + k] : bufs[1].mapped[k * N + n]);
            ref[m * N + n] = (float)acc;
        }
    double worst = 0; int wi = -1;
    for (int i = 0; i < M * N; i++) {
        double d = fabs((double)bufs[2].mapped[i] - ref[i]);
        if (d > worst) { worst = d; wi = i; }
    }
    printf("M=%d K=%d N=%d tb=%d: worst=%.4e at (%d,%d) got=%.4f want=%.4f %s\n",
           M, K, N, tb, worst, wi >= 0 ? wi / N : -1, wi >= 0 ? wi % N : -1,
           wi >= 0 ? bufs[2].mapped[wi] : 0, wi >= 0 ? ref[wi] : 0,
           worst < 1e-3 ? "OK" : "FAIL");
    }

    return 0;
}
