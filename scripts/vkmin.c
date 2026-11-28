// vkmin.c — absolute minimal single-dispatch reproduction using Aqueduct's
// embedded elementwise SPIR-V. Built outside the project tree to isolate the
// loader/pipeline/dispatch path from Aqueduct's device layer.
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <dlfcn.h>
#include <vulkan/vulkan.h>
#include "aq_vk_spv.h"

typedef void (*aq_voidfn)(void);

int main(void) {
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
    D(CmdBindPipeline)
    D(CmdPushConstants)
    D(CmdBindDescriptorSets)
    D(CmdDispatch)
    D(FlushMappedMemoryRanges)
    D(InvalidateMappedMemoryRanges)
    D(QueueWaitIdle)
#undef D
#define ASSIGN(n) q_##n = (PFN_vk##n)(aq_voidfn)gdpa(dev, "vk" #n);
    ASSIGN(CreateShaderModule) ASSIGN(CreatePipelineLayout) ASSIGN(CreateComputePipelines)
    ASSIGN(CreateBuffer) ASSIGN(AllocateMemory) ASSIGN(MapMemory) ASSIGN(BindBufferMemory)
    ASSIGN(GetBufferMemoryRequirements) ASSIGN(CreateDescriptorSetLayout) ASSIGN(CreateDescriptorPool)
    ASSIGN(AllocateDescriptorSets) ASSIGN(UpdateDescriptorSets) ASSIGN(CreateCommandPool)
    ASSIGN(AllocateCommandBuffers) ASSIGN(BeginCommandBuffer) ASSIGN(EndCommandBuffer)
    ASSIGN(GetDeviceQueue) ASSIGN(QueueSubmit) ASSIGN(WaitForFences) ASSIGN(CreateFence)
    ASSIGN(ResetFences) ASSIGN(CmdBindPipeline) ASSIGN(CmdPushConstants) ASSIGN(CmdBindDescriptorSets)
    ASSIGN(CmdDispatch) ASSIGN(FlushMappedMemoryRanges) ASSIGN(InvalidateMappedMemoryRanges)
    ASSIGN(QueueWaitIdle)

    VkShaderModuleCreateInfo smi = {0};
    smi.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smi.codeSize = AQ_SPV_ELEMENTWISE_LEN * 4;
    smi.pCode = aq_spv_elementwise;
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
    int spec = 0;   // OP = SCALE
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
    VkPipeline pipe;
    VkResult prc = q_CreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpi, NULL, &pipe);
    printf("pipeline rc=%d\n", (int)prc);

    // buffers: A(64 f32), B(1 f32), Out(64 f32)
    struct { VkBuffer buf; VkDeviceMemory mem; float *mapped; } bufs[3];
    size_t sizes[3] = { 64 * 4, 4, 64 * 4 };
    for (int s = 0; s < 3; s++) {
        VkBufferCreateInfo bi = {0};
        bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bi.size = sizes[s];
        bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        q_CreateBuffer(dev, &bi, NULL, &bufs[s].buf);
        VkMemoryRequirements mr;
        q_GetBufferMemoryRequirements(dev, bufs[s].buf, &mr);
        VkMemoryAllocateInfo mai = {0};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize = mr.size;
        int type = -1;
        for (uint32_t i = 0; i < mpp.memoryTypeCount; i++)
            if ((mr.memoryTypeBits & (1u << i)) &&
                (mpp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)) {
                type = (int)i;
                if (mpp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) break;
            }
        mai.memoryTypeIndex = (uint32_t)type;
        q_AllocateMemory(dev, &mai, NULL, &bufs[s].mem);
        q_BindBufferMemory(dev, bufs[s].buf, bufs[s].mem, 0);
        q_MapMemory(dev, bufs[s].mem, 0, VK_WHOLE_SIZE, 0, (void **)&bufs[s].mapped);
        printf("buf %d: type %d coherent=%d\n", s, type,
               (int)(mpp.memoryTypes[type].propertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT));
    }
    int M = 64, K = 64, N = 64, tb = 0;
    if (getenv("MM")) { sscanf(getenv("MM"), "%d,%d,%d,%d", &M, &K, &N, &tb); }
    (void)0;

    VkDescriptorPoolSize dps = {0};
    dps.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    dps.descriptorCount = 3;
    VkDescriptorPoolCreateInfo dpi = {0};
    dpi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpi.maxSets = 1;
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
    struct { int n; float s; float p0, p1; } push = { 64, 1.0f, 0, 0 };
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
    q_CmdDispatch(cb, 1, 1, 1);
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
    printf("out[0..7]: ");
    for (int i = 0; i < 8; i++) printf("%.1f ", bufs[2].mapped[i]);
    printf("\nexpect   : 1 2 3 4 5 6 7 8\n");
    int bad = 0;
    for (int i = 0; i < 64; i++) if (bufs[2].mapped[i] != (float)(i + 1)) bad++;
    printf("mismatches: %d/64\n", bad);
    return 0;
}
