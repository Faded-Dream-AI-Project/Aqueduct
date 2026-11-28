#!/usr/bin/env python3
# v0.2 coherence + probe cleanup patch for aq_vk.c (applied idempotently)
import sys

p = 'src/aq_vk.c'
s = open(p).read()
changed = []

def rep(old, new, tag):
    global s
    if old in s:
        s = s.replace(old, new, 1)
        changed.append(tag)
        return True
    return False

# 1) procs: flush/invalidate
rep("    X(PFN_vkGetDeviceQueue, vkGetDeviceQueue) ",
    "    X(PFN_vkGetDeviceQueue, vkGetDeviceQueue) \\\n"
    "    X(PFN_vkFlushMappedMemoryRanges, vkFlushMappedMemoryRanges) \\\n"
    "    X(PFN_vkInvalidateMappedMemoryRanges, vkInvalidateMappedMemoryRanges) ",
    "procs")

# the table entries end with a backslash continuation on the last line
if "vkFlushMappedMemoryRanges, vkFlushMappedMemoryRanges" in s and \
   "X(PFN_vkDeviceWaitIdle, vkDeviceWaitIdle)\n" in s:
    s = s.replace("    X(PFN_vkDeviceWaitIdle, vkDeviceWaitIdle)\n",
                  "    X(PFN_vkDeviceWaitIdle, vkDeviceWaitIdle) \\\n"
                  "    X(PFN_vkFlushMappedMemoryRanges, vkFlushMappedMemoryRanges) \\\n"
                  "    X(PFN_vkInvalidateMappedMemoryRanges, vkInvalidateMappedMemoryRanges)\n", 1)
    changed.append("procs-tail")

# 2) memory-type preference: coherent first
rep("""    int type = -1;
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++)
        if ((mr.memoryTypeBits & (1u << i)) &&
            (mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)) {
            type = (int)i;
            // prefer HOST_COHERENT too
            if (mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)
                break;
        }""",
"""    // HOST_VISIBLE + HOST_COHERENT preferred; plain HOST_VISIBLE is accepted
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
    if (type < 0) type = type_any;""", "memtype")

# 3) flush after copy-in
rep("""    memcpy(vk->bufs[0].mapped, a, a_bytes);
    memcpy(vk->bufs[1].mapped, b, b_bytes);
    memset(vk->bufs[2].mapped, 0, out_bytes);""",
"""    memcpy(vk->bufs[0].mapped, a, a_bytes);
    memcpy(vk->bufs[1].mapped, b, b_bytes);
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
    }""", "flush")

# 4) invalidate before copy-out
rep("""    q_vkQueueWaitIdle(vk->queue);
    if (getenv("AQ_VK_TRACE")) {""",
"""    q_vkQueueWaitIdle(vk->queue);
    if (q_vkInvalidateMappedMemoryRanges) {
        VkMappedMemoryRange rr;
        memset(&rr, 0, sizeof rr);
        rr.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
        rr.memory = vk->bufs[2].mem;
        rr.offset = 0;
        rr.size = VK_WHOLE_SIZE;
        q_vkInvalidateMappedMemoryRanges(vk->dev, 1, &rr);
    }
    if (getenv("AQ_VK_TRACE")) {""", "invalidate")

# 5) remove the debug trace blocks (keep the tree clean)
s = s.replace("""    if (getenv("AQ_VK_TRACE")) {
        float *bo = (float *)vk->bufs[2].mapped;
        fprintf(stderr, "[vkt] pipe=%p LAY=%p gx=%u gy=%u push=[%d %g] out=[%.3f %.3f %.3f]\\n",
                (void *)(size_t)pipe, (void *)(size_t)layout, gx, gy,
                ((const int *)push)[0], ((const float *)push)[1],
                bo[0], bo[1], bo[2]);
    }
""", "")
s = s.replace("""    if (getenv("AQ_VK_TRACE"))
        fprintf(stderr, "[vkt] pipes: mm=%p mm_tb=%p elem=%p soft=%p (pl: mm=%p elem=%p soft=%p)\\n",
                (void *)(size_t)vk->pipe_matmul, (void *)(size_t)vk->pipe_matmul_tb,
                (void *)(size_t)vk->pipe_elem, (void *)(size_t)vk->pipe_softmax,
                (void *)(size_t)vk->pl_matmul, (void *)(size_t)vk->pl_elem,
                (void *)(size_t)vk->pl_softmax);
""", "")
s = s.replace("""    ew_pc pc = { (int)(on / 4), scale, 0.f, 0.f };
    if (getenv("AQ_VK_DEBUG")) fprintf(stderr, "[vk] elem op=%d n=%d gx=%u\\n",
                                       op, pc.n, (uint32_t)((on / 4 + 63) / 64));""",
"""    ew_pc pc = { (int)(on / 4), scale, 0.f, 0.f };""")
open(p, 'w').write(s)
print("applied:", changed)
