/* Минимальный опыт: при каком состоянии command buffer валидатор даёт
 * VUID-vkDestroyBuffer-buffer-00922?
 *
 *   A) cb в RECORDING (буфер привязан через descriptor set), не отправлен;
 *   B) cb записан и ОТПРАВЛЕН, fence дождались;
 *   C) cb в RECORDING, затем сброшен, потом destroy.
 *
 * Запуск под слоем: VK_LAYER_PATH=… VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation
 */
#include <vulkan/vulkan.h>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>

static VKAPI_ATTR VkBool32 VKAPI_CALL cb(VkDebugUtilsMessageSeverityFlagBitsEXT sev,
                                         VkDebugUtilsMessageTypeFlagsEXT type,
                                         const VkDebugUtilsMessengerCallbackDataEXT *d,
                                         void *u) {
    (void)type; (void)u;
    if (sev & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT)
        printf("ERROR %s: %s\n", d->pMessageIdName ? d->pMessageIdName : "-", d->pMessage);
    return VK_FALSE;
}

int main(int argc, char **argv) {
    const char *mode = argc > 1 ? argv[1] : "A";
    VkApplicationInfo ai = {VK_STRUCTURE_TYPE_APPLICATION_INFO};
    ai.pApplicationName = "probe922"; ai.apiVersion = VK_API_VERSION_1_3;
    const char *layers[] = {"VK_LAYER_KHRONOS_validation"};
    const char *exts[] = {VK_EXT_DEBUG_UTILS_EXTENSION_NAME};
    VkInstanceCreateInfo ici = {VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &ai; ici.enabledLayerCount = 1; ici.ppEnabledLayerNames = layers;
    ici.enabledExtensionCount = 1; ici.ppEnabledExtensionNames = exts;
    VkInstance inst;
    if (vkCreateInstance(&ici, NULL, &inst) != VK_SUCCESS) { puts("no instance"); return 2; }
    VkDebugUtilsMessengerCreateInfoEXT mci = {VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT};
    mci.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT |
                          VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT;
    mci.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT;
    mci.pfnUserCallback = cb;
    PFN_vkCreateDebugUtilsMessengerEXT mk =
        (PFN_vkCreateDebugUtilsMessengerEXT)vkGetInstanceProcAddr(inst, "vkCreateDebugUtilsMessengerEXT");
    VkDebugUtilsMessengerEXT msgr; if (mk) mk(inst, &mci, NULL, &msgr);

    uint32_t np = 0; vkEnumeratePhysicalDevices(inst, &np, NULL);
    VkPhysicalDevice *phys = calloc(np, sizeof(*phys)); vkEnumeratePhysicalDevices(inst, &np, phys);
    float pr = 1.0f;
    VkDeviceQueueCreateInfo qci = {VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueCount = 1; qci.pQueuePriorities = &pr;
    VkDeviceCreateInfo dci = {VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci;
    VkDevice dev;
    if (vkCreateDevice(phys[0], &dci, NULL, &dev) != VK_SUCCESS) { puts("no device"); return 2; }
    VkQueue q; vkGetDeviceQueue(dev, 0, 0, &q);

    VkBufferCreateInfo bci = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = 256;
    bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    VkBuffer buf; vkCreateBuffer(dev, &bci, NULL, &buf);
    VkMemoryRequirements req; vkGetBufferMemoryRequirements(dev, buf, &req);
    VkPhysicalDeviceMemoryProperties mp; vkGetPhysicalDeviceMemoryProperties(phys[0], &mp);
    uint32_t mti = 0;
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++)
        if (req.memoryTypeBits & (1u << i)) { mti = i; break; }
    VkMemoryAllocateInfo mai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.allocationSize = req.size; mai.memoryTypeIndex = mti;
    VkDeviceMemory mem; vkAllocateMemory(dev, &mai, NULL, &mem);
    vkBindBufferMemory(dev, buf, mem, 0);

    VkDescriptorSetLayoutBinding b = {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
                                      VK_SHADER_STAGE_COMPUTE_BIT, NULL};
    VkDescriptorSetLayoutCreateInfo lci = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    lci.bindingCount = 1; lci.pBindings = &b;
    VkDescriptorSetLayout dsl; vkCreateDescriptorSetLayout(dev, &lci, NULL, &dsl);
    VkDescriptorPoolSize ps = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1};
    VkDescriptorPoolCreateInfo pci = {VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pci.maxSets = 1; pci.poolSizeCount = 1; pci.pPoolSizes = &ps;
    VkDescriptorPool dp; vkCreateDescriptorPool(dev, &pci, NULL, &dp);
    VkDescriptorSetAllocateInfo sai = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    sai.descriptorPool = dp; sai.descriptorSetCount = 1; sai.pSetLayouts = &dsl;
    VkDescriptorSet ds; vkAllocateDescriptorSets(dev, &sai, &ds);

    VkPipelineLayoutCreateInfo plci = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    plci.setLayoutCount = 1; plci.pSetLayouts = &dsl;
    VkPipelineLayout lay; vkCreatePipelineLayout(dev, &plci, NULL, &lay);

    VkCommandPoolCreateInfo cpci = {VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    VkCommandPool cp; vkCreateCommandPool(dev, &cpci, NULL, &cp);
    VkCommandBufferAllocateInfo cai = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cai.commandPool = cp; cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cai.commandBufferCount = 1;
    VkCommandBuffer cmdb; vkAllocateCommandBuffers(dev, &cai, &cmdb);

    VkDescriptorBufferInfo dbi = {buf, 0, VK_WHOLE_SIZE};
    VkWriteDescriptorSet w = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    w.dstSet = ds; w.dstBinding = 0; w.descriptorCount = 1;
    w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; w.pBufferInfo = &dbi;
    vkUpdateDescriptorSets(dev, 1, &w, 0, NULL);

    VkCommandBufferBeginInfo bi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cmdb, &bi);
    vkCmdBindDescriptorSets(cmdb, VK_PIPELINE_BIND_POINT_COMPUTE, lay, 0, 1, &ds, 0, NULL);
    if (mode[0] >= 'D' && mode[0] <= 'F')
        vkCmdFillBuffer(cmdb, buf, 0, VK_WHOLE_SIZE, 0u);

    VkFenceCreateInfo fci = {VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkFence fen; vkCreateFence(dev, &fci, NULL, &fen);

    printf("mode %s\n", mode);
    if (mode[0] == 'B' || mode[0] == 'E') {
        vkEndCommandBuffer(cmdb);
        VkSubmitInfo si = {VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1; si.pCommandBuffers = &cmdb;
        vkQueueSubmit(q, 1, &si, fen);
        vkWaitForFences(dev, 1, &fen, VK_TRUE, UINT64_MAX);
        printf("submitted, fence waited, destroying\n");
        vkDestroyBuffer(dev, buf, NULL);
    } else if (mode[0] == 'F') {
        vkEndCommandBuffer(cmdb);
        VkSubmitInfo si = {VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1; si.pCommandBuffers = &cmdb;
        vkQueueSubmit(q, 1, &si, fen);
        printf("submitted, still PENDING, destroying\n");
        vkDestroyBuffer(dev, buf, NULL);
        vkWaitForFences(dev, 1, &fen, VK_TRUE, UINT64_MAX);
    } else if (mode[0] == 'C') {
        vkResetCommandBuffer(cmdb, 0);
        printf("cb reset, destroying\n");
        vkDestroyBuffer(dev, buf, NULL);
    } else {
        printf("cb RECORDING+bound, destroying\n");
        vkDestroyBuffer(dev, buf, NULL);
    }
    /* Проверка, что слой вообще работает: заведомая ошибка — destroy пула,
     * пока в нём есть набор. */
    if (mode[0] == 'Z') {
        vkDestroyDescriptorPool(dev, dp, 0);
    }
    printf("done\n");
    return 0;
}
