/* Проба лимитов устройства без единого dispatch: только instance/device
 * создаются и сразу уничтожаются. Нужна, чтобы знать maxStorageBufferRange
 * до того, как проектировать размеры буферов. */
#define _POSIX_C_SOURCE 199309L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

int main(void) {
    VkApplicationInfo app = {VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.apiVersion = VK_API_VERSION_1_3;
    app.pApplicationName = "vf-limits";
    VkInstanceCreateInfo ici = {VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    VkInstance inst;
    if (vkCreateInstance(&ici, NULL, &inst) != VK_SUCCESS) { printf("no instance\n"); return 1; }
    uint32_t n = 0;
    vkEnumeratePhysicalDevices(inst, &n, NULL);
    VkPhysicalDevice *d = calloc(n, sizeof(*d));
    vkEnumeratePhysicalDevices(inst, &n, d);
    for (uint32_t i = 0; i < n; i++) {
        VkPhysicalDeviceProperties p;
        vkGetPhysicalDeviceProperties(d[i], &p);
        printf("%s: api %u.%u.%u\n", p.deviceName, VK_VERSION_MAJOR(p.apiVersion),
               VK_VERSION_MINOR(p.apiVersion), VK_VERSION_PATCH(p.apiVersion));
        printf("  maxStorageBufferRange = %u (%u MiB)\n", p.limits.maxStorageBufferRange,
               p.limits.maxStorageBufferRange / (1024u * 1024u));
        printf("  minStorageBufferOffsetAlignment = %u\n",
               (unsigned)p.limits.minStorageBufferOffsetAlignment);
        printf("  maxComputeWorkGroupCount = %u %u %u\n",
               p.limits.maxComputeWorkGroupCount[0], p.limits.maxComputeWorkGroupCount[1],
               p.limits.maxComputeWorkGroupCount[2]);
        printf("  maxMemoryAllocationCount = %u\n", p.limits.maxMemoryAllocationCount);
    }
    vkDestroyInstance(inst, NULL);
    return 0;
}
