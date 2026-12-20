// Vulkan 1.1 compute readback. All loader and device entry points are resolved at runtime.
#ifdef _WIN32
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#define VK_CALL __stdcall
#else
#include <dlfcn.h>
#define VK_CALL
#endif

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
using u32 = std::uint32_t;
using u64 = std::uint64_t;
using i32 = std::int32_t;
using Byte = unsigned char;
using Bytes = std::vector<Byte>;
using Error = std::runtime_error;
using Clock = std::chrono::steady_clock;

// The dispatchable handles have pointer representation. All other handles occupy 64 bits.
using VkInstance = struct VkInstance_T*;
using VkPhysicalDevice = struct VkPhysicalDevice_T*;
using VkDevice = struct VkDevice_T*;
using VkQueue = struct VkQueue_T*;
using VkCommandBuffer = struct VkCommandBuffer_T*;
using VkBuffer = u64;
using VkDeviceMemory = u64;
using VkShaderModule = u64;
using VkDescriptorSetLayout = u64;
using VkDescriptorPool = u64;
using VkDescriptorSet = u64;
using VkPipelineLayout = u64;
using VkPipeline = u64;
using VkCommandPool = u64;
using VkFence = u64;
using VkResult = i32;
using Allocator = const struct VkAllocationCallbacks*;

constexpr u32 VK_API_VERSION_1_1 = (1u << 22) | (1u << 12);
constexpr u32 VK_QUEUE_COMPUTE_BIT = 2;
constexpr u32 VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU = 1, VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU = 2;
constexpr u32 VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU = 3, VK_PHYSICAL_DEVICE_TYPE_CPU = 4;
constexpr u32 VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER = 6, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER = 7;
constexpr u32 VK_SHADER_STAGE_COMPUTE_BIT = 0x20, VK_PIPELINE_BIND_POINT_COMPUTE = 1;
constexpr u32 VK_BUFFER_USAGE_TRANSFER_SRC_BIT = 1, VK_BUFFER_USAGE_TRANSFER_DST_BIT = 2;
constexpr u32 VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT = 0x10, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT = 0x20;
constexpr u32 VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT = 1, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT = 2;
constexpr u32 VK_MEMORY_PROPERTY_HOST_COHERENT_BIT = 4;
constexpr u32 VK_ACCESS_SHADER_READ_BIT = 0x20, VK_ACCESS_SHADER_WRITE_BIT = 0x40;
constexpr u32 VK_ACCESS_TRANSFER_READ_BIT = 0x800, VK_ACCESS_TRANSFER_WRITE_BIT = 0x1000;
constexpr u32 VK_ACCESS_HOST_READ_BIT = 0x2000;
constexpr u32 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT = 0x800, VK_PIPELINE_STAGE_TRANSFER_BIT = 0x1000;
constexpr u32 VK_PIPELINE_STAGE_HOST_BIT = 0x4000, VK_QUEUE_FAMILY_IGNORED = ~0u;
constexpr u64 VK_WHOLE_SIZE = ~u64{0};

// Core VkStructureType values. Value initialization clears all unused flags and pointers.
#define VK_HEADER(tag) u32 sType = tag; const void* pNext = nullptr
struct VkApplicationInfo {
    VK_HEADER(0);
    const char* pApplicationName;
    u32 applicationVersion;
    const char* pEngineName;
    u32 engineVersion, apiVersion;
};
struct VkInstanceCreateInfo {
    VK_HEADER(1);
    u32 flags;
    const VkApplicationInfo* pApplicationInfo;
    u32 enabledLayerCount;
    const char* const* ppEnabledLayerNames;
    u32 enabledExtensionCount;
    const char* const* ppEnabledExtensionNames;
};
struct VkExtensionProperties { char extensionName[256]; u32 specVersion; };
struct alignas(8) VkPhysicalDeviceProperties {
    u32 apiVersion, driverVersion, vendorID, deviceID, deviceType;
    char deviceName[256];
    Byte pipelineCacheUUID[16];
    // VkPhysicalDeviceLimits starts on an eight-byte boundary. Only read ranges and dispatch limits.
    alignas(8) u32 imageLimits[6];
    u32 maxUniformBufferRange, maxStorageBufferRange;
    u32 otherLimits[47];
    u32 maxComputeWorkGroupCount[3];
    Byte tail[2048];
};
struct VkQueueFamilyProperties {
    u32 queueFlags, queueCount, timestampValidBits, minImageTransferGranularity[3];
};
struct VkMemoryType { u32 propertyFlags, heapIndex; };
struct VkMemoryHeap { u64 size; u32 flags; };
struct VkPhysicalDeviceMemoryProperties {
    u32 memoryTypeCount;
    VkMemoryType memoryTypes[32];
    u32 memoryHeapCount;
    VkMemoryHeap memoryHeaps[16];
};
struct VkDeviceQueueCreateInfo {
    VK_HEADER(2);
    u32 flags, queueFamilyIndex, queueCount;
    const float* pQueuePriorities;
};
struct VkDeviceCreateInfo {
    VK_HEADER(3);
    u32 flags, queueCreateInfoCount;
    const VkDeviceQueueCreateInfo* pQueueCreateInfos;
    u32 enabledLayerCount;
    const char* const* ppEnabledLayerNames;
    u32 enabledExtensionCount;
    const char* const* ppEnabledExtensionNames;
    const void* pEnabledFeatures;
};
struct VkSubmitInfo {
    VK_HEADER(4);
    u32 waitSemaphoreCount;
    const u64* pWaitSemaphores;
    const u32* pWaitDstStageMask;
    u32 commandBufferCount;
    const VkCommandBuffer* pCommandBuffers;
    u32 signalSemaphoreCount;
    const u64* pSignalSemaphores;
};
struct VkMemoryAllocateInfo { VK_HEADER(5); u64 allocationSize; u32 memoryTypeIndex; };
struct VkMappedMemoryRange { VK_HEADER(6); VkDeviceMemory memory; u64 offset, size; };
struct VkFenceCreateInfo { VK_HEADER(8); u32 flags; };
struct VkBufferCreateInfo {
    VK_HEADER(12);
    u32 flags;
    u64 size;
    u32 usage, sharingMode, queueFamilyIndexCount;
    const u32* pQueueFamilyIndices;
};
struct VkMemoryRequirements { u64 size, alignment; u32 memoryTypeBits; };
struct VkBufferCopy { u64 srcOffset, dstOffset, size; };
struct VkShaderModuleCreateInfo {
    VK_HEADER(16);
    u32 flags;
    size_t codeSize;
    const u32* pCode;
};
struct VkPipelineShaderStageCreateInfo {
    VK_HEADER(18);
    u32 flags, stage;
    VkShaderModule module;
    const char* pName;
    const void* pSpecializationInfo;
};
struct VkComputePipelineCreateInfo {
    VK_HEADER(29);
    u32 flags;
    VkPipelineShaderStageCreateInfo stage;
    VkPipelineLayout layout;
    VkPipeline basePipelineHandle;
    i32 basePipelineIndex;
};
struct VkPipelineLayoutCreateInfo {
    VK_HEADER(30);
    u32 flags, setLayoutCount;
    const VkDescriptorSetLayout* pSetLayouts;
    u32 pushConstantRangeCount;
    const void* pPushConstantRanges;
};
struct VkDescriptorSetLayoutBinding {
    u32 binding, descriptorType, descriptorCount, stageFlags;
    const u64* pImmutableSamplers;
};
struct VkDescriptorSetLayoutCreateInfo {
    VK_HEADER(32);
    u32 flags, bindingCount;
    const VkDescriptorSetLayoutBinding* pBindings;
};
struct VkDescriptorPoolSize { u32 type, descriptorCount; };
struct VkDescriptorPoolCreateInfo {
    VK_HEADER(33);
    u32 flags, maxSets, poolSizeCount;
    const VkDescriptorPoolSize* pPoolSizes;
};
struct VkDescriptorSetAllocateInfo {
    VK_HEADER(34);
    VkDescriptorPool descriptorPool;
    u32 descriptorSetCount;
    const VkDescriptorSetLayout* pSetLayouts;
};
struct VkDescriptorBufferInfo { VkBuffer buffer; u64 offset, range; };
struct VkWriteDescriptorSet {
    VK_HEADER(35);
    VkDescriptorSet dstSet;
    u32 dstBinding, dstArrayElement, descriptorCount, descriptorType;
    const void* pImageInfo;
    const VkDescriptorBufferInfo* pBufferInfo;
    const u64* pTexelBufferView;
};
struct VkCommandPoolCreateInfo { VK_HEADER(39); u32 flags, queueFamilyIndex; };
struct VkCommandBufferAllocateInfo { VK_HEADER(40); VkCommandPool commandPool; u32 level, commandBufferCount; };
struct VkCommandBufferBeginInfo { VK_HEADER(42); u32 flags; const void* pInheritanceInfo; };
struct VkBufferMemoryBarrier {
    VK_HEADER(44);
    u32 srcAccessMask, dstAccessMask, srcQueueFamilyIndex, dstQueueFamilyIndex;
    VkBuffer buffer;
    u64 offset, size;
};
#undef VK_HEADER

#if INTPTR_MAX == INT64_MAX
#define CHECK_ABI(T, bytes) static_assert(sizeof(T) == bytes && alignof(T) == 8, #T)
CHECK_ABI(VkApplicationInfo, 48);
CHECK_ABI(VkInstanceCreateInfo, 64);
CHECK_ABI(VkPhysicalDeviceMemoryProperties, 520);
CHECK_ABI(VkDeviceQueueCreateInfo, 40);
CHECK_ABI(VkDeviceCreateInfo, 72);
CHECK_ABI(VkSubmitInfo, 72);
CHECK_ABI(VkMemoryAllocateInfo, 32);
CHECK_ABI(VkMappedMemoryRange, 40);
CHECK_ABI(VkFenceCreateInfo, 24);
CHECK_ABI(VkBufferCreateInfo, 56);
CHECK_ABI(VkMemoryRequirements, 24);
CHECK_ABI(VkBufferCopy, 24);
CHECK_ABI(VkShaderModuleCreateInfo, 40);
CHECK_ABI(VkPipelineShaderStageCreateInfo, 48);
CHECK_ABI(VkComputePipelineCreateInfo, 96);
CHECK_ABI(VkPipelineLayoutCreateInfo, 48);
CHECK_ABI(VkDescriptorSetLayoutBinding, 24);
CHECK_ABI(VkDescriptorSetLayoutCreateInfo, 32);
CHECK_ABI(VkDescriptorPoolCreateInfo, 40);
CHECK_ABI(VkDescriptorSetAllocateInfo, 40);
CHECK_ABI(VkDescriptorBufferInfo, 24);
CHECK_ABI(VkWriteDescriptorSet, 64);
CHECK_ABI(VkCommandPoolCreateInfo, 24);
CHECK_ABI(VkCommandBufferAllocateInfo, 32);
CHECK_ABI(VkCommandBufferBeginInfo, 32);
CHECK_ABI(VkBufferMemoryBarrier, 56);
#undef CHECK_ABI
static_assert(sizeof(VkQueueFamilyProperties) == 24 && alignof(VkQueueFamilyProperties) == 4);
static_assert(offsetof(VkPhysicalDeviceProperties, deviceName) == 20);
static_assert(offsetof(VkPhysicalDeviceProperties, pipelineCacheUUID) == 276);
static_assert(offsetof(VkPhysicalDeviceProperties, maxUniformBufferRange) == 320);
static_assert(offsetof(VkPhysicalDeviceProperties, maxComputeWorkGroupCount) == 516);
static_assert(offsetof(VkSubmitInfo, pCommandBuffers) == 48);
static_assert(offsetof(VkComputePipelineCreateInfo, layout) == 72);
static_assert(offsetof(VkWriteDescriptorSet, pBufferInfo) == 48);
#endif

using Proc = void (VK_CALL*)();
using GetProc = Proc (VK_CALL*)(VkInstance, const char*);
using CreateInstance = VkResult (VK_CALL*)(const VkInstanceCreateInfo*, Allocator, VkInstance*);
using DestroyInstance = void (VK_CALL*)(VkInstance, Allocator);

template<class Fn>
Fn resolve(GetProc get, VkInstance instance, const char* name) {
    auto fn = get(instance, name);
    if (!fn) throw Error(std::string("missing Vulkan function ") + name);
    return reinterpret_cast<Fn>(fn);
}

// Core commands obtained through an instance are valid for its devices and queues.
struct Api {
    GetProc get;
    VkInstance instance;
#define PROC(result, name, ...) \
    using PFN_##name = result (VK_CALL*)(__VA_ARGS__); \
    PFN_##name name = resolve<PFN_##name>(get, instance, #name)
    PROC(VkResult, vkEnumeratePhysicalDevices, VkInstance, u32*, VkPhysicalDevice*);
    PROC(void, vkGetPhysicalDeviceProperties, VkPhysicalDevice, VkPhysicalDeviceProperties*);
    PROC(void, vkGetPhysicalDeviceMemoryProperties, VkPhysicalDevice, VkPhysicalDeviceMemoryProperties*);
    PROC(void, vkGetPhysicalDeviceQueueFamilyProperties, VkPhysicalDevice, u32*, VkQueueFamilyProperties*);
    PROC(VkResult, vkCreateDevice, VkPhysicalDevice, const VkDeviceCreateInfo*, Allocator, VkDevice*);
    PROC(void, vkDestroyDevice, VkDevice, Allocator);
    PROC(void, vkGetDeviceQueue, VkDevice, u32, u32, VkQueue*);
    PROC(VkResult, vkDeviceWaitIdle, VkDevice);
    PROC(VkResult, vkCreateShaderModule, VkDevice, const VkShaderModuleCreateInfo*, Allocator, VkShaderModule*);
    PROC(void, vkDestroyShaderModule, VkDevice, VkShaderModule, Allocator);
    PROC(VkResult, vkCreateDescriptorSetLayout, VkDevice, const VkDescriptorSetLayoutCreateInfo*, Allocator, VkDescriptorSetLayout*);
    PROC(void, vkDestroyDescriptorSetLayout, VkDevice, VkDescriptorSetLayout, Allocator);
    PROC(VkResult, vkCreateDescriptorPool, VkDevice, const VkDescriptorPoolCreateInfo*, Allocator, VkDescriptorPool*);
    PROC(void, vkDestroyDescriptorPool, VkDevice, VkDescriptorPool, Allocator);
    PROC(VkResult, vkAllocateDescriptorSets, VkDevice, const VkDescriptorSetAllocateInfo*, VkDescriptorSet*);
    PROC(void, vkUpdateDescriptorSets, VkDevice, u32, const VkWriteDescriptorSet*, u32, const void*);
    PROC(VkResult, vkCreatePipelineLayout, VkDevice, const VkPipelineLayoutCreateInfo*, Allocator, VkPipelineLayout*);
    PROC(void, vkDestroyPipelineLayout, VkDevice, VkPipelineLayout, Allocator);
    PROC(VkResult, vkCreateComputePipelines, VkDevice, u64, u32, const VkComputePipelineCreateInfo*, Allocator, VkPipeline*);
    PROC(void, vkDestroyPipeline, VkDevice, VkPipeline, Allocator);
    PROC(VkResult, vkCreateBuffer, VkDevice, const VkBufferCreateInfo*, Allocator, VkBuffer*);
    PROC(void, vkDestroyBuffer, VkDevice, VkBuffer, Allocator);
    PROC(void, vkGetBufferMemoryRequirements, VkDevice, VkBuffer, VkMemoryRequirements*);
    PROC(VkResult, vkAllocateMemory, VkDevice, const VkMemoryAllocateInfo*, Allocator, VkDeviceMemory*);
    PROC(void, vkFreeMemory, VkDevice, VkDeviceMemory, Allocator);
    PROC(VkResult, vkBindBufferMemory, VkDevice, VkBuffer, VkDeviceMemory, u64);
    PROC(VkResult, vkMapMemory, VkDevice, VkDeviceMemory, u64, u64, u32, void**);
    PROC(void, vkUnmapMemory, VkDevice, VkDeviceMemory);
    PROC(VkResult, vkFlushMappedMemoryRanges, VkDevice, u32, const VkMappedMemoryRange*);
    PROC(VkResult, vkInvalidateMappedMemoryRanges, VkDevice, u32, const VkMappedMemoryRange*);
    PROC(VkResult, vkCreateCommandPool, VkDevice, const VkCommandPoolCreateInfo*, Allocator, VkCommandPool*);
    PROC(void, vkDestroyCommandPool, VkDevice, VkCommandPool, Allocator);
    PROC(VkResult, vkAllocateCommandBuffers, VkDevice, const VkCommandBufferAllocateInfo*, VkCommandBuffer*);
    PROC(VkResult, vkBeginCommandBuffer, VkCommandBuffer, const VkCommandBufferBeginInfo*);
    PROC(VkResult, vkEndCommandBuffer, VkCommandBuffer);
    PROC(void, vkCmdCopyBuffer, VkCommandBuffer, VkBuffer, VkBuffer, u32, const VkBufferCopy*);
    PROC(void, vkCmdPipelineBarrier, VkCommandBuffer, u32, u32, u32, u32, const void*, u32, const VkBufferMemoryBarrier*, u32, const void*);
    PROC(void, vkCmdBindPipeline, VkCommandBuffer, u32, VkPipeline);
    PROC(void, vkCmdBindDescriptorSets, VkCommandBuffer, u32, VkPipelineLayout, u32, u32, const VkDescriptorSet*, u32, const u32*);
    PROC(void, vkCmdDispatch, VkCommandBuffer, u32, u32, u32);
    PROC(VkResult, vkCreateFence, VkDevice, const VkFenceCreateInfo*, Allocator, VkFence*);
    PROC(void, vkDestroyFence, VkDevice, VkFence, Allocator);
    PROC(VkResult, vkQueueSubmit, VkQueue, u32, const VkSubmitInfo*, VkFence);
    PROC(VkResult, vkWaitForFences, VkDevice, u32, const VkFence*, u32, u64);
#undef PROC
};

void check(VkResult result, const char* operation) {
    if (result != 0) throw Error(std::string(operation) + " failed (" + std::to_string(result) + ")");
}

template<class F>
struct Guard {
    F release;
    explicit Guard(F f) : release(f) {}
    Guard(const Guard&) = delete;
    Guard& operator=(const Guard&) = delete;
    ~Guard() { release(); }
};

#ifdef _WIN32
struct Mutex {
    HANDLE handle = CreateMutexW(nullptr, FALSE, L"Local\\ShaderVerifier_VkReadback_Lock");
    Mutex() {
        if (!handle) throw Error("cannot create Vulkan readback mutex");
        DWORD result = WaitForSingleObject(handle, 30000);
        if (result != WAIT_OBJECT_0 && result != WAIT_ABANDONED) {
            CloseHandle(handle);
            throw Error("cannot acquire Vulkan readback mutex");
        }
    }
    ~Mutex() { ReleaseMutex(handle); CloseHandle(handle); }
};
#endif

struct Loader {
#ifdef _WIN32
    HMODULE library = LoadLibraryA("vulkan-1.dll");
    GetProc get = library ? reinterpret_cast<GetProc>(GetProcAddress(library, "vkGetInstanceProcAddr")) : nullptr;
    ~Loader() { if (library) FreeLibrary(library); }
#else
    void* library = nullptr;
    GetProc get = nullptr;
    Loader() {
        for (const char* name : {"libvulkan.so.1", "libvulkan.so"
#ifdef __APPLE__
                                , "libMoltenVK.dylib", "libvulkan.1.dylib"
#endif
                                }) {
            library = dlopen(name, RTLD_NOW | RTLD_LOCAL);
            if (!library) continue;
            get = reinterpret_cast<GetProc>(dlsym(library, "vkGetInstanceProcAddr"));
            if (get) break;
            dlclose(library);
            library = nullptr;
        }
    }
    ~Loader() { if (library) dlclose(library); }
#endif
};

#ifdef __APPLE__
template<class Enumerate>
bool has_extension(Enumerate enumerate, const char* name) {
    u32 count = 0;
    check(enumerate(&count, nullptr), "enumerate extensions");
    std::vector<VkExtensionProperties> extensions(count);
    check(enumerate(&count, extensions.data()), "enumerate extensions");
    return std::any_of(extensions.begin(), extensions.end(), [name](const auto& ext) {
        return std::strcmp(ext.extensionName, name) == 0;
    });
}
#endif

constexpr const char* NO_HARDWARE = "no hardware Vulkan GPU adapter available";
VkInstance make_instance(GetProc get) {
    VkApplicationInfo app{};
    app.pApplicationName = "shader-verifier";
    app.apiVersion = VK_API_VERSION_1_1;
    VkInstanceCreateInfo info{};
    info.pApplicationInfo = &app;
#ifdef __APPLE__
    using Enumerate = VkResult (VK_CALL*)(const char*, u32*, VkExtensionProperties*);
    auto enumerate = resolve<Enumerate>(get, nullptr, "vkEnumerateInstanceExtensionProperties");
    const char* portability = "VK_KHR_portability_enumeration";
    if (has_extension([&](u32* n, VkExtensionProperties* out) { return enumerate(nullptr, n, out); }, portability)) {
        info.flags = 1; // VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR
        info.enabledExtensionCount = 1;
        info.ppEnabledExtensionNames = &portability;
    }
#endif
    auto create = resolve<CreateInstance>(get, nullptr, "vkCreateInstance");
    VkInstance instance{};
    VkResult result = create(&info, nullptr, &instance);
    if (result == -9) throw Error(NO_HARDWARE); // VK_ERROR_INCOMPATIBLE_DRIVER
    check(result, "vkCreateInstance");
    return instance;
}

std::string quote(std::string_view s) {
    std::ostringstream out;
    out << '"' << std::hex << std::setfill('0');
    for (Byte c : s) {
        if (c == '"' || c == '\\') out << '\\' << c;
        else if (c < 32) out << "\\u" << std::setw(4) << unsigned(c);
        else out << c;
    }
    out << '"';
    return out.str();
}

std::string hex(u32 value, int width = 0) {
    std::ostringstream out;
    out << std::hex << std::setfill('0') << std::setw(width) << value;
    return out.str();
}

struct Adapter {
    VkPhysicalDevice physical{};
    VkPhysicalDeviceProperties properties{};
    u32 family = 0;
    int rank = 0;
    std::string json() const {
        const auto& p = properties;
        std::string luid;
        for (int i = 0; i < 8; ++i) luid += hex(p.pipelineCacheUUID[i], 2);
        std::string version = "vk" + std::to_string((p.apiVersion >> 22) & 127) + "." +
            std::to_string((p.apiVersion >> 12) & 1023) + "." + std::to_string(p.apiVersion & 4095) +
            "/drv0x" + hex(p.driverVersion);
        return "\"adapter_name\":" + quote(p.deviceName) + ",\"vendor_id\":" + std::to_string(p.vendorID) +
            ",\"device_id\":" + std::to_string(p.deviceID) + ",\"adapter_luid\":" + quote(luid) +
            ",\"driver_version\":" + quote(version) + ",\"device_kind\":" + quote(rank == 1 ? "CPU_SW" : "HW_GPU");
    }
};

int rank_device(const VkPhysicalDeviceProperties& p, bool allowSoftware) {
    std::string name = p.deviceName;
    for (char& c : name) if (c >= 'A' && c <= 'Z') c = char(c + ('a' - 'A'));
    bool software = p.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU;
    for (const char* token : {"swiftshader", "llvmpipe", "lavapipe", "software", "basic render"})
        software |= name.find(token) != std::string::npos;
    if (software) return allowSoftware ? 1 : 0;
    switch (p.deviceType) {
        case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: return 4;
        case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: return 3;
        case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU: return 2;
        default: return 0;
    }
}

Adapter choose_adapter(const Api& vk, bool allowSoftware) {
    u32 count = 0;
    check(vk.vkEnumeratePhysicalDevices(vk.instance, &count, nullptr), "vkEnumeratePhysicalDevices");
    if (!count) throw Error(NO_HARDWARE);
    std::vector<VkPhysicalDevice> devices(count);
    check(vk.vkEnumeratePhysicalDevices(vk.instance, &count, devices.data()), "vkEnumeratePhysicalDevices");
    devices.resize(count);
    Adapter best{};
    for (auto physical : devices) {
        VkPhysicalDeviceProperties props{};
        vk.vkGetPhysicalDeviceProperties(physical, &props);
        props.deviceName[255] = 0;
        int rank = rank_device(props, allowSoftware);
        if (rank <= best.rank || props.apiVersion < VK_API_VERSION_1_1) continue;
        u32 n = 0;
        vk.vkGetPhysicalDeviceQueueFamilyProperties(physical, &n, nullptr);
        if (!n) continue;
        std::vector<VkQueueFamilyProperties> families(n);
        vk.vkGetPhysicalDeviceQueueFamilyProperties(physical, &n, families.data());
        for (u32 i = 0; i < n; ++i) {
            if (families[i].queueCount && (families[i].queueFlags & VK_QUEUE_COMPUTE_BIT)) {
                best = {physical, props, i, rank};
                break;
            }
        }
    }
    if (!best.physical) throw Error(NO_HARDWARE);
    return best;
}

// FIPS 180-4 SHA-256, reading the original byte stream independently of SPIR-V word decoding.
std::string sha256(const Bytes& input) {
    constexpr u32 k[64] = {
        0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
        0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
        0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
        0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
        0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
        0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
        0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
        0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2
    };
    std::array<u32,8> state = {0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,
                               0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19};
    auto rotate = [](u32 x, unsigned n) { return (x >> n) | (x << (32 - n)); };
    const u64 bits = u64(input.size()) * 8;
    const size_t padded = (input.size() + 9 + 63) & ~size_t(63);
    for (size_t offset = 0; offset < padded; offset += 64) {
        u32 w[64]{};
        for (size_t i = 0; i < 64; ++i) {
            const size_t pos = offset + i;
            Byte byte = 0;
            if (pos < input.size()) byte = input[pos];
            else if (pos == input.size()) byte = 0x80;
            else if (pos >= padded - 8) byte = Byte(bits >> ((padded - 1 - pos) * 8));
            w[i / 4] = (w[i / 4] << 8) | byte;
        }
        for (int i = 16; i < 64; ++i) {
            u32 x = w[i - 15], y = w[i - 2];
            u32 s0 = rotate(x, 7) ^ rotate(x, 18) ^ (x >> 3);
            u32 s1 = rotate(y, 17) ^ rotate(y, 19) ^ (y >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        auto [a,b,c,d,e,f,g,h] = state;
        for (int i = 0; i < 64; ++i) {
            u32 s1 = rotate(e, 6) ^ rotate(e, 11) ^ rotate(e, 25);
            u32 t1 = h + s1 + ((e & f) ^ (~e & g)) + k[i] + w[i];
            u32 s0 = rotate(a, 2) ^ rotate(a, 13) ^ rotate(a, 22);
            u32 t2 = s0 + ((a & b) ^ (a & c) ^ (b & c));
            h = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        state[0] += a; state[1] += b; state[2] += c; state[3] += d;
        state[4] += e; state[5] += f; state[6] += g; state[7] += h;
    }
    std::string result;
    for (u32 word : state) result += hex(word, 8);
    return result;
}

struct Options {
    bool probe = false, allowSoftware = false;
    std::string mode, shader, output, cbv, input, entry;
    u32 sentinel = 0, size = 0, groups[3]{};
};

u32 parse_u32(std::string_view text, int base = 10) {
    if (base == 16 && (text.substr(0, 2) == "0x" || text.substr(0, 2) == "0X")) text.remove_prefix(2);
    u32 value = 0;
    auto r = std::from_chars(text.data(), text.data() + text.size(), value, base);
    if (r.ec != std::errc{} || r.ptr != text.data() + text.size()) throw Error("invalid unsigned integer");
    return value;
}

Options parse(const std::vector<std::string>& args) {
    Options o;
    bool hasSentinel = false;
    for (size_t i = 1; i < args.size(); ++i) {
        const auto& key = args[i];
        if (key == "--probe") { o.probe = true; continue; }
        if (key == "--allow-warp") { o.allowSoftware = true; continue; }
        if (++i == args.size() || args[i].empty()) throw Error("missing option value");
        const auto& val = args[i];
        if (key == "--mode") o.mode = val;
        else if (key == "--shader") o.shader = val;
        else if (key == "--out-bin") o.output = val;
        else if (key == "--cbv-bin") o.cbv = val;
        else if (key == "--input-bin") o.input = val;
        else if (key == "--entry") o.entry = val;
        else if (key == "--output-bytes") o.size = parse_u32(val);
        else if (key == "--sentinel-u32") { o.sentinel = parse_u32(val, 16); hasSentinel = true; }
        else if (key == "--dispatch") {
            std::string_view tail(val);
            for (int axis = 0; axis < 3; ++axis) {
                auto comma = tail.find(',');
                if ((axis < 2) != (comma != tail.npos)) throw Error("expected --dispatch X,Y,Z");
                o.groups[axis] = parse_u32(tail.substr(0, comma));
                if (axis < 2) tail.remove_prefix(comma + 1);
            }
        } else throw Error("unknown option");
    }
    if (!o.probe) {
        if (o.mode != "vulkan_compute" || o.shader.empty() || o.output.empty() || !hasSentinel)
            throw Error("expected vulkan_compute mode, shader, out-bin and sentinel-u32");
        if (!o.size || o.size % 4) throw Error("output size must be a positive multiple of four");
        for (u32 count : o.groups) if (!count) throw Error("dispatch dimensions must be positive");
    }
    return o;
}

Bytes read_file(const std::string& name, u64 limit) {
    std::ifstream in(std::filesystem::u8path(name), std::ios::binary | std::ios::ate);
    if (!in) throw Error("cannot open input file");
    const std::streamoff size = in.tellg();
    if (size < 0 || u64(size) > limit) throw Error("invalid input file size");
    Bytes bytes(static_cast<size_t>(size));
    in.seekg(0);
    if (size && !in.read(reinterpret_cast<char*>(bytes.data()), size)) throw Error("cannot read input file");
    return bytes;
}

bool valid_utf8(std::string_view s) {
    for (size_t i = 0; i < s.size();) {
        Byte first = Byte(s[i++]);
        if (first < 0x80) continue;
        if (first < 0xc2 || first > 0xf4) return false;
        int extra = first < 0xe0 ? 1 : first < 0xf0 ? 2 : 3;
        u32 code = first & (0x7f >> (extra + 1));
        for (int j = 0; j < extra; ++j) {
            if (i == s.size() || (s[i] & 0xc0) != 0x80) return false;
            code = (code << 6) | (s[i++] & 0x3f);
        }
        if ((extra == 2 && code < 0x800) || (extra == 3 && code < 0x10000) ||
            (code >= 0xd800 && code <= 0xdfff) || code > 0x10ffff) return false;
    }
    return true;
}

struct Shader {
    std::vector<u32> words;
    std::string entry, digest;
    explicit Shader(const Options& o) {
        const auto bytes = read_file(o.shader, UINT32_MAX);
        if (bytes.size() < 20 || bytes.size() % 4) throw Error("invalid SPIR-V size");
        words.resize(bytes.size() / 4);
        for (size_t i = 0; i < bytes.size(); ++i) words[i / 4] |= u32(bytes[i]) << (8 * (i % 4));
        if (words[0] != 0x07230203) throw Error("invalid SPIR-V magic");
        size_t matches = 0;
        for (size_t i = 5; i < words.size();) {
            const size_t count = words[i] >> 16;
            if (!count || count > words.size() - i) throw Error("invalid SPIR-V instruction length");
            if ((words[i] & 0xffff) == 15) { // OpEntryPoint
                if (count < 4) throw Error("truncated OpEntryPoint");
                const char* begin = reinterpret_cast<const char*>(&bytes[(i + 3) * 4]);
                const char* end = begin + (count - 3) * 4;
                const char* nul = std::find(begin, end, '\0');
                if (nul == end || nul == begin) throw Error("invalid SPIR-V entry name");
                std::string name(begin, nul);
                if (!valid_utf8(name)) throw Error("invalid UTF-8 entry name");
                if (words[i + 1] == 5 && (o.entry.empty() || o.entry == name)) {
                    entry = name;
                    ++matches;
                }
            }
            i += count;
        }
        if (matches != 1) throw Error(o.entry.empty() ? "expected exactly one GLCompute entry point" :
                                      "requested GLCompute entry point missing or ambiguous");
        digest = sha256(bytes);
    }
};

VkDevice make_device(const Api& vk, const Adapter& adapter) {
    float priority = 1.0f;
    VkDeviceQueueCreateInfo queue{};
    queue.queueFamilyIndex = adapter.family;
    queue.queueCount = 1;
    queue.pQueuePriorities = &priority;
    VkDeviceCreateInfo info{};
    info.queueCreateInfoCount = 1;
    info.pQueueCreateInfos = &queue;
#ifdef __APPLE__
    using Enumerate = VkResult (VK_CALL*)(VkPhysicalDevice, const char*, u32*, VkExtensionProperties*);
    auto enumerate = resolve<Enumerate>(vk.get, vk.instance, "vkEnumerateDeviceExtensionProperties");
    const char* subset = "VK_KHR_portability_subset";
    if (has_extension([&](u32* n, VkExtensionProperties* out) {
            return enumerate(adapter.physical, nullptr, n, out);
        }, subset)) {
        info.enabledExtensionCount = 1;
        info.ppEnabledExtensionNames = &subset;
    }
#endif
    VkDevice device{};
    check(vk.vkCreateDevice(adapter.physical, &info, nullptr, &device), "vkCreateDevice");
    return device;
}

struct Buffer {
    const Api& vk;
    VkDevice device;
    VkBuffer handle = 0;
    VkDeviceMemory memory = 0;
    void* mapped = nullptr;
    bool coherent = false;

    Buffer(const Api& api, VkDevice dev) : vk(api), device(dev) {}
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() {
        if (mapped) vk.vkUnmapMemory(device, memory);
        if (handle) vk.vkDestroyBuffer(device, handle, nullptr);
        if (memory) vk.vkFreeMemory(device, memory, nullptr);
    }

    void create(const VkPhysicalDeviceMemoryProperties& props, u64 size, u32 usage, bool host) {
        VkBufferCreateInfo info{};
        info.size = size;
        info.usage = usage;
        VkBuffer buffer{};
        check(vk.vkCreateBuffer(device, &info, nullptr, &buffer), "vkCreateBuffer");
        handle = buffer;
        VkMemoryRequirements req{};
        vk.vkGetBufferMemoryRequirements(device, handle, &req);
        const u32 required = host ? VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT : 0;
        const u32 preferred = host ? VK_MEMORY_PROPERTY_HOST_COHERENT_BIT : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
        const u32 typeCount = std::min<u32>(props.memoryTypeCount, 32u);
        u32 index = typeCount;
        for (u32 i = 0; i < typeCount; ++i) {
            u32 flags = props.memoryTypes[i].propertyFlags;
            if (!(req.memoryTypeBits & (1u << i)) || (flags & required) != required) continue;
            index = i;
            if (flags & preferred) break;
        }
        if (index == typeCount) throw Error("no compatible buffer memory type");
        VkMemoryAllocateInfo alloc{};
        alloc.allocationSize = req.size;
        alloc.memoryTypeIndex = index;
        VkDeviceMemory allocation{};
        check(vk.vkAllocateMemory(device, &alloc, nullptr, &allocation), "vkAllocateMemory");
        memory = allocation;
        check(vk.vkBindBufferMemory(device, handle, memory, 0), "vkBindBufferMemory");
        if (host) {
            coherent = (props.memoryTypes[index].propertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;
            void* ptr = nullptr;
            check(vk.vkMapMemory(device, memory, 0, VK_WHOLE_SIZE, 0, &ptr), "vkMapMemory");
            mapped = ptr;
        }
    }

    // Each buffer has its own allocation. Whole-allocation ranges cover partial final cache lines.
    void sync(bool read) const {
        if (coherent) return;
        VkMappedMemoryRange range{};
        range.memory = memory;
        range.size = VK_WHOLE_SIZE;
        if (read) check(vk.vkInvalidateMappedMemoryRanges(device, 1, &range), "vkInvalidateMappedMemoryRanges");
        else check(vk.vkFlushMappedMemoryRanges(device, 1, &range), "vkFlushMappedMemoryRanges");
    }
};

void barrier(const Api& vk, VkCommandBuffer cmd, VkBuffer buffer,
             u32 srcStage, u32 dstStage, u32 srcAccess, u32 dstAccess) {
    VkBufferMemoryBarrier b{};
    b.srcAccessMask = srcAccess;
    b.dstAccessMask = dstAccess;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.buffer = buffer;
    b.size = VK_WHOLE_SIZE;
    vk.vkCmdPipelineBarrier(cmd, srcStage, dstStage, 0, 0, nullptr, 1, &b, 0, nullptr);
}

void dispatch(const Api& vk, VkDevice device, u32 family, const Options& o,
              VkPipeline pipeline, VkPipelineLayout layout, VkDescriptorSet set,
              VkBuffer upload, VkBuffer output, VkBuffer readback) {
    VkCommandPoolCreateInfo poolInfo{};
    poolInfo.queueFamilyIndex = family;
    VkCommandPool pool{};
    check(vk.vkCreateCommandPool(device, &poolInfo, nullptr, &pool), "vkCreateCommandPool");
    Guard freePool([&] { vk.vkDestroyCommandPool(device, pool, nullptr); });
    VkCommandBufferAllocateInfo alloc{};
    alloc.commandPool = pool;
    alloc.commandBufferCount = 1;
    VkCommandBuffer cmd{};
    check(vk.vkAllocateCommandBuffers(device, &alloc, &cmd), "vkAllocateCommandBuffers");
    VkCommandBufferBeginInfo begin{};
    check(vk.vkBeginCommandBuffer(cmd, &begin), "vkBeginCommandBuffer");
    const VkBufferCopy copy{0, 0, o.size};
    vk.vkCmdCopyBuffer(cmd, upload, output, 1, &copy);
    barrier(vk, cmd, output, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    vk.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    vk.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &set, 0, nullptr);
    vk.vkCmdDispatch(cmd, o.groups[0], o.groups[1], o.groups[2]);
    barrier(vk, cmd, output, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);
    // An unwritten word still comes from the upload. Make that write visible to the copy as well.
    barrier(vk, cmd, output, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);
    vk.vkCmdCopyBuffer(cmd, output, readback, 1, &copy);
    barrier(vk, cmd, readback, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
            VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT);
    check(vk.vkEndCommandBuffer(cmd), "vkEndCommandBuffer");

    VkQueue queue{};
    vk.vkGetDeviceQueue(device, family, 0, &queue);
    VkFenceCreateInfo fenceInfo{};
    VkFence fence{};
    check(vk.vkCreateFence(device, &fenceInfo, nullptr, &fence), "vkCreateFence");
    Guard freeFence([&] { vk.vkDestroyFence(device, fence, nullptr); });
    VkSubmitInfo submit{};
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &cmd;
    check(vk.vkQueueSubmit(queue, 1, &submit, fence), "vkQueueSubmit");
    auto result = vk.vkWaitForFences(device, 1, &fence, 1, 25'000'000'000ULL);
    if (result != 0) {
        // Resources may still be in use on timeout. The parent also bounds the helper process.
        vk.vkDeviceWaitIdle(device);
        check(result, "vkWaitForFences");
    }
}

void compute(const Api& vk, const Adapter& adapter, const Options& o, const Shader& shader) {
    const auto& limits = adapter.properties;
    for (int i = 0; i < 3; ++i) {
        if (o.groups[i] > limits.maxComputeWorkGroupCount[i]) throw Error("dispatch exceeds device limit");
    }
    auto cbv = o.cbv.empty() ? Bytes{} : read_file(o.cbv, limits.maxUniformBufferRange);
    auto input = o.input.empty() ? Bytes(16) : read_file(o.input, limits.maxStorageBufferRange);
    cbv.resize(std::max<size_t>(256, (cbv.size() + 15) & ~size_t(15)));
    if (input.empty() || cbv.size() > limits.maxUniformBufferRange || o.size > limits.maxStorageBufferRange)
        throw Error("invalid descriptor buffer range");

    VkDevice device = make_device(vk, adapter);
    Guard freeDevice([&] { vk.vkDestroyDevice(device, nullptr); });
    VkPhysicalDeviceMemoryProperties props{};
    vk.vkGetPhysicalDeviceMemoryProperties(adapter.physical, &props);
    Buffer uniform(vk, device), source(vk, device), output(vk, device), upload(vk, device), readback(vk, device);
    uniform.create(props, cbv.size(), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, true);
    source.create(props, input.size(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true);
    output.create(props, o.size, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                  VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, false);
    upload.create(props, o.size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, true);
    readback.create(props, o.size, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true);
    std::memcpy(uniform.mapped, cbv.data(), cbv.size());
    std::memcpy(source.mapped, input.data(), input.size());
    auto* data = static_cast<Byte*>(upload.mapped);
    for (size_t i = 0; i < o.size; i += 4) {
        for (int j = 0; j < 4; ++j) data[i + j] = Byte(o.sentinel >> (j * 8));
    }
    uniform.sync(false);
    source.sync(false);
    upload.sync(false);

    const VkDescriptorSetLayoutBinding bindings[] = {
        {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr}
    };
    VkDescriptorSetLayoutCreateInfo setInfo{};
    setInfo.bindingCount = 3;
    setInfo.pBindings = bindings;
    VkDescriptorSetLayout setLayout{};
    check(vk.vkCreateDescriptorSetLayout(device, &setInfo, nullptr, &setLayout), "vkCreateDescriptorSetLayout");
    Guard freeSetLayout([&] { vk.vkDestroyDescriptorSetLayout(device, setLayout, nullptr); });
    const VkDescriptorPoolSize sizes[] = {
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1}, {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2}
    };
    VkDescriptorPoolCreateInfo poolInfo{};
    poolInfo.maxSets = 1;
    poolInfo.poolSizeCount = 2;
    poolInfo.pPoolSizes = sizes;
    VkDescriptorPool pool{};
    check(vk.vkCreateDescriptorPool(device, &poolInfo, nullptr, &pool), "vkCreateDescriptorPool");
    Guard freePool([&] { vk.vkDestroyDescriptorPool(device, pool, nullptr); });
    VkDescriptorSetAllocateInfo setAlloc{};
    setAlloc.descriptorPool = pool;
    setAlloc.descriptorSetCount = 1;
    setAlloc.pSetLayouts = &setLayout;
    VkDescriptorSet set{};
    check(vk.vkAllocateDescriptorSets(device, &setAlloc, &set), "vkAllocateDescriptorSets");
    const VkDescriptorBufferInfo descriptors[] = {
        {uniform.handle, 0, cbv.size()}, {source.handle, 0, input.size()}, {output.handle, 0, o.size}
    };
    VkWriteDescriptorSet writes[3]{};
    for (u32 i = 0; i < 3; ++i) {
        writes[i].dstSet = set;
        writes[i].dstBinding = i;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = bindings[i].descriptorType;
        writes[i].pBufferInfo = &descriptors[i];
    }
    vk.vkUpdateDescriptorSets(device, 3, writes, 0, nullptr);

    VkShaderModuleCreateInfo moduleInfo{};
    moduleInfo.codeSize = shader.words.size() * sizeof(u32);
    moduleInfo.pCode = shader.words.data();
    VkShaderModule module{};
    check(vk.vkCreateShaderModule(device, &moduleInfo, nullptr, &module), "vkCreateShaderModule");
    Guard freeModule([&] { vk.vkDestroyShaderModule(device, module, nullptr); });
    VkPipelineLayoutCreateInfo layoutInfo{};
    layoutInfo.setLayoutCount = 1;
    layoutInfo.pSetLayouts = &setLayout;
    VkPipelineLayout layout{};
    check(vk.vkCreatePipelineLayout(device, &layoutInfo, nullptr, &layout), "vkCreatePipelineLayout");
    Guard freeLayout([&] { vk.vkDestroyPipelineLayout(device, layout, nullptr); });
    VkComputePipelineCreateInfo pipelineInfo{};
    pipelineInfo.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    pipelineInfo.stage.module = module;
    pipelineInfo.stage.pName = shader.entry.c_str();
    pipelineInfo.layout = layout;
    pipelineInfo.basePipelineIndex = -1;
    VkPipeline pipeline{};
    auto result = vk.vkCreateComputePipelines(device, 0, 1, &pipelineInfo, nullptr, &pipeline);
    Guard freePipeline([&] { if (pipeline) vk.vkDestroyPipeline(device, pipeline, nullptr); });
    check(result, "vkCreateComputePipelines");

    dispatch(vk, device, adapter.family, o, pipeline, layout, set, upload.handle, output.handle, readback.handle);
    readback.sync(true);
    std::ofstream out(std::filesystem::u8path(o.output), std::ios::binary | std::ios::trunc);
    out.write(static_cast<const char*>(readback.mapped), o.size);
    out.close();
    if (!out) throw Error("cannot write readback output");
}

void run(const Options& o) {
#ifdef _WIN32
    Mutex lock;
#endif
    Loader loader;
    if (!loader.get) throw Error("Vulkan loader library unavailable");
    VkInstance instance = make_instance(loader.get);
    auto destroy = resolve<DestroyInstance>(loader.get, instance, "vkDestroyInstance");
    Guard freeInstance([&] { destroy(instance, nullptr); });
    const Api vk{loader.get, instance};
    const auto adapter = choose_adapter(vk, o.allowSoftware);
    if (o.probe) {
        std::cout << "{\"ok\":true," << adapter.json()
                  << ",\"d3d11_available\":false,\"d3d12_available\":false,\"vulkan_available\":true}\n";
        return;
    }
    const auto start = Clock::now();
    const Shader shader(o);
    compute(vk, adapter, o, shader);
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - start).count();
    std::cout << "{\"ok\":true,\"mode\":\"vulkan_compute\"," << adapter.json()
              << ",\"elapsed_ms\":" << ms << ",\"output_bytes\":" << o.size
              << ",\"sentinel_u32\":\"0x" << hex(o.sentinel, 8) << "\",\"shader_sha256\":\""
              << shader.digest << "\",\"vs_sha256\":\"\"}\n";
}
} // namespace

#ifdef _WIN32
int wmain(int argc, wchar_t** argv) {
#else
int main(int argc, char** argv) {
#endif
    try {
        std::vector<std::string> args;
        for (int i = 0; i < argc; ++i) {
#ifdef _WIN32
            args.push_back(std::filesystem::path(argv[i]).u8string());
#else
            args.emplace_back(argv[i]);
#endif
        }
        run(parse(args));
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "{\"ok\":false,\"error\":" << quote(error.what()) << "}\n";
        return 2;
    }
}
