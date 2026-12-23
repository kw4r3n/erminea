/* SPDX-License-Identifier: MIT OR Apache-2.0 */
/* Copyright (c) 2026 kw4r3n */
#ifndef ERMINEA_RT_H
#define ERMINEA_RT_H

#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

/*
 * erminea_rt.h — Zero-Dependency Single-Header C11 Host Runtime for Erminea Bundles
 *
 * Designed for sub-100ms C11 ABI compilation without Cargo, `ash`, `serde`, or `vulkan.h`:
 *   1. Exact 40-byte MLIR `_mlir_ciface_` 1D StridedMemRef ABI (static `.o` or dynamic `.so`).
 *   2. Dynamic `dlopen("libvulkan.so.1")` Vulkan 1.3 Compute runner with discrete GPU ranking,
 *      `timestampPeriod` calibration, persistent `DEVICE_LOCAL` GDDR6X/HBM buffer caching,
 *      and monoid workgroup folding (`add`, `min`, `max`, `count`).
 *   3. Single-branch hardware break-even router (`vram_break_even` / `pcie_break_even`).
 */

#include <dlfcn.h>
#include <float.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef __cplusplus
extern "C" {
#endif

#define ERMINEA_SPIRV_MAGIC  0x07230203u
#define ERMINEA_MAX_HOT_COLS 24u
#define ERMINEA_MAX_BINDINGS 28u
#define ERMINEA_MAX_PARAMS   64u
#define ERMINEA_MAX_REDUCES  8u
#define ERMINEA_MAX_KERNELS  32u

typedef struct ErmineaMemRef1D {
    uint32_t *base_ptr;
    uint32_t *data;
    int64_t   offset;
    int64_t   sizes[1];
    int64_t   strides[1];
} ErmineaMemRef1D;

static inline ErmineaMemRef1D erminea_memref_1d(void *raw_words, size_t len_elems) {
    ErmineaMemRef1D m;
    m.base_ptr   = (uint32_t *)raw_words;
    m.data       = (uint32_t *)raw_words;
    m.offset     = 0;
    m.sizes[0]   = (int64_t)len_elems;
    m.strides[0] = 1;
    return m;
}

typedef enum ErmineaReduceOp {
    ERMINEA_REDUCE_NONE  = 0,
    ERMINEA_REDUCE_ADD   = 1,
    ERMINEA_REDUCE_MIN   = 2,
    ERMINEA_REDUCE_MAX   = 3,
    ERMINEA_REDUCE_COUNT = 4
} ErmineaReduceOp;

static inline float erminea_reduce_identity(ErmineaReduceOp op) {
    switch (op) {
        case ERMINEA_REDUCE_MIN: return FLT_MAX;
        case ERMINEA_REDUCE_MAX: return -FLT_MAX;
        default:                return 0.0f;
    }
}

static inline float erminea_reduce_combine(ErmineaReduceOp op, float a, float b) {
    switch (op) {
        case ERMINEA_REDUCE_ADD:
        case ERMINEA_REDUCE_COUNT: return a + b;
        case ERMINEA_REDUCE_MIN:   return (a < b) ? a : b;
        case ERMINEA_REDUCE_MAX:   return (a > b) ? a : b;
        default:                  return 0.0f;
    }
}

typedef enum ErmineaBackendPolicy {
    ERMINEA_BACKEND_AUTO = 0,
    ERMINEA_BACKEND_CPU  = 1,
    ERMINEA_BACKEND_GPU  = 2
} ErmineaBackendPolicy;

typedef struct ErmineaKernelGpuDesc {
    const uint32_t  *spirv_words;
    size_t           spirv_word_count;
    const char      *gpu_entry_name;
    uint32_t         tile_steps;
    uint32_t         gpu_workgroup_size;
    bool             gpu_tree_reduce;
    bool             gpu_single_workgroup;
    ErmineaReduceOp  reduce_op;
    uint32_t         num_reduces;
    ErmineaReduceOp  reduce_ops[ERMINEA_MAX_REDUCES];
    bool             has_col_mutated_mask;
    uint32_t         col_mutated_mask;
} ErmineaKernelGpuDesc;

typedef struct ErmineaBundleSpec {
    const char      *spec_name;
    const char      *kernel_name;
    const char      *cpu_so_path;
    const char      *cpu_ciface_symbol;
    uint32_t         num_hot_columns;
    uint32_t         tile_steps;
    uint32_t         cpu_simd_lanes;
    bool             device_local_vram;
    bool             gpu_dynamic_capacity;
    bool             cpu_dynamic_capacity;
    ErmineaReduceOp   reduce_op;
    size_t           vram_break_even_capacity;
    size_t           pcie_break_even_capacity;
    uint32_t         num_params;
    const uint32_t  *default_param_words;
    uint32_t         num_reduces;
    ErmineaReduceOp  reduce_ops[ERMINEA_MAX_REDUCES];
    uint32_t                    num_kernels;
    const ErmineaKernelGpuDesc *gpu_kernels;
} ErmineaBundleSpec;

typedef struct ErmineaDispatchStats {
    ErmineaBackendPolicy executed_backend;
    bool                used_device_local_vram;
    uint64_t            host_wall_ns;
    double              gpu_kernel_ns;
    double              gpu_e2e_dma_ns;
    double              effective_ns_per_step;
} ErmineaDispatchStats;

/* Minimal self-contained Vulkan 1.3 Compute ABI */
typedef uint32_t ErmineaVkFlags;
typedef uint64_t ErmineaVkDeviceSize;
typedef void    *ErmineaVkHandle;
typedef uint64_t ErmineaVkNonDispatchHandle;
typedef void   (*ErmineaVkVoidFn)(void);

#define ERMINEA_VK_SUCCESS 0
#define ERMINEA_VK_MAKE_VERSION(maj, min, pat) ((((uint32_t)(maj)) << 22) | (((uint32_t)(min)) << 12) | ((uint32_t)(pat)))

enum {
    ERMINEA_VK_STYPE_APPLICATION_INFO             = 0,
    ERMINEA_VK_STYPE_INSTANCE_CREATE_INFO         = 1,
    ERMINEA_VK_STYPE_DEVICE_QUEUE_CREATE_INFO     = 2,
    ERMINEA_VK_STYPE_DEVICE_CREATE_INFO           = 3,
    ERMINEA_VK_STYPE_SUBMIT_INFO                  = 4,
    ERMINEA_VK_STYPE_MEMORY_ALLOCATE_INFO         = 5,
    ERMINEA_VK_STYPE_FENCE_CREATE_INFO            = 8,
    ERMINEA_VK_STYPE_QUERY_POOL_CREATE_INFO       = 9,
    ERMINEA_VK_STYPE_BUFFER_CREATE_INFO           = 12,
    ERMINEA_VK_STYPE_SHADER_MODULE_CREATE_INFO    = 16,
    ERMINEA_VK_STYPE_SHADER_STAGE_CREATE_INFO     = 18,
    ERMINEA_VK_STYPE_COMPUTE_PIPELINE_CREATE_INFO = 29,
    ERMINEA_VK_STYPE_PIPELINE_LAYOUT_CREATE_INFO  = 30,
    ERMINEA_VK_STYPE_DSL_CREATE_INFO              = 32,
    ERMINEA_VK_STYPE_DESC_POOL_CREATE_INFO        = 33,
    ERMINEA_VK_STYPE_DESC_SET_ALLOC_INFO          = 34,
    ERMINEA_VK_STYPE_WRITE_DESC_SET               = 35,
    ERMINEA_VK_STYPE_CMD_POOL_CREATE_INFO         = 39,
    ERMINEA_VK_STYPE_CMD_BUF_ALLOC_INFO           = 40,
    ERMINEA_VK_STYPE_CMD_BUF_BEGIN_INFO           = 42,
    ERMINEA_VK_STYPE_MEMORY_BARRIER               = 46
};

enum {
    ERMINEA_VK_QUEUE_COMPUTE_BIT           = 0x00000002u,
    ERMINEA_VK_MEM_DEVICE_LOCAL_BIT        = 0x00000001u,
    ERMINEA_VK_MEM_HOST_VISIBLE_BIT        = 0x00000002u,
    ERMINEA_VK_MEM_HOST_COHERENT_BIT       = 0x00000004u,
    ERMINEA_VK_MEM_HOST_CACHED_BIT         = 0x00000008u,
    ERMINEA_VK_BUF_TRANSFER_SRC_BIT        = 0x00000001u,
    ERMINEA_VK_BUF_TRANSFER_DST_BIT        = 0x00000002u,
    ERMINEA_VK_BUF_STORAGE_BUFFER_BIT      = 0x00000020u,
    ERMINEA_VK_DESC_TYPE_STORAGE_BUFFER    = 7u,
    ERMINEA_VK_SHADER_STAGE_COMPUTE_BIT    = 0x00000020u,
    ERMINEA_VK_PIPELINE_BIND_COMPUTE       = 1u,
    ERMINEA_VK_CMD_POOL_RESET_BUFFER_BIT   = 0x00000002u,
    ERMINEA_VK_CMD_BUF_ONE_TIME_SUBMIT_BIT = 0x00000001u,
    ERMINEA_VK_QUERY_TYPE_TIMESTAMP        = 2u,
    ERMINEA_VK_QUERY_RESULT_64_WAIT        = 0x00000003u,
    ERMINEA_VK_STAGE_TOP_OF_PIPE_BIT       = 0x00000001u,
    ERMINEA_VK_STAGE_COMPUTE_SHADER_BIT    = 0x00000800u,
    ERMINEA_VK_STAGE_TRANSFER_BIT          = 0x00001000u,
    ERMINEA_VK_STAGE_BOTTOM_OF_PIPE_BIT    = 0x00002000u,
    ERMINEA_VK_STAGE_HOST_BIT              = 0x00004000u,
    ERMINEA_VK_ACCESS_SHADER_READ_BIT      = 0x00000020u,
    ERMINEA_VK_ACCESS_SHADER_WRITE_BIT     = 0x00000040u,
    ERMINEA_VK_ACCESS_TRANSFER_READ_BIT    = 0x00000800u,
    ERMINEA_VK_ACCESS_TRANSFER_WRITE_BIT   = 0x00001000u,
    ERMINEA_VK_ACCESS_HOST_READ_BIT        = 0x00002000u
};

typedef struct {
    uint32_t    sType;
    const void *pNext;
    const char *pApplicationName;
    uint32_t    applicationVersion;
    const char *pEngineName;
    uint32_t    engineVersion;
    uint32_t    apiVersion;
} ErmineaVkAppInfo;

typedef struct {
    uint32_t               sType;
    const void            *pNext;
    ErmineaVkFlags          flags;
    const ErmineaVkAppInfo *pApplicationInfo;
    uint32_t               enabledLayerCount;
    const char * const    *ppEnabledLayerNames;
    uint32_t               enabledExtensionCount;
    const char * const    *ppEnabledExtensionNames;
} ErmineaVkInstanceCreateInfo;

typedef struct {
    ErmineaVkFlags queueFlags;
    uint32_t      queueCount;
    uint32_t      timestampValidBits;
    uint32_t      minImageTransferGranularity[3];
} ErmineaVkQueueFamilyProps;

typedef struct {
    ErmineaVkFlags propertyFlags;
    uint32_t      heapIndex;
} ErmineaVkMemoryType;

typedef struct {
    ErmineaVkDeviceSize size;
    ErmineaVkFlags      flags;
} ErmineaVkMemoryHeap;

typedef struct {
    uint32_t           memoryTypeCount;
    ErmineaVkMemoryType memoryTypes[32];
    uint32_t           memoryHeapCount;
    ErmineaVkMemoryHeap memoryHeaps[16];
} ErmineaVkPhysDevMemProps;

typedef struct {
    ErmineaVkDeviceSize size;
    ErmineaVkDeviceSize alignment;
    uint32_t           memoryTypeBits;
} ErmineaVkMemoryRequirements;

typedef struct {
    uint32_t      sType;
    const void   *pNext;
    ErmineaVkFlags flags;
    uint32_t      queueFamilyIndex;
    uint32_t      queueCount;
    const float  *pQueuePriorities;
} ErmineaVkDeviceQueueCreateInfo;

typedef struct {
    uint32_t                             sType;
    const void                          *pNext;
    ErmineaVkFlags                        flags;
    uint32_t                             queueCreateInfoCount;
    const ErmineaVkDeviceQueueCreateInfo *pQueueCreateInfos;
    uint32_t                             enabledLayerCount;
    const char * const                  *ppEnabledLayerNames;
    uint32_t                             enabledExtensionCount;
    const char * const                  *ppEnabledExtensionNames;
    const void                          *pEnabledFeatures;
} ErmineaVkDeviceCreateInfo;

typedef struct {
    uint32_t      sType;
    const void   *pNext;
    ErmineaVkFlags flags;
    uint32_t      queueFamilyIndex;
} ErmineaVkCmdPoolCreateInfo;

typedef struct {
    uint32_t                  sType;
    const void               *pNext;
    ErmineaVkNonDispatchHandle commandPool;
    uint32_t                  level;
    uint32_t                  commandBufferCount;
} ErmineaVkCmdBufAllocInfo;

typedef struct {
    uint32_t      sType;
    const void   *pNext;
    ErmineaVkFlags flags;
    const void   *pInheritanceInfo;
} ErmineaVkCmdBufBeginInfo;

typedef struct {
    uint32_t      sType;
    const void   *pNext;
    ErmineaVkFlags flags;
} ErmineaVkFenceCreateInfo;

typedef struct {
    uint32_t      sType;
    const void   *pNext;
    ErmineaVkFlags flags;
    uint32_t      queryType;
    uint32_t      queryCount;
    ErmineaVkFlags pipelineStatistics;
} ErmineaVkQueryPoolCreateInfo;

typedef struct {
    uint32_t           sType;
    const void        *pNext;
    ErmineaVkFlags      flags;
    ErmineaVkDeviceSize size;
    ErmineaVkFlags      usage;
    uint32_t           sharingMode;
    uint32_t           queueFamilyIndexCount;
    const uint32_t    *pQueueFamilyIndices;
} ErmineaVkBufferCreateInfo;

typedef struct {
    uint32_t           sType;
    const void        *pNext;
    ErmineaVkDeviceSize allocationSize;
    uint32_t           memoryTypeIndex;
} ErmineaVkMemoryAllocInfo;

typedef struct {
    ErmineaVkDeviceSize srcOffset;
    ErmineaVkDeviceSize dstOffset;
    ErmineaVkDeviceSize size;
} ErmineaVkBufferCopy;

typedef struct {
    uint32_t      sType;
    const void   *pNext;
    ErmineaVkFlags srcAccessMask;
    ErmineaVkFlags dstAccessMask;
} ErmineaVkMemoryBarrier;

typedef struct {
    uint32_t        sType;
    const void     *pNext;
    ErmineaVkFlags   flags;
    size_t          codeSize;
    const uint32_t *pCode;
} ErmineaVkShaderModuleCreateInfo;

typedef struct {
    uint32_t      binding;
    uint32_t      descriptorType;
    uint32_t      descriptorCount;
    ErmineaVkFlags stageFlags;
    const void   *pImmutableSamplers;
} ErmineaVkDslBinding;

typedef struct {
    uint32_t                  sType;
    const void               *pNext;
    ErmineaVkFlags             flags;
    uint32_t                  bindingCount;
    const ErmineaVkDslBinding *pBindings;
} ErmineaVkDslCreateInfo;

typedef struct {
    uint32_t                         sType;
    const void                      *pNext;
    ErmineaVkFlags                    flags;
    uint32_t                         setLayoutCount;
    const ErmineaVkNonDispatchHandle *pSetLayouts;
    uint32_t                         pushConstantRangeCount;
    const void                      *pPushConstantRanges;
} ErmineaVkPipelineLayoutCreateInfo;

typedef struct {
    uint32_t                  sType;
    const void               *pNext;
    ErmineaVkFlags             flags;
    ErmineaVkFlags             stage;
    ErmineaVkNonDispatchHandle module;
    const char               *pName;
    const void               *pSpecializationInfo;
} ErmineaVkShaderStageCreateInfo;

typedef struct {
    uint32_t                      sType;
    const void                   *pNext;
    ErmineaVkFlags                 flags;
    ErmineaVkShaderStageCreateInfo stage;
    ErmineaVkNonDispatchHandle     layout;
    ErmineaVkNonDispatchHandle     basePipelineHandle;
    int32_t                       basePipelineIndex;
} ErmineaVkComputePipelineCreateInfo;

typedef struct {
    uint32_t type;
    uint32_t descriptorCount;
} ErmineaVkDescPoolSize;

typedef struct {
    uint32_t                    sType;
    const void                 *pNext;
    ErmineaVkFlags               flags;
    uint32_t                    maxSets;
    uint32_t                    poolSizeCount;
    const ErmineaVkDescPoolSize *pPoolSizes;
} ErmineaVkDescPoolCreateInfo;

typedef struct {
    uint32_t                         sType;
    const void                      *pNext;
    ErmineaVkNonDispatchHandle        descriptorPool;
    uint32_t                         descriptorSetCount;
    const ErmineaVkNonDispatchHandle *pSetLayouts;
} ErmineaVkDescSetAllocInfo;

typedef struct {
    ErmineaVkNonDispatchHandle buffer;
    ErmineaVkDeviceSize        offset;
    ErmineaVkDeviceSize        range;
} ErmineaVkDescBufferInfo;

typedef struct {
    uint32_t                      sType;
    const void                   *pNext;
    ErmineaVkNonDispatchHandle     dstSet;
    uint32_t                      dstBinding;
    uint32_t                      dstArrayElement;
    uint32_t                      descriptorCount;
    uint32_t                      descriptorType;
    const void                   *pImageInfo;
    const ErmineaVkDescBufferInfo *pBufferInfo;
    const void                   *pTexelBufferView;
} ErmineaVkWriteDescSet;

typedef struct {
    uint32_t                         sType;
    const void                      *pNext;
    uint32_t                         waitSemaphoreCount;
    const ErmineaVkNonDispatchHandle *pWaitSemaphores;
    const ErmineaVkFlags             *pWaitDstStageMask;
    uint32_t                         commandBufferCount;
    const ErmineaVkHandle            *pCommandBuffers;
    uint32_t                         signalSemaphoreCount;
    const ErmineaVkNonDispatchHandle *pSignalSemaphores;
} ErmineaVkSubmitInfo;

typedef struct ErmineaVkDispatchTable {
    ErmineaVkVoidFn (*GetInstanceProcAddr)(ErmineaVkHandle, const char *);
    int32_t (*CreateInstance)(const ErmineaVkInstanceCreateInfo *, const void *, ErmineaVkHandle *);
    void    (*DestroyInstance)(ErmineaVkHandle, const void *);
    int32_t (*EnumeratePhysicalDevices)(ErmineaVkHandle, uint32_t *, ErmineaVkHandle *);
    void    (*GetPhysicalDeviceProperties)(ErmineaVkHandle, void *);
    void    (*GetPhysicalDeviceQueueFamilyProperties)(ErmineaVkHandle, uint32_t *, ErmineaVkQueueFamilyProps *);
    void    (*GetPhysicalDeviceMemoryProperties)(ErmineaVkHandle, ErmineaVkPhysDevMemProps *);
    int32_t (*CreateDevice)(ErmineaVkHandle, const ErmineaVkDeviceCreateInfo *, const void *, ErmineaVkHandle *);
    void    (*DestroyDevice)(ErmineaVkHandle, const void *);
    void    (*GetDeviceQueue)(ErmineaVkHandle, uint32_t, uint32_t, ErmineaVkHandle *);
    int32_t (*DeviceWaitIdle)(ErmineaVkHandle);
    int32_t (*CreateBuffer)(ErmineaVkHandle, const ErmineaVkBufferCreateInfo *, const void *, ErmineaVkNonDispatchHandle *);
    void    (*DestroyBuffer)(ErmineaVkHandle, ErmineaVkNonDispatchHandle, const void *);
    void    (*GetBufferMemoryRequirements)(ErmineaVkHandle, ErmineaVkNonDispatchHandle, ErmineaVkMemoryRequirements *);
    int32_t (*AllocateMemory)(ErmineaVkHandle, const ErmineaVkMemoryAllocInfo *, const void *, ErmineaVkNonDispatchHandle *);
    void    (*FreeMemory)(ErmineaVkHandle, ErmineaVkNonDispatchHandle, const void *);
    int32_t (*BindBufferMemory)(ErmineaVkHandle, ErmineaVkNonDispatchHandle, ErmineaVkNonDispatchHandle, ErmineaVkDeviceSize);
    int32_t (*MapMemory)(ErmineaVkHandle, ErmineaVkNonDispatchHandle, ErmineaVkDeviceSize, ErmineaVkDeviceSize, ErmineaVkFlags, void **);
    void    (*UnmapMemory)(ErmineaVkHandle, ErmineaVkNonDispatchHandle);
    int32_t (*CreateShaderModule)(ErmineaVkHandle, const ErmineaVkShaderModuleCreateInfo *, const void *, ErmineaVkNonDispatchHandle *);
    void    (*DestroyShaderModule)(ErmineaVkHandle, ErmineaVkNonDispatchHandle, const void *);
    int32_t (*CreateDescriptorSetLayout)(ErmineaVkHandle, const ErmineaVkDslCreateInfo *, const void *, ErmineaVkNonDispatchHandle *);
    void    (*DestroyDescriptorSetLayout)(ErmineaVkHandle, ErmineaVkNonDispatchHandle, const void *);
    int32_t (*CreatePipelineLayout)(ErmineaVkHandle, const ErmineaVkPipelineLayoutCreateInfo *, const void *, ErmineaVkNonDispatchHandle *);
    void    (*DestroyPipelineLayout)(ErmineaVkHandle, ErmineaVkNonDispatchHandle, const void *);
    int32_t (*CreateComputePipelines)(ErmineaVkHandle, ErmineaVkNonDispatchHandle, uint32_t, const ErmineaVkComputePipelineCreateInfo *, const void *, ErmineaVkNonDispatchHandle *);
    void    (*DestroyPipeline)(ErmineaVkHandle, ErmineaVkNonDispatchHandle, const void *);
    int32_t (*CreateDescriptorPool)(ErmineaVkHandle, const ErmineaVkDescPoolCreateInfo *, const void *, ErmineaVkNonDispatchHandle *);
    void    (*DestroyDescriptorPool)(ErmineaVkHandle, ErmineaVkNonDispatchHandle, const void *);
    int32_t (*AllocateDescriptorSets)(ErmineaVkHandle, const ErmineaVkDescSetAllocInfo *, ErmineaVkNonDispatchHandle *);
    void    (*UpdateDescriptorSets)(ErmineaVkHandle, uint32_t, const ErmineaVkWriteDescSet *, uint32_t, const void *);
    int32_t (*CreateCommandPool)(ErmineaVkHandle, const ErmineaVkCmdPoolCreateInfo *, const void *, ErmineaVkNonDispatchHandle *);
    void    (*DestroyCommandPool)(ErmineaVkHandle, ErmineaVkNonDispatchHandle, const void *);
    int32_t (*AllocateCommandBuffers)(ErmineaVkHandle, const ErmineaVkCmdBufAllocInfo *, ErmineaVkHandle *);
    int32_t (*ResetCommandBuffer)(ErmineaVkHandle, ErmineaVkFlags);
    int32_t (*BeginCommandBuffer)(ErmineaVkHandle, const ErmineaVkCmdBufBeginInfo *);
    int32_t (*EndCommandBuffer)(ErmineaVkHandle);
    void    (*CmdCopyBuffer)(ErmineaVkHandle, ErmineaVkNonDispatchHandle, ErmineaVkNonDispatchHandle, uint32_t, const ErmineaVkBufferCopy *);
    void    (*CmdFillBuffer)(ErmineaVkHandle, ErmineaVkNonDispatchHandle, ErmineaVkDeviceSize, ErmineaVkDeviceSize, uint32_t);
    void    (*CmdPipelineBarrier)(ErmineaVkHandle, ErmineaVkFlags, ErmineaVkFlags, ErmineaVkFlags, uint32_t, const ErmineaVkMemoryBarrier *, uint32_t, const void *, uint32_t, const void *);
    void    (*CmdBindPipeline)(ErmineaVkHandle, uint32_t, ErmineaVkNonDispatchHandle);
    void    (*CmdBindDescriptorSets)(ErmineaVkHandle, uint32_t, ErmineaVkNonDispatchHandle, uint32_t, uint32_t, const ErmineaVkNonDispatchHandle *, uint32_t, const uint32_t *);
    void    (*CmdDispatch)(ErmineaVkHandle, uint32_t, uint32_t, uint32_t);
    void    (*CmdResetQueryPool)(ErmineaVkHandle, ErmineaVkNonDispatchHandle, uint32_t, uint32_t);
    void    (*CmdWriteTimestamp)(ErmineaVkHandle, ErmineaVkFlags, ErmineaVkNonDispatchHandle, uint32_t);
    int32_t (*CreateFence)(ErmineaVkHandle, const ErmineaVkFenceCreateInfo *, const void *, ErmineaVkNonDispatchHandle *);
    void    (*DestroyFence)(ErmineaVkHandle, ErmineaVkNonDispatchHandle, const void *);
    int32_t (*ResetFences)(ErmineaVkHandle, uint32_t, const ErmineaVkNonDispatchHandle *);
    int32_t (*WaitForFences)(ErmineaVkHandle, uint32_t, const ErmineaVkNonDispatchHandle *, uint32_t, uint64_t);
    int32_t (*QueueSubmit)(ErmineaVkHandle, uint32_t, const ErmineaVkSubmitInfo *, ErmineaVkNonDispatchHandle);
    int32_t (*CreateQueryPool)(ErmineaVkHandle, const ErmineaVkQueryPoolCreateInfo *, const void *, ErmineaVkNonDispatchHandle *);
    void    (*DestroyQueryPool)(ErmineaVkHandle, ErmineaVkNonDispatchHandle, const void *);
    int32_t (*GetQueryPoolResults)(ErmineaVkHandle, ErmineaVkNonDispatchHandle, uint32_t, uint32_t, size_t, void *, ErmineaVkDeviceSize, ErmineaVkFlags);
} ErmineaVkDispatchTable;

/* Persistent cached GPU buffer pool for zero-allocation repeated dispatches at capacity `N` */
typedef struct ErmineaGpuBufferCache {
    size_t                    cached_capacity;
    uint32_t                  cached_max_tiles;
    bool                      all_dev_local;
    ErmineaVkNonDispatchHandle desc_pool;
    ErmineaVkNonDispatchHandle desc_set;
    ErmineaVkNonDispatchHandle stg_buf[ERMINEA_MAX_BINDINGS];
    ErmineaVkNonDispatchHandle stg_mem[ERMINEA_MAX_BINDINGS];
    ErmineaVkNonDispatchHandle dev_buf[ERMINEA_MAX_BINDINGS];
    ErmineaVkNonDispatchHandle dev_mem[ERMINEA_MAX_BINDINGS];
    void                     *mapped[ERMINEA_MAX_BINDINGS];
    ErmineaVkDeviceSize        sizes[ERMINEA_MAX_BINDINGS];
} ErmineaGpuBufferCache;

typedef struct ErmineaRuntime {
    void                     *cpu_dl_handle;
    void                     *cpu_fn_ptr;
    void                     *vk_loader_handle;
    bool                      gpu_ready;
    bool                      gpu_probed;
    bool                      gpu_has_timestamps;
    uint32_t                  gpu_device_type;
    bool                      gpu_is_software;
    uint32_t                  gpu_timestamp_valid_bits;
    char                      gpu_device_name[256];
    float                     gpu_timestamp_period_ns;
    ErmineaVkHandle            vk_instance;
    ErmineaVkHandle            vk_phys_dev;
    ErmineaVkHandle            vk_device;
    ErmineaVkHandle            vk_queue;
    ErmineaVkHandle            vk_cmd_buf;
    ErmineaVkNonDispatchHandle vk_cmd_pool;
    ErmineaVkNonDispatchHandle vk_fence;
    ErmineaVkNonDispatchHandle vk_query_pool;
    ErmineaVkNonDispatchHandle vk_shader_mod;
    ErmineaVkNonDispatchHandle vk_dsl;
    ErmineaVkNonDispatchHandle vk_pipe_layout;
    ErmineaVkNonDispatchHandle vk_pipeline;
    ErmineaVkNonDispatchHandle vk_kernel_shader_mods[ERMINEA_MAX_KERNELS];
    ErmineaVkNonDispatchHandle vk_kernel_pipelines[ERMINEA_MAX_KERNELS];
    ErmineaVkPhysDevMemProps   vk_mem_props;
    ErmineaVkDispatchTable     vk;
    ErmineaGpuBufferCache      cache;
    ErmineaBundleSpec          spec;
    uint32_t                  param_words[ERMINEA_MAX_PARAMS];
} ErmineaRuntime;

static inline uint64_t erminea_now_ns(void) {
    struct timespec ts;
#if defined(CLOCK_MONOTONIC)
    clock_gettime(CLOCK_MONOTONIC, &ts);
#elif defined(TIME_UTC)
    timespec_get(&ts, TIME_UTC);
#else
    ts.tv_sec = 0;
    ts.tv_nsec = 0;
#endif
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

#define ERMINEA_CALL_CIFACE(PARAMS, CALL_ARGS) do { \
    void (*f_) PARAMS; \
    memcpy((void *)&f_, (const void *)&fn, sizeof(f_)); \
    f_ CALL_ARGS; \
    return 0; \
} while (0)

static inline int erminea_invoke_ciface(void *fn, ErmineaMemRef1D *args, uint32_t total_args) {
    typedef ErmineaMemRef1D *P;
    switch (total_args) {
        case 2:  ERMINEA_CALL_CIFACE((P,P), (&args[0], &args[1]));
        case 3:  ERMINEA_CALL_CIFACE((P,P,P), (&args[0], &args[1], &args[2]));
        case 4:  ERMINEA_CALL_CIFACE((P,P,P,P), (&args[0], &args[1], &args[2], &args[3]));
        case 5:  ERMINEA_CALL_CIFACE((P,P,P,P,P), (&args[0], &args[1], &args[2], &args[3], &args[4]));
        case 6:  ERMINEA_CALL_CIFACE((P,P,P,P,P,P), (&args[0], &args[1], &args[2], &args[3], &args[4], &args[5]));
        case 7:  ERMINEA_CALL_CIFACE((P,P,P,P,P,P,P), (&args[0], &args[1], &args[2], &args[3], &args[4], &args[5], &args[6]));
        case 8:  ERMINEA_CALL_CIFACE((P,P,P,P,P,P,P,P), (&args[0], &args[1], &args[2], &args[3], &args[4], &args[5], &args[6], &args[7]));
        case 9:  ERMINEA_CALL_CIFACE((P,P,P,P,P,P,P,P,P), (&args[0], &args[1], &args[2], &args[3], &args[4], &args[5], &args[6], &args[7], &args[8]));
        case 10: ERMINEA_CALL_CIFACE((P,P,P,P,P,P,P,P,P,P), (&args[0], &args[1], &args[2], &args[3], &args[4], &args[5], &args[6], &args[7], &args[8], &args[9]));
        case 11: ERMINEA_CALL_CIFACE((P,P,P,P,P,P,P,P,P,P,P), (&args[0], &args[1], &args[2], &args[3], &args[4], &args[5], &args[6], &args[7], &args[8], &args[9], &args[10]));
        case 12: ERMINEA_CALL_CIFACE((P,P,P,P,P,P,P,P,P,P,P,P), (&args[0], &args[1], &args[2], &args[3], &args[4], &args[5], &args[6], &args[7], &args[8], &args[9], &args[10], &args[11]));
        case 13: ERMINEA_CALL_CIFACE((P,P,P,P,P,P,P,P,P,P,P,P,P), (&args[0], &args[1], &args[2], &args[3], &args[4], &args[5], &args[6], &args[7], &args[8], &args[9], &args[10], &args[11], &args[12]));
        case 14: ERMINEA_CALL_CIFACE((P,P,P,P,P,P,P,P,P,P,P,P,P,P), (&args[0], &args[1], &args[2], &args[3], &args[4], &args[5], &args[6], &args[7], &args[8], &args[9], &args[10], &args[11], &args[12], &args[13]));
        case 15: ERMINEA_CALL_CIFACE((P,P,P,P,P,P,P,P,P,P,P,P,P,P,P), (&args[0], &args[1], &args[2], &args[3], &args[4], &args[5], &args[6], &args[7], &args[8], &args[9], &args[10], &args[11], &args[12], &args[13], &args[14]));
        case 16: ERMINEA_CALL_CIFACE((P,P,P,P,P,P,P,P,P,P,P,P,P,P,P,P), (&args[0], &args[1], &args[2], &args[3], &args[4], &args[5], &args[6], &args[7], &args[8], &args[9], &args[10], &args[11], &args[12], &args[13], &args[14], &args[15]));
        case 17: ERMINEA_CALL_CIFACE((P,P,P,P,P,P,P,P,P,P,P,P,P,P,P,P,P), (&args[0], &args[1], &args[2], &args[3], &args[4], &args[5], &args[6], &args[7], &args[8], &args[9], &args[10], &args[11], &args[12], &args[13], &args[14], &args[15], &args[16]));
        case 18: ERMINEA_CALL_CIFACE((P,P,P,P,P,P,P,P,P,P,P,P,P,P,P,P,P,P), (&args[0], &args[1], &args[2], &args[3], &args[4], &args[5], &args[6], &args[7], &args[8], &args[9], &args[10], &args[11], &args[12], &args[13], &args[14], &args[15], &args[16], &args[17]));
        case 19: ERMINEA_CALL_CIFACE((P,P,P,P,P,P,P,P,P,P,P,P,P,P,P,P,P,P,P), (&args[0], &args[1], &args[2], &args[3], &args[4], &args[5], &args[6], &args[7], &args[8], &args[9], &args[10], &args[11], &args[12], &args[13], &args[14], &args[15], &args[16], &args[17], &args[18]));
        case 20: ERMINEA_CALL_CIFACE((P,P,P,P,P,P,P,P,P,P,P,P,P,P,P,P,P,P,P,P), (&args[0], &args[1], &args[2], &args[3], &args[4], &args[5], &args[6], &args[7], &args[8], &args[9], &args[10], &args[11], &args[12], &args[13], &args[14], &args[15], &args[16], &args[17], &args[18], &args[19]));
        case 21: ERMINEA_CALL_CIFACE((P,P,P,P,P,P,P,P,P,P,P,P,P,P,P,P,P,P,P,P,P), (&args[0], &args[1], &args[2], &args[3], &args[4], &args[5], &args[6], &args[7], &args[8], &args[9], &args[10], &args[11], &args[12], &args[13], &args[14], &args[15], &args[16], &args[17], &args[18], &args[19], &args[20]));
        case 22: ERMINEA_CALL_CIFACE((P,P,P,P,P,P,P,P,P,P,P,P,P,P,P,P,P,P,P,P,P,P), (&args[0], &args[1], &args[2], &args[3], &args[4], &args[5], &args[6], &args[7], &args[8], &args[9], &args[10], &args[11], &args[12], &args[13], &args[14], &args[15], &args[16], &args[17], &args[18], &args[19], &args[20], &args[21]));
        case 23: ERMINEA_CALL_CIFACE((P,P,P,P,P,P,P,P,P,P,P,P,P,P,P,P,P,P,P,P,P,P,P), (&args[0], &args[1], &args[2], &args[3], &args[4], &args[5], &args[6], &args[7], &args[8], &args[9], &args[10], &args[11], &args[12], &args[13], &args[14], &args[15], &args[16], &args[17], &args[18], &args[19], &args[20], &args[21], &args[22]));
        case 24: ERMINEA_CALL_CIFACE((P,P,P,P,P,P,P,P,P,P,P,P,P,P,P,P,P,P,P,P,P,P,P,P), (&args[0], &args[1], &args[2], &args[3], &args[4], &args[5], &args[6], &args[7], &args[8], &args[9], &args[10], &args[11], &args[12], &args[13], &args[14], &args[15], &args[16], &args[17], &args[18], &args[19], &args[20], &args[21], &args[22], &args[23]));
        case 25: ERMINEA_CALL_CIFACE((P,P,P,P,P,P,P,P,P,P,P,P,P,P,P,P,P,P,P,P,P,P,P,P,P), (&args[0], &args[1], &args[2], &args[3], &args[4], &args[5], &args[6], &args[7], &args[8], &args[9], &args[10], &args[11], &args[12], &args[13], &args[14], &args[15], &args[16], &args[17], &args[18], &args[19], &args[20], &args[21], &args[22], &args[23], &args[24]));
        case 26: ERMINEA_CALL_CIFACE((P,P,P,P,P,P,P,P,P,P,P,P,P,P,P,P,P,P,P,P,P,P,P,P,P,P), (&args[0], &args[1], &args[2], &args[3], &args[4], &args[5], &args[6], &args[7], &args[8], &args[9], &args[10], &args[11], &args[12], &args[13], &args[14], &args[15], &args[16], &args[17], &args[18], &args[19], &args[20], &args[21], &args[22], &args[23], &args[24], &args[25]));
        default: return -1;
    }
}

#undef ERMINEA_CALL_CIFACE

static inline uint32_t erminea_vk_device_rank(uint32_t dev_type) {
    switch (dev_type) {
        case 2u: return 4u; /* DISCRETE_GPU */
        case 1u: return 3u; /* INTEGRATED_GPU */
        case 3u: return 2u; /* VIRTUAL_GPU */
        case 4u: return 1u; /* CPU (llvmpipe) */
        default: return 0u;
    }
}

static inline bool erminea_find_mem_type(
    const ErmineaVkPhysDevMemProps *mp,
    uint32_t type_bits,
    ErmineaVkFlags required,
    ErmineaVkFlags excluded,
    uint32_t *out_idx
) {
    for (uint32_t i = 0; i < mp->memoryTypeCount; ++i) {
        if ((type_bits & (1u << i)) != 0) {
            ErmineaVkFlags f = mp->memoryTypes[i].propertyFlags;
            if (((f & required) == required) && ((f & excluded) == 0)) {
                *out_idx = i;
                return true;
            }
        }
    }
    return false;
}

#define ERMINEA_LOAD_VK(inst, field, sym_str) do { \
    ErmineaVkVoidFn fp_ = rt->vk.GetInstanceProcAddr((inst), (sym_str)); \
    if (!fp_) return false; \
    memcpy((void *)&rt->vk.field, (const void *)&fp_, sizeof(fp_)); \
} while (0)

static inline bool erminea_vk_alloc_buf(
    const ErmineaRuntime *rt,
    ErmineaVkDeviceSize size,
    uint32_t usage,
    uint32_t req_flags,
    uint32_t forbid_flags,
    ErmineaVkNonDispatchHandle *out_buf,
    ErmineaVkNonDispatchHandle *out_mem
) {
    ErmineaVkBufferCreateInfo bci = {
        .sType = ERMINEA_VK_STYPE_BUFFER_CREATE_INFO,
        .size = size,
        .usage = usage,
        .sharingMode = 0
    };
    if (rt->vk.CreateBuffer(rt->vk_device, &bci, NULL, out_buf) != ERMINEA_VK_SUCCESS) return false;
    ErmineaVkMemoryRequirements req;
    rt->vk.GetBufferMemoryRequirements(rt->vk_device, *out_buf, &req);
    uint32_t mtype = 0;
    if (!erminea_find_mem_type(&rt->vk_mem_props, req.memoryTypeBits, req_flags, forbid_flags, &mtype)) {
        rt->vk.DestroyBuffer(rt->vk_device, *out_buf, NULL);
        *out_buf = 0;
        return false;
    }
    ErmineaVkMemoryAllocInfo mai = {
        .sType = ERMINEA_VK_STYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = req.size,
        .memoryTypeIndex = mtype
    };
    if (rt->vk.AllocateMemory(rt->vk_device, &mai, NULL, out_mem) != ERMINEA_VK_SUCCESS ||
        rt->vk.BindBufferMemory(rt->vk_device, *out_buf, *out_mem, 0) != ERMINEA_VK_SUCCESS) {
        if (*out_mem) { rt->vk.FreeMemory(rt->vk_device, *out_mem, NULL); *out_mem = 0; }
        rt->vk.DestroyBuffer(rt->vk_device, *out_buf, NULL);
        *out_buf = 0;
        return false;
    }
    return true;
}

static inline void erminea_vk_barrier(
    const ErmineaRuntime *rt,
    uint32_t src_stage,
    uint32_t dst_stage,
    uint32_t src_access,
    uint32_t dst_access
) {
    ErmineaVkMemoryBarrier b = {
        .sType = ERMINEA_VK_STYPE_MEMORY_BARRIER,
        .srcAccessMask = src_access,
        .dstAccessMask = dst_access
    };
    rt->vk.CmdPipelineBarrier(rt->vk_cmd_buf, src_stage, dst_stage, 0, 1, &b, 0, NULL, 0, NULL);
}

static inline bool erminea_init_vulkan_pipeline(ErmineaRuntime *rt) {
    if (rt->spec.num_kernels == 0u || rt->spec.gpu_kernels == NULL ||
        rt->spec.num_kernels > ERMINEA_MAX_KERNELS) {
        return false;
    }
    bool any_valid = false;
    for (uint32_t k = 0; k < rt->spec.num_kernels; ++k) {
        const ErmineaKernelGpuDesc *kd = &rt->spec.gpu_kernels[k];
        if (!kd->spirv_words && kd->spirv_word_count == 0u) continue;
        if (!kd->spirv_words || kd->spirv_word_count < 5u ||
            kd->spirv_words[0] != ERMINEA_SPIRV_MAGIC) {
            return false;
        }
        any_valid = true;
    }
    if (!any_valid) return false;
    rt->vk_loader_handle = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!rt->vk_loader_handle) return false;

    void *gipa = dlsym(rt->vk_loader_handle, "vkGetInstanceProcAddr");
    if (!gipa) return false;
    memcpy((void *)&rt->vk.GetInstanceProcAddr, (const void *)&gipa, sizeof(gipa));

    ERMINEA_LOAD_VK(NULL, CreateInstance, "vkCreateInstance");

    ErmineaVkAppInfo app = {
        .sType = ERMINEA_VK_STYPE_APPLICATION_INFO,
        .pApplicationName = "erminea-c11-rt",
        .apiVersion = ERMINEA_VK_MAKE_VERSION(1, 3, 0)
    };
    ErmineaVkInstanceCreateInfo ici = {
        .sType = ERMINEA_VK_STYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app
    };
    if (rt->vk.CreateInstance(&ici, NULL, &rt->vk_instance) != ERMINEA_VK_SUCCESS) {
        app.apiVersion = ERMINEA_VK_MAKE_VERSION(1, 1, 0);
        if (rt->vk.CreateInstance(&ici, NULL, &rt->vk_instance) != ERMINEA_VK_SUCCESS) {
            return false;
        }
    }

    ERMINEA_LOAD_VK(rt->vk_instance, DestroyInstance, "vkDestroyInstance");
    ERMINEA_LOAD_VK(rt->vk_instance, EnumeratePhysicalDevices, "vkEnumeratePhysicalDevices");
    ERMINEA_LOAD_VK(rt->vk_instance, GetPhysicalDeviceProperties, "vkGetPhysicalDeviceProperties");
    ERMINEA_LOAD_VK(rt->vk_instance, GetPhysicalDeviceQueueFamilyProperties, "vkGetPhysicalDeviceQueueFamilyProperties");
    ERMINEA_LOAD_VK(rt->vk_instance, GetPhysicalDeviceMemoryProperties, "vkGetPhysicalDeviceMemoryProperties");
    ERMINEA_LOAD_VK(rt->vk_instance, CreateDevice, "vkCreateDevice");
    ERMINEA_LOAD_VK(rt->vk_instance, DestroyDevice, "vkDestroyDevice");
    ERMINEA_LOAD_VK(rt->vk_instance, GetDeviceQueue, "vkGetDeviceQueue");
    ERMINEA_LOAD_VK(rt->vk_instance, DeviceWaitIdle, "vkDeviceWaitIdle");
    ERMINEA_LOAD_VK(rt->vk_instance, CreateBuffer, "vkCreateBuffer");
    ERMINEA_LOAD_VK(rt->vk_instance, DestroyBuffer, "vkDestroyBuffer");
    ERMINEA_LOAD_VK(rt->vk_instance, GetBufferMemoryRequirements, "vkGetBufferMemoryRequirements");
    ERMINEA_LOAD_VK(rt->vk_instance, AllocateMemory, "vkAllocateMemory");
    ERMINEA_LOAD_VK(rt->vk_instance, FreeMemory, "vkFreeMemory");
    ERMINEA_LOAD_VK(rt->vk_instance, BindBufferMemory, "vkBindBufferMemory");
    ERMINEA_LOAD_VK(rt->vk_instance, MapMemory, "vkMapMemory");
    ERMINEA_LOAD_VK(rt->vk_instance, UnmapMemory, "vkUnmapMemory");
    ERMINEA_LOAD_VK(rt->vk_instance, CreateShaderModule, "vkCreateShaderModule");
    ERMINEA_LOAD_VK(rt->vk_instance, DestroyShaderModule, "vkDestroyShaderModule");
    ERMINEA_LOAD_VK(rt->vk_instance, CreateDescriptorSetLayout, "vkCreateDescriptorSetLayout");
    ERMINEA_LOAD_VK(rt->vk_instance, DestroyDescriptorSetLayout, "vkDestroyDescriptorSetLayout");
    ERMINEA_LOAD_VK(rt->vk_instance, CreatePipelineLayout, "vkCreatePipelineLayout");
    ERMINEA_LOAD_VK(rt->vk_instance, DestroyPipelineLayout, "vkDestroyPipelineLayout");
    ERMINEA_LOAD_VK(rt->vk_instance, CreateComputePipelines, "vkCreateComputePipelines");
    ERMINEA_LOAD_VK(rt->vk_instance, DestroyPipeline, "vkDestroyPipeline");
    ERMINEA_LOAD_VK(rt->vk_instance, CreateDescriptorPool, "vkCreateDescriptorPool");
    ERMINEA_LOAD_VK(rt->vk_instance, DestroyDescriptorPool, "vkDestroyDescriptorPool");
    ERMINEA_LOAD_VK(rt->vk_instance, AllocateDescriptorSets, "vkAllocateDescriptorSets");
    ERMINEA_LOAD_VK(rt->vk_instance, UpdateDescriptorSets, "vkUpdateDescriptorSets");
    ERMINEA_LOAD_VK(rt->vk_instance, CreateCommandPool, "vkCreateCommandPool");
    ERMINEA_LOAD_VK(rt->vk_instance, DestroyCommandPool, "vkDestroyCommandPool");
    ERMINEA_LOAD_VK(rt->vk_instance, AllocateCommandBuffers, "vkAllocateCommandBuffers");
    ERMINEA_LOAD_VK(rt->vk_instance, ResetCommandBuffer, "vkResetCommandBuffer");
    ERMINEA_LOAD_VK(rt->vk_instance, BeginCommandBuffer, "vkBeginCommandBuffer");
    ERMINEA_LOAD_VK(rt->vk_instance, EndCommandBuffer, "vkEndCommandBuffer");
    ERMINEA_LOAD_VK(rt->vk_instance, CmdCopyBuffer, "vkCmdCopyBuffer");
    ERMINEA_LOAD_VK(rt->vk_instance, CmdFillBuffer, "vkCmdFillBuffer");
    ERMINEA_LOAD_VK(rt->vk_instance, CmdPipelineBarrier, "vkCmdPipelineBarrier");
    ERMINEA_LOAD_VK(rt->vk_instance, CmdBindPipeline, "vkCmdBindPipeline");
    ERMINEA_LOAD_VK(rt->vk_instance, CmdBindDescriptorSets, "vkCmdBindDescriptorSets");
    ERMINEA_LOAD_VK(rt->vk_instance, CmdDispatch, "vkCmdDispatch");
    ERMINEA_LOAD_VK(rt->vk_instance, CmdResetQueryPool, "vkCmdResetQueryPool");
    ERMINEA_LOAD_VK(rt->vk_instance, CmdWriteTimestamp, "vkCmdWriteTimestamp");
    ERMINEA_LOAD_VK(rt->vk_instance, CreateFence, "vkCreateFence");
    ERMINEA_LOAD_VK(rt->vk_instance, DestroyFence, "vkDestroyFence");
    ERMINEA_LOAD_VK(rt->vk_instance, ResetFences, "vkResetFences");
    ERMINEA_LOAD_VK(rt->vk_instance, WaitForFences, "vkWaitForFences");
    ERMINEA_LOAD_VK(rt->vk_instance, QueueSubmit, "vkQueueSubmit");
    ERMINEA_LOAD_VK(rt->vk_instance, CreateQueryPool, "vkCreateQueryPool");
    ERMINEA_LOAD_VK(rt->vk_instance, DestroyQueryPool, "vkDestroyQueryPool");
    ERMINEA_LOAD_VK(rt->vk_instance, GetQueryPoolResults, "vkGetQueryPoolResults");

    uint32_t dev_count = 0;
    if (rt->vk.EnumeratePhysicalDevices(rt->vk_instance, &dev_count, NULL) != ERMINEA_VK_SUCCESS || dev_count == 0) {
        return false;
    }
    ErmineaVkHandle devs[8];
    if (dev_count > 8) dev_count = 8;
    rt->vk.EnumeratePhysicalDevices(rt->vk_instance, &dev_count, devs);

    uint32_t best_rank = 0;
    uint32_t chosen_qfi = UINT32_MAX;
    for (uint32_t d = 0; d < dev_count; ++d) {
        uint64_t props_aligned[112]; /* 896 bytes >= sizeof(VkPhysicalDeviceProperties)=824 */
        memset(props_aligned, 0, sizeof(props_aligned));
        rt->vk.GetPhysicalDeviceProperties(devs[d], props_aligned);
        const uint8_t *pb = (const uint8_t *)props_aligned;
        uint32_t dev_type = 0;
        float ts_period = 1.0f;
        memcpy(&dev_type, pb + 16, sizeof(uint32_t));
        memcpy(&ts_period, pb + 720, sizeof(float));
        const uint32_t rank = erminea_vk_device_rank(dev_type);

        uint32_t qf_count = 0;
        rt->vk.GetPhysicalDeviceQueueFamilyProperties(devs[d], &qf_count, NULL);
        ErmineaVkQueueFamilyProps qfs[16];
        if (qf_count > 16) qf_count = 16;
        rt->vk.GetPhysicalDeviceQueueFamilyProperties(devs[d], &qf_count, qfs);
        for (uint32_t q = 0; q < qf_count; ++q) {
            if ((qfs[q].queueFlags & ERMINEA_VK_QUEUE_COMPUTE_BIT) != 0) {
                if (chosen_qfi == UINT32_MAX || rank > best_rank) {
                    best_rank = rank;
                    rt->vk_phys_dev = devs[d];
                    chosen_qfi = q;
                    rt->gpu_device_type = dev_type;
                    rt->gpu_is_software = (dev_type == 4u);
                    rt->gpu_has_timestamps = (qfs[q].timestampValidBits > 0u);
                    rt->gpu_timestamp_valid_bits = qfs[q].timestampValidBits;
                    rt->gpu_timestamp_period_ns = (ts_period > 0.0f) ? ts_period : 1.0f;
                    memcpy(rt->gpu_device_name, pb + 20, 255);
                    rt->gpu_device_name[255] = '\0';
                }
                break;
            }
        }
    }
    if (chosen_qfi == UINT32_MAX) return false;

    rt->vk.GetPhysicalDeviceMemoryProperties(rt->vk_phys_dev, &rt->vk_mem_props);

    float prio = 1.0f;
    ErmineaVkDeviceQueueCreateInfo qci = {
        .sType = ERMINEA_VK_STYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = chosen_qfi,
        .queueCount = 1,
        .pQueuePriorities = &prio
    };
    ErmineaVkDeviceCreateInfo dci = {
        .sType = ERMINEA_VK_STYPE_DEVICE_CREATE_INFO,
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &qci
    };
    if (rt->vk.CreateDevice(rt->vk_phys_dev, &dci, NULL, &rt->vk_device) != ERMINEA_VK_SUCCESS) return false;
    rt->vk.GetDeviceQueue(rt->vk_device, chosen_qfi, 0, &rt->vk_queue);

    ErmineaVkCmdPoolCreateInfo cpci = {
        .sType = ERMINEA_VK_STYPE_CMD_POOL_CREATE_INFO,
        .flags = ERMINEA_VK_CMD_POOL_RESET_BUFFER_BIT,
        .queueFamilyIndex = chosen_qfi
    };
    if (rt->vk.CreateCommandPool(rt->vk_device, &cpci, NULL, &rt->vk_cmd_pool) != ERMINEA_VK_SUCCESS) return false;

    ErmineaVkCmdBufAllocInfo cbai = {
        .sType = ERMINEA_VK_STYPE_CMD_BUF_ALLOC_INFO,
        .commandPool = rt->vk_cmd_pool,
        .level = 0,
        .commandBufferCount = 1
    };
    if (rt->vk.AllocateCommandBuffers(rt->vk_device, &cbai, &rt->vk_cmd_buf) != ERMINEA_VK_SUCCESS) return false;

    ErmineaVkFenceCreateInfo fci = { .sType = ERMINEA_VK_STYPE_FENCE_CREATE_INFO };
    if (rt->vk.CreateFence(rt->vk_device, &fci, NULL, &rt->vk_fence) != ERMINEA_VK_SUCCESS) return false;

    if (rt->gpu_has_timestamps) {
        ErmineaVkQueryPoolCreateInfo qpci = {
            .sType = ERMINEA_VK_STYPE_QUERY_POOL_CREATE_INFO,
            .queryType = ERMINEA_VK_QUERY_TYPE_TIMESTAMP,
            .queryCount = 4
        };
        if (rt->vk.CreateQueryPool(rt->vk_device, &qpci, NULL, &rt->vk_query_pool) != ERMINEA_VK_SUCCESS) {
            rt->vk_query_pool = 0;
            rt->gpu_has_timestamps = false;
        }
    }

    const uint32_t total_bindings = rt->spec.num_hot_columns + 1u + (rt->spec.gpu_dynamic_capacity ? 1u : 0u);
    ErmineaVkDslBinding bindings[ERMINEA_MAX_BINDINGS];
    for (uint32_t i = 0; i < total_bindings; ++i) {
        bindings[i].binding = i;
        bindings[i].descriptorType = ERMINEA_VK_DESC_TYPE_STORAGE_BUFFER;
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags = ERMINEA_VK_SHADER_STAGE_COMPUTE_BIT;
        bindings[i].pImmutableSamplers = NULL;
    }
    ErmineaVkDslCreateInfo dslci = {
        .sType = ERMINEA_VK_STYPE_DSL_CREATE_INFO,
        .bindingCount = total_bindings,
        .pBindings = bindings
    };
    if (rt->vk.CreateDescriptorSetLayout(rt->vk_device, &dslci, NULL, &rt->vk_dsl) != ERMINEA_VK_SUCCESS) return false;

    ErmineaVkPipelineLayoutCreateInfo plci = {
        .sType = ERMINEA_VK_STYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1,
        .pSetLayouts = &rt->vk_dsl
    };
    if (rt->vk.CreatePipelineLayout(rt->vk_device, &plci, NULL, &rt->vk_pipe_layout) != ERMINEA_VK_SUCCESS) return false;

    bool created_any = false;
    uint32_t first_idx = 0u;
    for (uint32_t k = 0; k < rt->spec.num_kernels; ++k) {
        const ErmineaKernelGpuDesc *kd = &rt->spec.gpu_kernels[k];
        if (!kd->spirv_words || kd->spirv_word_count == 0u) continue;
        ErmineaVkShaderModuleCreateInfo k_smci = {
            .sType = ERMINEA_VK_STYPE_SHADER_MODULE_CREATE_INFO,
            .codeSize = kd->spirv_word_count * sizeof(uint32_t),
            .pCode = kd->spirv_words
        };
        if (rt->vk.CreateShaderModule(rt->vk_device, &k_smci, NULL, &rt->vk_kernel_shader_mods[k]) != ERMINEA_VK_SUCCESS) return false;
        ErmineaVkComputePipelineCreateInfo k_cp = {
            .sType = ERMINEA_VK_STYPE_COMPUTE_PIPELINE_CREATE_INFO,
            .stage = {
                .sType = ERMINEA_VK_STYPE_SHADER_STAGE_CREATE_INFO,
                .stage = ERMINEA_VK_SHADER_STAGE_COMPUTE_BIT,
                .module = rt->vk_kernel_shader_mods[k],
                .pName = kd->gpu_entry_name ? kd->gpu_entry_name : "main"
            },
            .layout = rt->vk_pipe_layout
        };
        if (rt->vk.CreateComputePipelines(rt->vk_device, 0, 1, &k_cp, NULL, &rt->vk_kernel_pipelines[k]) != ERMINEA_VK_SUCCESS) return false;
        if (!created_any) {
            first_idx = k;
            created_any = true;
        }
    }
    if (!created_any) return false;
    rt->vk_shader_mod = rt->vk_kernel_shader_mods[first_idx];
    rt->vk_pipeline = rt->vk_kernel_pipelines[first_idx];
    return true;
}

#undef ERMINEA_LOAD_VK

static inline void erminea_release_gpu_cache(ErmineaRuntime *rt) {
    if (!rt->vk_device || rt->cache.cached_capacity == 0) return;
    const uint32_t total_slots = rt->spec.num_hot_columns + 1u + (rt->spec.gpu_dynamic_capacity ? 1u : 0u);
    if (rt->cache.desc_pool) {
        rt->vk.DestroyDescriptorPool(rt->vk_device, rt->cache.desc_pool, NULL);
    }
    for (uint32_t i = 0; i < total_slots; ++i) {
        if (rt->cache.dev_buf[i]) rt->vk.DestroyBuffer(rt->vk_device, rt->cache.dev_buf[i], NULL);
        if (rt->cache.dev_mem[i]) rt->vk.FreeMemory(rt->vk_device, rt->cache.dev_mem[i], NULL);
        if (rt->cache.mapped[i])  rt->vk.UnmapMemory(rt->vk_device, rt->cache.stg_mem[i]);
        if (rt->cache.stg_buf[i]) rt->vk.DestroyBuffer(rt->vk_device, rt->cache.stg_buf[i], NULL);
        if (rt->cache.stg_mem[i]) rt->vk.FreeMemory(rt->vk_device, rt->cache.stg_mem[i], NULL);
    }
    memset(&rt->cache, 0, sizeof(rt->cache));
}

static inline bool erminea_calc_grid_2d(uint32_t num_wgs, uint32_t *out_wx, uint32_t *out_wy) {
    const uint32_t n = num_wgs ? num_wgs : 1u;
    if (n <= 65535u) {
        *out_wx = n;
        *out_wy = 1u;
        return true;
    }
    const uint32_t wx = 32768u;
    const uint32_t wy = (n + wx - 1u) / wx;
    if (wy > 65535u) return false;
    *out_wx = wx;
    *out_wy = wy;
    return true;
}

static inline bool erminea_ensure_gpu_cache(ErmineaRuntime *rt, size_t capacity, uint32_t min_tiles) {
    const uint32_t req_tiles = min_tiles ? min_tiles : 1u;
    if (rt->cache.cached_capacity == capacity && capacity > 0 && rt->cache.cached_max_tiles >= req_tiles) {
        return true;
    }
    erminea_release_gpu_cache(rt);

    if (capacity > (size_t)UINT32_MAX) return false;
    size_t raw_out_elems = 0u;
    if (rt->spec.num_kernels == 0u || rt->spec.gpu_kernels == NULL) return false;
    for (uint32_t k = 0; k < rt->spec.num_kernels; ++k) {
        const ErmineaKernelGpuDesc *kd = &rt->spec.gpu_kernels[k];
        const uint32_t kwg = kd->gpu_workgroup_size ? kd->gpu_workgroup_size : 64u;
        const uint32_t knw = kd->gpu_single_workgroup ? 1u : (uint32_t)((capacity + kwg - 1u) / kwg);
        uint32_t kwx = 1u, kwy = 1u;
        if (!erminea_calc_grid_2d(knw, &kwx, &kwy)) return false;
        const uint32_t knum_reds = (kd->num_reduces >= 1u && kd->num_reduces <= ERMINEA_MAX_REDUCES)
            ? kd->num_reduces
            : (kd->reduce_op != ERMINEA_REDUCE_NONE ? 1u : 0u);
        const size_t kstride = (knum_reds == 0u)
            ? 1u
            : ((kd->gpu_tree_reduce || kd->gpu_single_workgroup) ? ((size_t)kwx * (size_t)kwy) : capacity);
        const uint32_t kts = kd->tile_steps ? kd->tile_steps : 1u;
        const uint32_t kout_k = (knum_reds > 1u) ? knum_reds : 1u;
        if ((size_t)kts > SIZE_MAX / (size_t)kout_k) return false;
        if (kstride > 0u && (size_t)kts * (size_t)kout_k > SIZE_MAX / kstride) return false;
        const size_t kelem = (size_t)kts * (size_t)kout_k * kstride;
        if (kelem > raw_out_elems) raw_out_elems = kelem;
    }
    if (raw_out_elems == 0u) raw_out_elems = 1u;
    if (raw_out_elems > SIZE_MAX / (size_t)req_tiles || (raw_out_elems * (size_t)req_tiles) > SIZE_MAX / sizeof(uint32_t)) return false;
    const uint32_t out_slot = rt->spec.num_hot_columns;
    const uint32_t total_slots = rt->spec.num_hot_columns + 1u + (rt->spec.gpu_dynamic_capacity ? 1u : 0u);
    bool all_dev_local = rt->spec.device_local_vram;

    for (uint32_t i = 0; i < total_slots; ++i) {
        const size_t meta_elems = 1u + (size_t)(rt->spec.num_params <= ERMINEA_MAX_PARAMS ? rt->spec.num_params : ERMINEA_MAX_PARAMS);
        const size_t dev_elems = (i < out_slot) ? capacity : ((i == out_slot) ? raw_out_elems : meta_elems);
        const size_t stg_elems = (i == out_slot) ? (raw_out_elems * (size_t)req_tiles) : dev_elems;
        rt->cache.sizes[i] = (ErmineaVkDeviceSize)((dev_elems ? dev_elems : 1u) * sizeof(uint32_t));
        const ErmineaVkDeviceSize stg_bytes = (ErmineaVkDeviceSize)((stg_elems ? stg_elems : 1u) * sizeof(uint32_t));

        const uint32_t buf_usage = ERMINEA_VK_BUF_STORAGE_BUFFER_BIT | ERMINEA_VK_BUF_TRANSFER_SRC_BIT | ERMINEA_VK_BUF_TRANSFER_DST_BIT;
        const uint32_t hc_flags = ERMINEA_VK_MEM_HOST_VISIBLE_BIT | ERMINEA_VK_MEM_HOST_COHERENT_BIT;
        if (!erminea_vk_alloc_buf(rt, stg_bytes, buf_usage, hc_flags | ERMINEA_VK_MEM_HOST_CACHED_BIT, 0,
                                  &rt->cache.stg_buf[i], &rt->cache.stg_mem[i]) &&
            !erminea_vk_alloc_buf(rt, stg_bytes, buf_usage, hc_flags, 0,
                                  &rt->cache.stg_buf[i], &rt->cache.stg_mem[i])) {
            goto fail;
        }
        if (rt->vk.MapMemory(rt->vk_device, rt->cache.stg_mem[i], 0, stg_bytes, 0, &rt->cache.mapped[i]) != ERMINEA_VK_SUCCESS) goto fail;

        if (all_dev_local) {
            if (erminea_vk_alloc_buf(rt, rt->cache.sizes[i], buf_usage, ERMINEA_VK_MEM_DEVICE_LOCAL_BIT, ERMINEA_VK_MEM_HOST_VISIBLE_BIT,
                                     &rt->cache.dev_buf[i], &rt->cache.dev_mem[i]) ||
                erminea_vk_alloc_buf(rt, rt->cache.sizes[i], buf_usage, ERMINEA_VK_MEM_DEVICE_LOCAL_BIT, 0,
                                     &rt->cache.dev_buf[i], &rt->cache.dev_mem[i])) {
                continue;
            }
            for (uint32_t j = 0; j <= i; ++j) {
                if (rt->cache.dev_buf[j]) { rt->vk.DestroyBuffer(rt->vk_device, rt->cache.dev_buf[j], NULL); rt->cache.dev_buf[j] = 0; }
                if (rt->cache.dev_mem[j]) { rt->vk.FreeMemory(rt->vk_device, rt->cache.dev_mem[j], NULL); rt->cache.dev_mem[j] = 0; }
            }
            all_dev_local = false;
        }
    }

    ErmineaVkDescPoolSize psize = { .type = ERMINEA_VK_DESC_TYPE_STORAGE_BUFFER, .descriptorCount = total_slots };
    ErmineaVkDescPoolCreateInfo dpci = {
        .sType = ERMINEA_VK_STYPE_DESC_POOL_CREATE_INFO,
        .maxSets = 1,
        .poolSizeCount = 1,
        .pPoolSizes = &psize
    };
    if (rt->vk.CreateDescriptorPool(rt->vk_device, &dpci, NULL, &rt->cache.desc_pool) != ERMINEA_VK_SUCCESS) goto fail;

    ErmineaVkDescSetAllocInfo dsai = {
        .sType = ERMINEA_VK_STYPE_DESC_SET_ALLOC_INFO,
        .descriptorPool = rt->cache.desc_pool,
        .descriptorSetCount = 1,
        .pSetLayouts = &rt->vk_dsl
    };
    if (rt->vk.AllocateDescriptorSets(rt->vk_device, &dsai, &rt->cache.desc_set) != ERMINEA_VK_SUCCESS) goto fail;

    if (!all_dev_local && !rt->cache.dev_buf[out_slot]) {
        if (!erminea_vk_alloc_buf(rt, rt->cache.sizes[out_slot],
                                  ERMINEA_VK_BUF_STORAGE_BUFFER_BIT | ERMINEA_VK_BUF_TRANSFER_SRC_BIT | ERMINEA_VK_BUF_TRANSFER_DST_BIT,
                                  ERMINEA_VK_MEM_HOST_VISIBLE_BIT | ERMINEA_VK_MEM_HOST_COHERENT_BIT, 0,
                                  &rt->cache.dev_buf[out_slot], &rt->cache.dev_mem[out_slot])) {
            goto fail;
        }
    }

    ErmineaVkDescBufferInfo binfos[ERMINEA_MAX_BINDINGS];
    ErmineaVkWriteDescSet   writes[ERMINEA_MAX_BINDINGS];
    for (uint32_t i = 0; i < total_slots; ++i) {
        binfos[i].buffer = (all_dev_local || i == out_slot) ? rt->cache.dev_buf[i] : rt->cache.stg_buf[i];
        binfos[i].offset = 0;
        binfos[i].range  = rt->cache.sizes[i];
        memset(&writes[i], 0, sizeof(writes[i]));
        writes[i].sType           = ERMINEA_VK_STYPE_WRITE_DESC_SET;
        writes[i].dstSet          = rt->cache.desc_set;
        writes[i].dstBinding      = i;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType  = ERMINEA_VK_DESC_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo     = &binfos[i];
    }
    rt->vk.UpdateDescriptorSets(rt->vk_device, total_slots, writes, 0, NULL);

    rt->cache.all_dev_local    = all_dev_local;
    rt->cache.cached_capacity  = capacity;
    rt->cache.cached_max_tiles = req_tiles;
    return true;

fail:
    rt->cache.cached_capacity = 1; /* ensure cleanup runs */
    erminea_release_gpu_cache(rt);
    return false;
}

static inline void erminea_cleanup_vulkan(ErmineaRuntime *rt) {
    if (rt->vk_device) {
        rt->vk.DeviceWaitIdle(rt->vk_device);
        erminea_release_gpu_cache(rt);
        for (uint32_t k = 0; k < ERMINEA_MAX_KERNELS; ++k) {
            if (rt->vk_kernel_pipelines[k]) {
                if (rt->vk_kernel_pipelines[k] == rt->vk_pipeline) rt->vk_pipeline = 0;
                rt->vk.DestroyPipeline(rt->vk_device, rt->vk_kernel_pipelines[k], NULL);
                rt->vk_kernel_pipelines[k] = 0;
            }
            if (rt->vk_kernel_shader_mods[k]) {
                if (rt->vk_kernel_shader_mods[k] == rt->vk_shader_mod) rt->vk_shader_mod = 0;
                rt->vk.DestroyShaderModule(rt->vk_device, rt->vk_kernel_shader_mods[k], NULL);
                rt->vk_kernel_shader_mods[k] = 0;
            }
        }
        if (rt->vk_pipeline)    { rt->vk.DestroyPipeline(rt->vk_device, rt->vk_pipeline, NULL); rt->vk_pipeline = 0; }
        if (rt->vk_pipe_layout) { rt->vk.DestroyPipelineLayout(rt->vk_device, rt->vk_pipe_layout, NULL); rt->vk_pipe_layout = 0; }
        if (rt->vk_dsl)         { rt->vk.DestroyDescriptorSetLayout(rt->vk_device, rt->vk_dsl, NULL); rt->vk_dsl = 0; }
        if (rt->vk_shader_mod)  { rt->vk.DestroyShaderModule(rt->vk_device, rt->vk_shader_mod, NULL); rt->vk_shader_mod = 0; }
        if (rt->vk_query_pool)  { rt->vk.DestroyQueryPool(rt->vk_device, rt->vk_query_pool, NULL); rt->vk_query_pool = 0; }
        if (rt->vk_fence)       { rt->vk.DestroyFence(rt->vk_device, rt->vk_fence, NULL); rt->vk_fence = 0; }
        if (rt->vk_cmd_pool)    { rt->vk.DestroyCommandPool(rt->vk_device, rt->vk_cmd_pool, NULL); rt->vk_cmd_pool = 0; }
        rt->vk.DestroyDevice(rt->vk_device, NULL);
        rt->vk_device = NULL;
    }
    if (rt->vk_instance && rt->vk.DestroyInstance) {
        rt->vk.DestroyInstance(rt->vk_instance, NULL);
        rt->vk_instance = NULL;
    }
    if (rt->vk_loader_handle) {
        dlclose(rt->vk_loader_handle);
        rt->vk_loader_handle = NULL;
    }
}

static inline int erminea_rt_init(
    ErmineaRuntime *rt,
    const ErmineaBundleSpec *spec,
    void *static_cpu_fn
) {
    if (!rt || !spec) {
        if (rt) memset(rt, 0, sizeof(*rt));
        return -1;
    }
    memset(rt, 0, sizeof(*rt));
    rt->spec = *spec;
    rt->gpu_timestamp_period_ns = 1.0f;
    if (spec->num_hot_columns == 0 || spec->num_hot_columns > ERMINEA_MAX_HOT_COLS) {
        return -1;
    }
    if (spec->num_params > ERMINEA_MAX_PARAMS) {
        return -1;
    }
    if (spec->num_reduces > ERMINEA_MAX_REDUCES) {
        return -1;
    }
    if (spec->num_kernels > ERMINEA_MAX_KERNELS) {
        return -1;
    }
    if (spec->num_kernels > 0u && spec->gpu_kernels != NULL) {
        for (uint32_t k = 0; k < spec->num_kernels; ++k) {
            if (spec->gpu_kernels[k].num_reduces > ERMINEA_MAX_REDUCES) {
                return -1;
            }
        }
    }
    if (spec->num_params > 0 && spec->default_param_words != NULL) {
        memcpy(rt->param_words, spec->default_param_words, (size_t)spec->num_params * sizeof(uint32_t));
    }

    if (static_cpu_fn != NULL) {
        rt->cpu_fn_ptr = static_cpu_fn;
    } else if (spec->cpu_so_path != NULL && spec->cpu_ciface_symbol != NULL) {
        rt->cpu_dl_handle = dlopen(spec->cpu_so_path, RTLD_NOW | RTLD_LOCAL);
        if (!rt->cpu_dl_handle) return -2;
        rt->cpu_fn_ptr = dlsym(rt->cpu_dl_handle, spec->cpu_ciface_symbol);
        if (!rt->cpu_fn_ptr) {
            dlclose(rt->cpu_dl_handle);
            rt->cpu_dl_handle = NULL;
            return -3;
        }
    }

#ifndef ERMINEA_DEFER_VULKAN_INIT
    rt->gpu_probed = true;
    rt->gpu_ready = erminea_init_vulkan_pipeline(rt);
    if (!rt->gpu_ready) erminea_cleanup_vulkan(rt);
#endif
    return 0;
}

static inline bool erminea_ensure_vulkan_ready(ErmineaRuntime *rt) {
    if (!rt) return false;
    if (!rt->gpu_probed) {
        rt->gpu_probed = true;
        rt->gpu_ready = erminea_init_vulkan_pipeline(rt);
        if (!rt->gpu_ready) erminea_cleanup_vulkan(rt);
    }
    return rt->gpu_ready;
}

static inline bool erminea_would_prefer_gpu_tiles(
    const ErmineaRuntime *rt,
    size_t capacity,
    uint32_t num_tiles,
    bool vram_resident,
    ErmineaBackendPolicy policy
) {
    if (!rt) {
        return false;
    }
    if (policy == ERMINEA_BACKEND_CPU) {
        return false;
    }
    if (policy == ERMINEA_BACKEND_GPU) {
        return true;
    }
    if (vram_resident) {
        return capacity >= rt->spec.vram_break_even_capacity;
    }
    const size_t work_units = capacity * (size_t)(num_tiles ? num_tiles : 1u);
    return (capacity >= rt->spec.pcie_break_even_capacity && work_units >= 3072u);
}

static inline ErmineaBackendPolicy erminea_select_backend_tiles(
    const ErmineaRuntime *rt,
    size_t capacity,
    uint32_t num_tiles,
    bool vram_resident,
    ErmineaBackendPolicy policy
) {
    if (!rt || policy == ERMINEA_BACKEND_CPU || !rt->gpu_ready) {
        return ERMINEA_BACKEND_CPU;
    }
    if (policy == ERMINEA_BACKEND_GPU) {
        return ERMINEA_BACKEND_GPU;
    }
    return erminea_would_prefer_gpu_tiles(rt, capacity, num_tiles, vram_resident, policy)
        ? ERMINEA_BACKEND_GPU
        : ERMINEA_BACKEND_CPU;
}

static inline ErmineaBackendPolicy erminea_select_backend(
    const ErmineaRuntime *rt,
    size_t capacity,
    bool vram_resident,
    ErmineaBackendPolicy policy
) {
    return erminea_select_backend_tiles(rt, capacity, 1u, vram_resident, policy);
}

static inline void erminea_rt_set_params(ErmineaRuntime *rt, const uint32_t *words, uint32_t count) {
    if (!rt || !words || count == 0) return;
    const uint32_t n = (count <= ERMINEA_MAX_PARAMS) ? count : ERMINEA_MAX_PARAMS;
    memcpy(rt->param_words, words, (size_t)n * sizeof(uint32_t));
}

static inline int erminea_rt_dispatch_cpu_tiles(
    const ErmineaRuntime *rt,
    void **hot_column_ptrs,
    size_t capacity,
    uint32_t num_tiles,
    float *out_steps,
    ErmineaDispatchStats *out_stats
) {
    if (!rt || !rt->cpu_fn_ptr || !hot_column_ptrs || capacity == 0u || num_tiles == 0u) return -1;
    ErmineaMemRef1D mrs[ERMINEA_MAX_BINDINGS];
    const uint32_t k = rt->spec.num_hot_columns;
    const uint32_t ts = rt->spec.tile_steps ? rt->spec.tile_steps : 1u;
    const uint32_t num_reds = (rt->spec.num_reduces >= 1u && rt->spec.num_reduces <= ERMINEA_MAX_REDUCES)
        ? rt->spec.num_reduces
        : (rt->spec.reduce_op != ERMINEA_REDUCE_NONE ? 1u : 0u);
    const bool has_red = num_reds > 0u;
    const uint32_t out_k = (num_reds > 1u) ? num_reds : 1u;
    const uint32_t out_elems = ts * out_k;
    for (uint32_t i = 0; i < k; ++i) {
        if (!hot_column_ptrs[i]) return -1;
        mrs[i] = erminea_memref_1d(hot_column_ptrs[i], capacity);
    }

    const uint64_t t0 = erminea_now_ns();
    int rc = 0;
    const uint32_t np = rt->spec.num_params;
    float dummy_out[64];
    float *heap_dummy_out = NULL;
    if ((!out_steps || !has_red) && out_elems > 64u) {
        heap_dummy_out = (float *)calloc((size_t)out_elems, sizeof(float));
        if (!heap_dummy_out) return -1;
    }
    const bool pass_params = (np > 0u && rt->spec.cpu_dynamic_capacity);
    if (pass_params) {
        mrs[k + 1u] = erminea_memref_1d((void *)rt->param_words, np);
    }
    const uint32_t total_args = k + 1u + (pass_params ? 1u : 0u);
    for (uint32_t t = 0; t < num_tiles; ++t) {
        float *tile_out = (out_steps && has_red) ? (out_steps + (size_t)t * (size_t)out_elems) : (out_elems <= 64u ? dummy_out : heap_dummy_out);
        mrs[k] = erminea_memref_1d(tile_out, out_elems);
        rc = erminea_invoke_ciface(rt->cpu_fn_ptr, mrs, total_args);
        if (rc != 0) break;
    }
    free(heap_dummy_out);
    const uint64_t dt = erminea_now_ns() - t0;

    if (out_stats) {
        memset(out_stats, 0, sizeof(*out_stats));
        out_stats->executed_backend = ERMINEA_BACKEND_CPU;
        out_stats->host_wall_ns = dt;
        out_stats->effective_ns_per_step = (double)dt / (double)((uint64_t)num_tiles * (uint64_t)ts);
    }
    return rc;
}

static inline int erminea_rt_dispatch_cpu(
    const ErmineaRuntime *rt,
    void **hot_column_ptrs,
    size_t capacity,
    float *out_steps,
    ErmineaDispatchStats *out_stats
) {
    return erminea_rt_dispatch_cpu_tiles(rt, hot_column_ptrs, capacity, 1u, out_steps, out_stats);
}

static inline int erminea_rt_dispatch_kernel_tiles(
    ErmineaRuntime *rt,
    uint32_t kernel_idx,
    void **hot_column_ptrs,
    size_t capacity,
    uint32_t num_tiles,
    float *out_steps,
    ErmineaDispatchStats *out_stats
) {
    if (!rt || !hot_column_ptrs || !erminea_ensure_vulkan_ready(rt) || capacity == 0u || num_tiles == 0u) return -1;
    for (uint32_t i = 0; i < rt->spec.num_hot_columns; ++i) {
        if (!hot_column_ptrs[i]) return -1;
    }
    if (rt->spec.num_kernels == 0u || rt->spec.gpu_kernels == NULL ||
        kernel_idx >= rt->spec.num_kernels || !rt->vk_kernel_pipelines[kernel_idx]) return -1;
    const ErmineaKernelGpuDesc kdesc = rt->spec.gpu_kernels[kernel_idx];
    const ErmineaVkNonDispatchHandle pipeline = rt->vk_kernel_pipelines[kernel_idx];
    if (!erminea_ensure_gpu_cache(rt, capacity, num_tiles)) return -2;

    const bool has_mut_mask = kdesc.has_col_mutated_mask;
    const uint32_t mut_mask = kdesc.col_mutated_mask;

    const uint32_t wg = kdesc.gpu_workgroup_size ? kdesc.gpu_workgroup_size : 64u;
    const uint32_t num_wgs = kdesc.gpu_single_workgroup ? 1u : (uint32_t)((capacity + wg - 1u) / wg);
    uint32_t wx = 1u, wy = 1u;
    if (capacity > (size_t)UINT32_MAX || !erminea_calc_grid_2d(num_wgs, &wx, &wy)) return -2;
    const uint32_t ts = kdesc.tile_steps ? kdesc.tile_steps : 1u;
    const uint32_t num_reds = (kdesc.num_reduces >= 1u && kdesc.num_reduces <= ERMINEA_MAX_REDUCES)
        ? kdesc.num_reduces
        : (kdesc.reduce_op != ERMINEA_REDUCE_NONE ? 1u : 0u);
    const size_t stride = (num_reds == 0u)
        ? 1u
        : ((kdesc.gpu_tree_reduce || kdesc.gpu_single_workgroup) ? ((size_t)wx * (size_t)wy) : capacity);
    const uint32_t out_k = (num_reds > 1u) ? num_reds : 1u;
    const size_t raw_out_elems = (size_t)ts * (size_t)out_k * stride;
    const ErmineaVkDeviceSize tile_out_bytes = (ErmineaVkDeviceSize)(raw_out_elems * sizeof(uint32_t));
    const uint32_t out_slot = rt->spec.num_hot_columns;
    const uint32_t total_slots = rt->spec.num_hot_columns + 1u + (rt->spec.gpu_dynamic_capacity ? 1u : 0u);
    const bool all_dev_local = rt->cache.all_dev_local;
    const ErmineaReduceOp primary_op = (kdesc.reduce_op != ERMINEA_REDUCE_NONE)
        ? kdesc.reduce_op
        : ((num_reds == 1u) ? kdesc.reduce_ops[0] : ERMINEA_REDUCE_NONE);
    const float ident = erminea_reduce_identity(primary_op);
    uint32_t ident_bits = 0;
    memcpy(&ident_bits, &ident, sizeof(uint32_t));

    /* Stage hot columns into HOST_CACHED coherent memory ONCE */
    for (uint32_t i = 0; i < rt->spec.num_hot_columns; ++i) {
        memcpy(rt->cache.mapped[i], hot_column_ptrs[i], capacity * sizeof(uint32_t));
    }
    if (rt->spec.gpu_dynamic_capacity) {
        uint32_t *meta_u32 = (uint32_t *)rt->cache.mapped[rt->spec.num_hot_columns + 1u];
        meta_u32[0] = (uint32_t)capacity;
        const uint32_t np = (rt->spec.num_params <= ERMINEA_MAX_PARAMS) ? rt->spec.num_params : ERMINEA_MAX_PARAMS;
        for (uint32_t p = 0; p < np; ++p) {
            meta_u32[1u + p] = rt->param_words[p];
        }
    }

    /* Record ALL `num_tiles` VRAM dispatches into ONE command buffer + ONE fence submission! */
    if (rt->vk.ResetFences(rt->vk_device, 1, &rt->vk_fence) != ERMINEA_VK_SUCCESS) return -3;
    if (rt->vk.ResetCommandBuffer(rt->vk_cmd_buf, 0) != ERMINEA_VK_SUCCESS) return -3;
    ErmineaVkCmdBufBeginInfo cbbi = {
        .sType = ERMINEA_VK_STYPE_CMD_BUF_BEGIN_INFO,
        .flags = ERMINEA_VK_CMD_BUF_ONE_TIME_SUBMIT_BIT
    };
    if (rt->vk.BeginCommandBuffer(rt->vk_cmd_buf, &cbbi) != ERMINEA_VK_SUCCESS) return -3;

    if (rt->vk_query_pool) {
        rt->vk.CmdResetQueryPool(rt->vk_cmd_buf, rt->vk_query_pool, 0, 4);
        rt->vk.CmdWriteTimestamp(rt->vk_cmd_buf, ERMINEA_VK_STAGE_TOP_OF_PIPE_BIT, rt->vk_query_pool, 0);
    }

    const ErmineaVkNonDispatchHandle target_out_buf = rt->cache.dev_buf[out_slot];

    if (all_dev_local) {
        for (uint32_t i = 0; i < total_slots; ++i) {
            if (i == out_slot) continue;
            ErmineaVkBufferCopy reg = { 0, 0, rt->cache.sizes[i] };
            rt->vk.CmdCopyBuffer(rt->vk_cmd_buf, rt->cache.stg_buf[i], rt->cache.dev_buf[i], 1, &reg);
        }
        erminea_vk_barrier(rt, ERMINEA_VK_STAGE_TRANSFER_BIT, ERMINEA_VK_STAGE_COMPUTE_SHADER_BIT,
                           ERMINEA_VK_ACCESS_TRANSFER_WRITE_BIT,
                           ERMINEA_VK_ACCESS_SHADER_READ_BIT | ERMINEA_VK_ACCESS_SHADER_WRITE_BIT);
    }

    if (rt->vk_query_pool) {
        rt->vk.CmdWriteTimestamp(rt->vk_cmd_buf, ERMINEA_VK_STAGE_TOP_OF_PIPE_BIT, rt->vk_query_pool, 1);
    }

    rt->vk.CmdBindPipeline(rt->vk_cmd_buf, ERMINEA_VK_PIPELINE_BIND_COMPUTE, pipeline);
    rt->vk.CmdBindDescriptorSets(rt->vk_cmd_buf, ERMINEA_VK_PIPELINE_BIND_COMPUTE,
                                 rt->vk_pipe_layout, 0, 1, &rt->cache.desc_set, 0, NULL);

    for (uint32_t t = 0; t < num_tiles; ++t) {
        if (t > 0u) {
            erminea_vk_barrier(rt, ERMINEA_VK_STAGE_TRANSFER_BIT, ERMINEA_VK_STAGE_TRANSFER_BIT,
                               ERMINEA_VK_ACCESS_TRANSFER_READ_BIT, ERMINEA_VK_ACCESS_TRANSFER_WRITE_BIT);
        }
        /* Clear out_buf directly in VRAM at 912 GB/s using vkCmdFillBuffer */
        if (num_reds <= 1u) {
            rt->vk.CmdFillBuffer(rt->vk_cmd_buf, target_out_buf, 0, tile_out_bytes, ident_bits);
        } else {
            const ErmineaVkDeviceSize slice_bytes = (ErmineaVkDeviceSize)(stride * sizeof(uint32_t));
            for (uint32_t s = 0; s < ts; ++s) {
                for (uint32_t rk = 0; rk < num_reds; ++rk) {
                    const float ri = erminea_reduce_identity(kdesc.reduce_ops[rk]);
                    uint32_t ri_bits = 0;
                    memcpy(&ri_bits, &ri, sizeof(uint32_t));
                    const ErmineaVkDeviceSize off = (ErmineaVkDeviceSize)(((size_t)s * (size_t)num_reds + (size_t)rk) * stride * sizeof(uint32_t));
                    rt->vk.CmdFillBuffer(rt->vk_cmd_buf, target_out_buf, off, slice_bytes, ri_bits);
                }
            }
        }
        erminea_vk_barrier(rt, ERMINEA_VK_STAGE_TRANSFER_BIT | ERMINEA_VK_STAGE_COMPUTE_SHADER_BIT,
                           ERMINEA_VK_STAGE_COMPUTE_SHADER_BIT,
                           ERMINEA_VK_ACCESS_TRANSFER_WRITE_BIT | ERMINEA_VK_ACCESS_SHADER_WRITE_BIT,
                           ERMINEA_VK_ACCESS_SHADER_READ_BIT | ERMINEA_VK_ACCESS_SHADER_WRITE_BIT);

        rt->vk.CmdDispatch(rt->vk_cmd_buf, wx, wy, 1u);

        erminea_vk_barrier(rt, ERMINEA_VK_STAGE_COMPUTE_SHADER_BIT, ERMINEA_VK_STAGE_TRANSFER_BIT,
                           ERMINEA_VK_ACCESS_SHADER_WRITE_BIT, ERMINEA_VK_ACCESS_TRANSFER_READ_BIT);
        ErmineaVkBufferCopy out_reg = { 0, (ErmineaVkDeviceSize)t * tile_out_bytes, tile_out_bytes };
        rt->vk.CmdCopyBuffer(rt->vk_cmd_buf, rt->cache.dev_buf[out_slot], rt->cache.stg_buf[out_slot], 1, &out_reg);
    }

    if (rt->vk_query_pool) {
        rt->vk.CmdWriteTimestamp(rt->vk_cmd_buf, ERMINEA_VK_STAGE_BOTTOM_OF_PIPE_BIT, rt->vk_query_pool, 2);
    }

    if (all_dev_local) {
        erminea_vk_barrier(rt, ERMINEA_VK_STAGE_COMPUTE_SHADER_BIT, ERMINEA_VK_STAGE_TRANSFER_BIT,
                           ERMINEA_VK_ACCESS_SHADER_WRITE_BIT, ERMINEA_VK_ACCESS_TRANSFER_READ_BIT);
        for (uint32_t i = 0; i < out_slot; ++i) {
            if (has_mut_mask && (i >= 32u || (mut_mask & (1u << i)) == 0u)) continue;
            ErmineaVkBufferCopy reg = { 0, 0, rt->cache.sizes[i] };
            rt->vk.CmdCopyBuffer(rt->vk_cmd_buf, rt->cache.dev_buf[i], rt->cache.stg_buf[i], 1, &reg);
        }
        erminea_vk_barrier(rt, ERMINEA_VK_STAGE_TRANSFER_BIT, ERMINEA_VK_STAGE_HOST_BIT,
                           ERMINEA_VK_ACCESS_TRANSFER_WRITE_BIT, ERMINEA_VK_ACCESS_HOST_READ_BIT);
    } else {
        erminea_vk_barrier(rt, ERMINEA_VK_STAGE_COMPUTE_SHADER_BIT | ERMINEA_VK_STAGE_TRANSFER_BIT,
                           ERMINEA_VK_STAGE_HOST_BIT,
                           ERMINEA_VK_ACCESS_SHADER_WRITE_BIT | ERMINEA_VK_ACCESS_TRANSFER_WRITE_BIT,
                           ERMINEA_VK_ACCESS_HOST_READ_BIT);
    }
    if (rt->vk_query_pool) {
        rt->vk.CmdWriteTimestamp(rt->vk_cmd_buf, ERMINEA_VK_STAGE_BOTTOM_OF_PIPE_BIT, rt->vk_query_pool, 3);
    }
    if (rt->vk.EndCommandBuffer(rt->vk_cmd_buf) != ERMINEA_VK_SUCCESS) return -3;

    ErmineaVkSubmitInfo sub = {
        .sType = ERMINEA_VK_STYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &rt->vk_cmd_buf
    };
    const uint64_t t0 = erminea_now_ns();
    if (rt->vk.QueueSubmit(rt->vk_queue, 1, &sub, rt->vk_fence) != ERMINEA_VK_SUCCESS) return -3;
    if (rt->vk.WaitForFences(rt->vk_device, 1, &rt->vk_fence, 1, UINT64_MAX) != ERMINEA_VK_SUCCESS) return -3;
    const uint64_t host_dt = erminea_now_ns() - t0;

    for (uint32_t i = 0; i < rt->spec.num_hot_columns; ++i) {
        if (has_mut_mask && (i >= 32u || (mut_mask & (1u << i)) == 0u)) continue;
        memcpy(hot_column_ptrs[i], rt->cache.mapped[i], capacity * sizeof(uint32_t));
    }
    if (num_reds > 0u && out_steps != NULL) {
        const float *raw_all = (const float *)rt->cache.mapped[out_slot];
        for (uint32_t t = 0; t < num_tiles; ++t) {
            const float *raw_f = raw_all + (size_t)t * raw_out_elems;
            float *tile_out = out_steps + (size_t)t * (size_t)ts * (size_t)out_k;
            for (uint32_t s = 0; s < ts; ++s) {
                for (uint32_t rk = 0; rk < num_reds; ++rk) {
                    const ErmineaReduceOp op = (num_reds > 1u) ? kdesc.reduce_ops[rk] : primary_op;
                    float acc = erminea_reduce_identity(op);
                    const size_t base = ((size_t)s * (size_t)out_k + (size_t)rk) * stride;
                    for (size_t w = 0; w < stride; ++w) {
                        acc = erminea_reduce_combine(op, acc, raw_f[base + w]);
                    }
                    tile_out[(size_t)s * (size_t)out_k + (size_t)rk] = acc;
                }
            }
        }
    }

    if (out_stats) {
        const double total_steps = (double)((uint64_t)num_tiles * (uint64_t)ts);
        memset(out_stats, 0, sizeof(*out_stats));
        out_stats->executed_backend = ERMINEA_BACKEND_GPU;
        out_stats->used_device_local_vram = all_dev_local;
        out_stats->host_wall_ns = host_dt;
        uint64_t qts[4] = {0};
        if (rt->vk_query_pool &&
            rt->vk.GetQueryPoolResults(rt->vk_device, rt->vk_query_pool, 0, 4, sizeof(qts), qts, sizeof(uint64_t), ERMINEA_VK_QUERY_RESULT_64_WAIT) == ERMINEA_VK_SUCCESS) {
            const double period = (double)rt->gpu_timestamp_period_ns;
            const uint64_t ts_mask = (rt->gpu_timestamp_valid_bits >= 64u)
                ? UINT64_MAX
                : ((rt->gpu_timestamp_valid_bits == 0u) ? 0ULL : ((1ULL << rt->gpu_timestamp_valid_bits) - 1ULL));
            out_stats->gpu_kernel_ns  = (double)((qts[2] - qts[1]) & ts_mask) * period;
            out_stats->gpu_e2e_dma_ns = (double)((qts[3] - qts[0]) & ts_mask) * period;
            out_stats->effective_ns_per_step = out_stats->gpu_kernel_ns / total_steps;
        } else {
            out_stats->effective_ns_per_step = (double)host_dt / total_steps;
        }
    }
    return 0;
}

static inline int erminea_rt_run_gpu_pipeline(
    ErmineaRuntime *rt,
    const uint32_t *kernel_indices,
    uint32_t num_stages,
    void **hot_column_ptrs,
    size_t capacity,
    uint32_t upload_col_mask,
    uint32_t download_col_mask,
    float *out_steps,
    ErmineaDispatchStats *out_stats
) {
    if (num_stages == 0u) return 0;
    if (!rt || !kernel_indices || !erminea_ensure_vulkan_ready(rt) || capacity == 0u) return -1;
    if (rt->spec.num_kernels == 0u || rt->spec.gpu_kernels == NULL) return -1;
    for (uint32_t i = 0; i < rt->spec.num_hot_columns; ++i) {
        const bool need_up = (i < 32u) && ((upload_col_mask & (1u << i)) != 0u);
        const bool need_dn = (i < 32u) && ((download_col_mask & (1u << i)) != 0u);
        if ((need_up || need_dn) && (!hot_column_ptrs || !hot_column_ptrs[i])) return -1;
    }

    uint32_t red_stage_count = 0u;
    for (uint32_t s = 0; s < num_stages; ++s) {
        const uint32_t ki = kernel_indices[s];
        if (ki >= rt->spec.num_kernels || !rt->vk_kernel_pipelines[ki]) return -1;
        const ErmineaKernelGpuDesc kd = rt->spec.gpu_kernels[ki];
        const uint32_t nr = (kd.num_reduces >= 1u && kd.num_reduces <= ERMINEA_MAX_REDUCES)
            ? kd.num_reduces
            : (kd.reduce_op != ERMINEA_REDUCE_NONE ? 1u : 0u);
        if (nr > 0u) red_stage_count++;
    }
    const uint32_t min_tiles = red_stage_count ? red_stage_count : 1u;
    if (!erminea_ensure_gpu_cache(rt, capacity, min_tiles)) return -2;

    const uint32_t out_slot = rt->spec.num_hot_columns;
    const size_t raw_out_elems = (size_t)rt->cache.sizes[out_slot] / sizeof(uint32_t);
    const bool all_dev_local = rt->cache.all_dev_local;

    for (uint32_t i = 0; i < rt->spec.num_hot_columns; ++i) {
        if (i < 32u && (upload_col_mask & (1u << i)) != 0u) {
            memcpy(rt->cache.mapped[i], hot_column_ptrs[i], capacity * sizeof(uint32_t));
        }
    }
    if (rt->spec.gpu_dynamic_capacity) {
        uint32_t *meta_u32 = (uint32_t *)rt->cache.mapped[out_slot + 1u];
        meta_u32[0] = (uint32_t)capacity;
        const uint32_t np = (rt->spec.num_params <= ERMINEA_MAX_PARAMS) ? rt->spec.num_params : ERMINEA_MAX_PARAMS;
        for (uint32_t p = 0; p < np; ++p) {
            meta_u32[1u + p] = rt->param_words[p];
        }
    }

    if (rt->vk.ResetFences(rt->vk_device, 1, &rt->vk_fence) != ERMINEA_VK_SUCCESS) return -3;
    if (rt->vk.ResetCommandBuffer(rt->vk_cmd_buf, 0) != ERMINEA_VK_SUCCESS) return -3;
    ErmineaVkCmdBufBeginInfo cbbi = {
        .sType = ERMINEA_VK_STYPE_CMD_BUF_BEGIN_INFO,
        .flags = ERMINEA_VK_CMD_BUF_ONE_TIME_SUBMIT_BIT
    };
    if (rt->vk.BeginCommandBuffer(rt->vk_cmd_buf, &cbbi) != ERMINEA_VK_SUCCESS) return -3;

    if (rt->vk_query_pool) {
        rt->vk.CmdResetQueryPool(rt->vk_cmd_buf, rt->vk_query_pool, 0, 4);
        rt->vk.CmdWriteTimestamp(rt->vk_cmd_buf, ERMINEA_VK_STAGE_TOP_OF_PIPE_BIT, rt->vk_query_pool, 0);
    }

    if (all_dev_local) {
        bool copied_any = false;
        for (uint32_t i = 0; i < rt->spec.num_hot_columns; ++i) {
            if (i < 32u && (upload_col_mask & (1u << i)) != 0u) {
                ErmineaVkBufferCopy reg = { 0, 0, rt->cache.sizes[i] };
                rt->vk.CmdCopyBuffer(rt->vk_cmd_buf, rt->cache.stg_buf[i], rt->cache.dev_buf[i], 1, &reg);
                copied_any = true;
            }
        }
        if (rt->spec.gpu_dynamic_capacity) {
            const uint32_t meta_slot = out_slot + 1u;
            ErmineaVkBufferCopy reg = { 0, 0, rt->cache.sizes[meta_slot] };
            rt->vk.CmdCopyBuffer(rt->vk_cmd_buf, rt->cache.stg_buf[meta_slot], rt->cache.dev_buf[meta_slot], 1, &reg);
            copied_any = true;
        }
        if (copied_any) {
            erminea_vk_barrier(rt, ERMINEA_VK_STAGE_TRANSFER_BIT, ERMINEA_VK_STAGE_COMPUTE_SHADER_BIT,
                               ERMINEA_VK_ACCESS_TRANSFER_WRITE_BIT,
                               ERMINEA_VK_ACCESS_SHADER_READ_BIT | ERMINEA_VK_ACCESS_SHADER_WRITE_BIT);
        }
    }

    if (rt->vk_query_pool) {
        rt->vk.CmdWriteTimestamp(rt->vk_cmd_buf, ERMINEA_VK_STAGE_TOP_OF_PIPE_BIT, rt->vk_query_pool, 1);
    }

    rt->vk.CmdBindDescriptorSets(rt->vk_cmd_buf, ERMINEA_VK_PIPELINE_BIND_COMPUTE,
                                 rt->vk_pipe_layout, 0, 1, &rt->cache.desc_set, 0, NULL);

    uint32_t red_idx = 0u;
    double total_steps = 0.0;
    for (uint32_t s = 0; s < num_stages; ++s) {
        const uint32_t ki = kernel_indices[s];
        const ErmineaKernelGpuDesc kdesc = rt->spec.gpu_kernels[ki];
        const uint32_t wg = kdesc.gpu_workgroup_size ? kdesc.gpu_workgroup_size : 64u;
        const uint32_t num_wgs = kdesc.gpu_single_workgroup ? 1u : (uint32_t)((capacity + wg - 1u) / wg);
        uint32_t wx = 1u, wy = 1u;
        if (!erminea_calc_grid_2d(num_wgs, &wx, &wy)) return -2;
        const uint32_t ts = kdesc.tile_steps ? kdesc.tile_steps : 1u;
        total_steps += (double)ts;
        const uint32_t num_reds = (kdesc.num_reduces >= 1u && kdesc.num_reduces <= ERMINEA_MAX_REDUCES)
            ? kdesc.num_reduces
            : (kdesc.reduce_op != ERMINEA_REDUCE_NONE ? 1u : 0u);

        if (s > 0u) {
            erminea_vk_barrier(rt, ERMINEA_VK_STAGE_COMPUTE_SHADER_BIT | ERMINEA_VK_STAGE_TRANSFER_BIT,
                               ERMINEA_VK_STAGE_COMPUTE_SHADER_BIT | ERMINEA_VK_STAGE_TRANSFER_BIT,
                               ERMINEA_VK_ACCESS_SHADER_WRITE_BIT | ERMINEA_VK_ACCESS_TRANSFER_READ_BIT,
                               ERMINEA_VK_ACCESS_SHADER_READ_BIT | ERMINEA_VK_ACCESS_SHADER_WRITE_BIT | ERMINEA_VK_ACCESS_TRANSFER_WRITE_BIT);
        }

        const size_t stride = (num_reds == 0u)
            ? 1u
            : ((kdesc.gpu_tree_reduce || kdesc.gpu_single_workgroup) ? ((size_t)wx * (size_t)wy) : capacity);
        const uint32_t out_k = (num_reds > 1u) ? num_reds : 1u;
        const size_t stage_out_elems = (size_t)ts * (size_t)out_k * stride;
        const ErmineaVkDeviceSize stage_out_bytes = (ErmineaVkDeviceSize)(stage_out_elems * sizeof(uint32_t));

        if (num_reds > 0u) {
            const ErmineaReduceOp primary_op = (kdesc.reduce_op != ERMINEA_REDUCE_NONE)
                ? kdesc.reduce_op
                : ((num_reds == 1u) ? kdesc.reduce_ops[0] : ERMINEA_REDUCE_NONE);
            const float ident = erminea_reduce_identity(primary_op);
            uint32_t ident_bits = 0;
            memcpy(&ident_bits, &ident, sizeof(uint32_t));
            if (num_reds <= 1u) {
                rt->vk.CmdFillBuffer(rt->vk_cmd_buf, rt->cache.dev_buf[out_slot], 0, stage_out_bytes, ident_bits);
            } else {
                const ErmineaVkDeviceSize slice_bytes = (ErmineaVkDeviceSize)(stride * sizeof(uint32_t));
                for (uint32_t st_i = 0; st_i < ts; ++st_i) {
                    for (uint32_t rk = 0; rk < num_reds; ++rk) {
                        const float ri = erminea_reduce_identity(kdesc.reduce_ops[rk]);
                        uint32_t ri_bits = 0;
                        memcpy(&ri_bits, &ri, sizeof(uint32_t));
                        const ErmineaVkDeviceSize off = (ErmineaVkDeviceSize)(((size_t)st_i * (size_t)num_reds + (size_t)rk) * stride * sizeof(uint32_t));
                        rt->vk.CmdFillBuffer(rt->vk_cmd_buf, rt->cache.dev_buf[out_slot], off, slice_bytes, ri_bits);
                    }
                }
            }
            erminea_vk_barrier(rt, ERMINEA_VK_STAGE_TRANSFER_BIT, ERMINEA_VK_STAGE_COMPUTE_SHADER_BIT,
                               ERMINEA_VK_ACCESS_TRANSFER_WRITE_BIT,
                               ERMINEA_VK_ACCESS_SHADER_READ_BIT | ERMINEA_VK_ACCESS_SHADER_WRITE_BIT);
        }

        rt->vk.CmdBindPipeline(rt->vk_cmd_buf, ERMINEA_VK_PIPELINE_BIND_COMPUTE, rt->vk_kernel_pipelines[ki]);
        rt->vk.CmdDispatch(rt->vk_cmd_buf, wx, wy, 1u);

        if (num_reds > 0u) {
            erminea_vk_barrier(rt, ERMINEA_VK_STAGE_COMPUTE_SHADER_BIT, ERMINEA_VK_STAGE_TRANSFER_BIT,
                               ERMINEA_VK_ACCESS_SHADER_WRITE_BIT, ERMINEA_VK_ACCESS_TRANSFER_READ_BIT);
            ErmineaVkBufferCopy out_reg = {
                0,
                (ErmineaVkDeviceSize)((size_t)red_idx * raw_out_elems * sizeof(uint32_t)),
                stage_out_bytes
            };
            rt->vk.CmdCopyBuffer(rt->vk_cmd_buf, rt->cache.dev_buf[out_slot], rt->cache.stg_buf[out_slot], 1, &out_reg);
            red_idx++;
        }
    }

    if (rt->vk_query_pool) {
        rt->vk.CmdWriteTimestamp(rt->vk_cmd_buf, ERMINEA_VK_STAGE_BOTTOM_OF_PIPE_BIT, rt->vk_query_pool, 2);
    }

    if (all_dev_local) {
        bool need_dn_barrier = (red_stage_count > 0u);
        bool copied_dn = false;
        for (uint32_t i = 0; i < rt->spec.num_hot_columns; ++i) {
            if (i < 32u && (download_col_mask & (1u << i)) != 0u) {
                copied_dn = true;
                break;
            }
        }
        if (copied_dn) {
            erminea_vk_barrier(rt, ERMINEA_VK_STAGE_COMPUTE_SHADER_BIT, ERMINEA_VK_STAGE_TRANSFER_BIT,
                               ERMINEA_VK_ACCESS_SHADER_WRITE_BIT, ERMINEA_VK_ACCESS_TRANSFER_READ_BIT);
            for (uint32_t i = 0; i < rt->spec.num_hot_columns; ++i) {
                if (i < 32u && (download_col_mask & (1u << i)) != 0u) {
                    ErmineaVkBufferCopy reg = { 0, 0, rt->cache.sizes[i] };
                    rt->vk.CmdCopyBuffer(rt->vk_cmd_buf, rt->cache.dev_buf[i], rt->cache.stg_buf[i], 1, &reg);
                }
            }
            need_dn_barrier = true;
        }
        if (need_dn_barrier) {
            erminea_vk_barrier(rt, ERMINEA_VK_STAGE_TRANSFER_BIT, ERMINEA_VK_STAGE_HOST_BIT,
                               ERMINEA_VK_ACCESS_TRANSFER_WRITE_BIT, ERMINEA_VK_ACCESS_HOST_READ_BIT);
        }
    } else {
        erminea_vk_barrier(rt, ERMINEA_VK_STAGE_COMPUTE_SHADER_BIT | ERMINEA_VK_STAGE_TRANSFER_BIT,
                           ERMINEA_VK_STAGE_HOST_BIT,
                           ERMINEA_VK_ACCESS_SHADER_WRITE_BIT | ERMINEA_VK_ACCESS_TRANSFER_WRITE_BIT,
                           ERMINEA_VK_ACCESS_HOST_READ_BIT);
    }
    if (rt->vk_query_pool) {
        rt->vk.CmdWriteTimestamp(rt->vk_cmd_buf, ERMINEA_VK_STAGE_BOTTOM_OF_PIPE_BIT, rt->vk_query_pool, 3);
    }
    if (rt->vk.EndCommandBuffer(rt->vk_cmd_buf) != ERMINEA_VK_SUCCESS) return -3;

    ErmineaVkSubmitInfo sub = {
        .sType = ERMINEA_VK_STYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &rt->vk_cmd_buf
    };
    const uint64_t t0 = erminea_now_ns();
    if (rt->vk.QueueSubmit(rt->vk_queue, 1, &sub, rt->vk_fence) != ERMINEA_VK_SUCCESS) return -3;
    if (rt->vk.WaitForFences(rt->vk_device, 1, &rt->vk_fence, 1, UINT64_MAX) != ERMINEA_VK_SUCCESS) return -3;
    const uint64_t host_dt = erminea_now_ns() - t0;

    for (uint32_t i = 0; i < rt->spec.num_hot_columns; ++i) {
        if (i < 32u && (download_col_mask & (1u << i)) != 0u) {
            memcpy(hot_column_ptrs[i], rt->cache.mapped[i], capacity * sizeof(uint32_t));
        }
    }
    if (red_stage_count > 0u && out_steps != NULL) {
        const float *raw_all = (const float *)rt->cache.mapped[out_slot];
        size_t out_off = 0u;
        uint32_t r_i = 0u;
        for (uint32_t s = 0; s < num_stages; ++s) {
            const uint32_t ki = kernel_indices[s];
            const ErmineaKernelGpuDesc kdesc = rt->spec.gpu_kernels[ki];
            const uint32_t num_reds = (kdesc.num_reduces >= 1u && kdesc.num_reduces <= ERMINEA_MAX_REDUCES)
                ? kdesc.num_reduces
                : (kdesc.reduce_op != ERMINEA_REDUCE_NONE ? 1u : 0u);
            if (num_reds == 0u) continue;
            const uint32_t wg = kdesc.gpu_workgroup_size ? kdesc.gpu_workgroup_size : 64u;
            const uint32_t num_wgs = kdesc.gpu_single_workgroup ? 1u : (uint32_t)((capacity + wg - 1u) / wg);
            uint32_t wx = 1u, wy = 1u;
            (void)erminea_calc_grid_2d(num_wgs, &wx, &wy);
            const uint32_t ts = kdesc.tile_steps ? kdesc.tile_steps : 1u;
            const size_t stride = (kdesc.gpu_tree_reduce || kdesc.gpu_single_workgroup) ? ((size_t)wx * (size_t)wy) : capacity;
            const uint32_t out_k = (num_reds > 1u) ? num_reds : 1u;
            const ErmineaReduceOp primary_op = (kdesc.reduce_op != ERMINEA_REDUCE_NONE)
                ? kdesc.reduce_op
                : ((num_reds == 1u) ? kdesc.reduce_ops[0] : ERMINEA_REDUCE_NONE);
            const float *raw_f = raw_all + (size_t)r_i * raw_out_elems;
            float *stage_out = out_steps + out_off;
            for (uint32_t st_i = 0; st_i < ts; ++st_i) {
                for (uint32_t rk = 0; rk < num_reds; ++rk) {
                    const ErmineaReduceOp op = (num_reds > 1u) ? kdesc.reduce_ops[rk] : primary_op;
                    float acc = erminea_reduce_identity(op);
                    const size_t base = ((size_t)st_i * (size_t)out_k + (size_t)rk) * stride;
                    for (size_t w = 0; w < stride; ++w) {
                        acc = erminea_reduce_combine(op, acc, raw_f[base + w]);
                    }
                    stage_out[(size_t)st_i * (size_t)out_k + (size_t)rk] = acc;
                }
            }
            out_off += (size_t)ts * (size_t)out_k;
            r_i++;
        }
    }

    if (out_stats) {
        const double denom = total_steps > 0.0 ? total_steps : 1.0;
        memset(out_stats, 0, sizeof(*out_stats));
        out_stats->executed_backend = ERMINEA_BACKEND_GPU;
        out_stats->used_device_local_vram = all_dev_local;
        out_stats->host_wall_ns = host_dt;
        uint64_t qts[4] = {0};
        if (rt->vk_query_pool &&
            rt->vk.GetQueryPoolResults(rt->vk_device, rt->vk_query_pool, 0, 4, sizeof(qts), qts, sizeof(uint64_t), ERMINEA_VK_QUERY_RESULT_64_WAIT) == ERMINEA_VK_SUCCESS) {
            const double period = (double)rt->gpu_timestamp_period_ns;
            const uint64_t ts_mask = (rt->gpu_timestamp_valid_bits >= 64u)
                ? UINT64_MAX
                : ((rt->gpu_timestamp_valid_bits == 0u) ? 0ULL : ((1ULL << rt->gpu_timestamp_valid_bits) - 1ULL));
            out_stats->gpu_kernel_ns  = (double)((qts[2] - qts[1]) & ts_mask) * period;
            out_stats->gpu_e2e_dma_ns = (double)((qts[3] - qts[0]) & ts_mask) * period;
            out_stats->effective_ns_per_step = out_stats->gpu_kernel_ns / denom;
        } else {
            out_stats->effective_ns_per_step = (double)host_dt / denom;
        }
    }
    return 0;
}

static inline int erminea_rt_dispatch_gpu_tiles(
    ErmineaRuntime *rt,
    void **hot_column_ptrs,
    size_t capacity,
    uint32_t num_tiles,
    float *out_steps,
    ErmineaDispatchStats *out_stats
) {
    return erminea_rt_dispatch_kernel_tiles(rt, 0u, hot_column_ptrs, capacity, num_tiles, out_steps, out_stats);
}

static inline int erminea_rt_dispatch_gpu(
    ErmineaRuntime *rt,
    void **hot_column_ptrs,
    size_t capacity,
    float *out_steps,
    ErmineaDispatchStats *out_stats
) {
    return erminea_rt_dispatch_gpu_tiles(rt, hot_column_ptrs, capacity, 1u, out_steps, out_stats);
}

static inline int erminea_rt_dispatch_tiles(
    ErmineaRuntime *rt,
    void **hot_column_ptrs,
    size_t capacity,
    uint32_t num_tiles,
    bool vram_resident,
    ErmineaBackendPolicy policy,
    float *out_steps,
    ErmineaDispatchStats *out_stats
) {
    if (!rt || !hot_column_ptrs || capacity == 0u || num_tiles == 0u) return -1;
    if (erminea_would_prefer_gpu_tiles(rt, capacity, num_tiles, vram_resident, policy)) {
        (void)erminea_ensure_vulkan_ready(rt);
    }
    const ErmineaBackendPolicy target = erminea_select_backend_tiles(rt, capacity, num_tiles, vram_resident, policy);
    if (target == ERMINEA_BACKEND_GPU) {
        const int rc = erminea_rt_dispatch_gpu_tiles(rt, hot_column_ptrs, capacity, num_tiles, out_steps, out_stats);
        if (rc == 0) return 0;
    }
    return erminea_rt_dispatch_cpu_tiles(rt, hot_column_ptrs, capacity, num_tiles, out_steps, out_stats);
}

static inline int erminea_rt_dispatch(
    ErmineaRuntime *rt,
    void **hot_column_ptrs,
    size_t capacity,
    bool vram_resident,
    ErmineaBackendPolicy policy,
    float *out_steps,
    ErmineaDispatchStats *out_stats
) {
    return erminea_rt_dispatch_tiles(rt, hot_column_ptrs, capacity, 1u, vram_resident, policy, out_steps, out_stats);
}

static inline void erminea_rt_destroy(ErmineaRuntime *rt) {
    if (!rt) return;
    erminea_cleanup_vulkan(rt);
    if (rt->cpu_dl_handle) {
        dlclose(rt->cpu_dl_handle);
    }
    memset(rt, 0, sizeof(*rt));
}

#ifdef __cplusplus
}
#endif

#endif /* ERMINEA_RT_H */
