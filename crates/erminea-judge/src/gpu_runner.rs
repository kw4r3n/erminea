//! `gpu_runner`: Zero-`ash` pure-`std` headless Vulkan 1.3 Compute runner loading
//! `libvulkan.so.1` dynamically via `dlopen` / `vkGetInstanceProcAddr` (~39 functions).
//! Eliminates 150,000+ lines of generated `ash` bindings while preserving full
//! `VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT` GDDR6X/HBM VRAM DMA staging and 4-point
//! `VK_QUERY_TYPE_TIMESTAMP` profiling.

use crate::dynlib::DynLib;
use std::ffi::{c_char, c_void, CStr, CString};
use std::mem::{size_of, size_of_val, transmute};
use std::ptr::{self, null, null_mut};
use std::time::Instant;

#[derive(Debug, Clone, PartialEq)]
pub struct VulkanDeviceProbe {
    pub available: bool,
    pub device_name: Option<String>,
    pub device_type: Option<String>,
    pub api_version: Option<String>,
    pub timestamp_period_ns: Option<f32>,
    pub timestamp_valid_bits: Option<u32>,
    pub note: Option<String>,
}

erminea_spec::impl_struct_to_json!(VulkanDeviceProbe {
    available,
    device_name,
    device_type,
    api_version,
    timestamp_period_ns,
    timestamp_valid_bits,
    note,
});

#[derive(Debug, Clone, PartialEq)]
pub struct GpuPerfMetrics {
    pub device_name: String,
    pub vram_device_local: bool,
    pub iterations: u32,
    pub trials: usize,
    pub gpu_timestamp_supported: bool,
    pub total_gpu_ns: Option<u64>,
    pub per_iter_gpu_ns: Option<f64>,
    pub iqr_ns: f64,
    pub single_e2e_with_dma_gpu_ns: Option<f64>,
    pub total_host_wall_ns: u64,
}

erminea_spec::impl_struct_to_json!(GpuPerfMetrics {
    device_name,
    vram_device_local,
    iterations,
    trials,
    gpu_timestamp_supported,
    total_gpu_ns,
    per_iter_gpu_ns,
    iqr_ns,
    single_e2e_with_dma_gpu_ns,
    total_host_wall_ns,
});

type VkFlags = u32;
type VkDeviceSize = u64;
type VkHandle = *mut c_void;
type VkNonDispatch = u64;
type VkResult = i32;

const VK_SUCCESS: VkResult = 0;
const VK_TIMEOUT: VkResult = 2;
const VK_INCOMPLETE: VkResult = 5;
const FENCE_TIMEOUT_NS: u64 = 5_000_000_000;

const STYPE_APPLICATION_INFO: u32 = 0;
const STYPE_INSTANCE_CREATE_INFO: u32 = 1;
const STYPE_DEVICE_QUEUE_CREATE_INFO: u32 = 2;
const STYPE_DEVICE_CREATE_INFO: u32 = 3;
const STYPE_SUBMIT_INFO: u32 = 4;
const STYPE_MEMORY_ALLOCATE_INFO: u32 = 5;
const STYPE_FENCE_CREATE_INFO: u32 = 8;
const STYPE_QUERY_POOL_CREATE_INFO: u32 = 9;
const STYPE_BUFFER_CREATE_INFO: u32 = 12;
const STYPE_SHADER_MODULE_CREATE_INFO: u32 = 16;
const STYPE_SHADER_STAGE_CREATE_INFO: u32 = 18;
const STYPE_COMPUTE_PIPELINE_CREATE_INFO: u32 = 29;
const STYPE_PIPELINE_LAYOUT_CREATE_INFO: u32 = 30;
const STYPE_DSL_CREATE_INFO: u32 = 32;
const STYPE_DESC_POOL_CREATE_INFO: u32 = 33;
const STYPE_DESC_SET_ALLOC_INFO: u32 = 34;
const STYPE_WRITE_DESC_SET: u32 = 35;
const STYPE_CMD_POOL_CREATE_INFO: u32 = 39;
const STYPE_CMD_BUF_ALLOC_INFO: u32 = 40;
const STYPE_CMD_BUF_BEGIN_INFO: u32 = 42;
const STYPE_MEMORY_BARRIER: u32 = 46;

const VK_QUEUE_COMPUTE_BIT: VkFlags = 0x0000_0002;
const VK_MEM_DEVICE_LOCAL_BIT: VkFlags = 0x0000_0001;
const VK_MEM_HOST_VISIBLE_BIT: VkFlags = 0x0000_0002;
const VK_MEM_HOST_COHERENT_BIT: VkFlags = 0x0000_0004;
const VK_BUF_TRANSFER_SRC_BIT: VkFlags = 0x0000_0001;
const VK_BUF_TRANSFER_DST_BIT: VkFlags = 0x0000_0002;
const VK_BUF_STORAGE_BUFFER_BIT: VkFlags = 0x0000_0020;
const VK_DESC_TYPE_STORAGE_BUFFER: u32 = 7;
const VK_SHADER_STAGE_COMPUTE_BIT: VkFlags = 0x0000_0020;
const VK_PIPELINE_BIND_COMPUTE: u32 = 1;
const VK_CMD_POOL_RESET_BUFFER_BIT: VkFlags = 0x0000_0002;
const VK_CMD_BUF_ONE_TIME_SUBMIT_BIT: VkFlags = 0x0000_0001;
const VK_QUERY_TYPE_TIMESTAMP: u32 = 2;
const VK_QUERY_RESULT_64_WAIT: VkFlags = 0x0000_0003;

const VK_STAGE_TOP_OF_PIPE_BIT: VkFlags = 0x0000_0001;
const VK_STAGE_COMPUTE_SHADER_BIT: VkFlags = 0x0000_0800;
const VK_STAGE_TRANSFER_BIT: VkFlags = 0x0000_1000;
const VK_STAGE_BOTTOM_OF_PIPE_BIT: VkFlags = 0x0000_2000;
const VK_STAGE_HOST_BIT: VkFlags = 0x0000_4000;

const VK_ACCESS_SHADER_READ_BIT: VkFlags = 0x0000_0020;
const VK_ACCESS_SHADER_WRITE_BIT: VkFlags = 0x0000_0040;
const VK_ACCESS_TRANSFER_READ_BIT: VkFlags = 0x0000_0800;
const VK_ACCESS_TRANSFER_WRITE_BIT: VkFlags = 0x0000_1000;
const VK_ACCESS_HOST_READ_BIT: VkFlags = 0x0000_2000;

const fn make_vk_version(major: u32, minor: u32, patch: u32) -> u32 {
    (major << 22) | (minor << 12) | patch
}

fn format_vk_version(v: u32) -> String {
    format!("{}.{}.{}", v >> 22, (v >> 12) & 0x3ff, v & 0xfff)
}

fn device_type_rank(dt: u32) -> u32 {
    match dt {
        2 => 4, // DISCRETE_GPU
        1 => 3, // INTEGRATED_GPU
        3 => 2, // VIRTUAL_GPU
        4 => 1, // CPU
        _ => 0,
    }
}

fn device_type_label(dt: u32) -> &'static str {
    match dt {
        2 => "DISCRETE_GPU",
        1 => "INTEGRATED_GPU",
        3 => "VIRTUAL_GPU",
        4 => "CPU",
        _ => "OTHER",
    }
}

#[repr(C)]
struct VkApplicationInfo {
    s_type: u32,
    p_next: *const c_void,
    p_application_name: *const c_char,
    application_version: u32,
    p_engine_name: *const c_char,
    engine_version: u32,
    api_version: u32,
}

#[repr(C)]
struct VkInstanceCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: VkFlags,
    p_application_info: *const VkApplicationInfo,
    enabled_layer_count: u32,
    pp_enabled_layer_names: *const *const c_char,
    enabled_extension_count: u32,
    pp_enabled_extension_names: *const *const c_char,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct VkQueueFamilyProperties {
    queue_flags: VkFlags,
    queue_count: u32,
    timestamp_valid_bits: u32,
    min_image_transfer_granularity: [u32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct VkMemoryType {
    property_flags: VkFlags,
    heap_index: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct VkMemoryHeap {
    size: VkDeviceSize,
    flags: VkFlags,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct VkPhysicalDeviceMemoryProperties {
    memory_type_count: u32,
    memory_types: [VkMemoryType; 32],
    memory_heap_count: u32,
    memory_heaps: [VkMemoryHeap; 16],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct VkMemoryRequirements {
    size: VkDeviceSize,
    alignment: VkDeviceSize,
    memory_type_bits: u32,
}

#[repr(C)]
struct VkDeviceQueueCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: VkFlags,
    queue_family_index: u32,
    queue_count: u32,
    p_queue_priorities: *const f32,
}

#[repr(C)]
struct VkDeviceCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: VkFlags,
    queue_create_info_count: u32,
    p_queue_create_infos: *const VkDeviceQueueCreateInfo,
    enabled_layer_count: u32,
    pp_enabled_layer_names: *const *const c_char,
    enabled_extension_count: u32,
    pp_enabled_extension_names: *const *const c_char,
    p_enabled_features: *const c_void,
}

#[repr(C)]
struct VkCommandPoolCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: VkFlags,
    queue_family_index: u32,
}

#[repr(C)]
struct VkCommandBufferAllocateInfo {
    s_type: u32,
    p_next: *const c_void,
    command_pool: VkNonDispatch,
    level: u32,
    command_buffer_count: u32,
}

#[repr(C)]
struct VkCommandBufferBeginInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: VkFlags,
    p_inheritance_info: *const c_void,
}

#[repr(C)]
struct VkFenceCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: VkFlags,
}

#[repr(C)]
struct VkQueryPoolCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: VkFlags,
    query_type: u32,
    query_count: u32,
    pipeline_statistics: VkFlags,
}

#[repr(C)]
struct VkBufferCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: VkFlags,
    size: VkDeviceSize,
    usage: VkFlags,
    sharing_mode: u32,
    queue_family_index_count: u32,
    p_queue_family_indices: *const u32,
}

#[repr(C)]
struct VkMemoryAllocateInfo {
    s_type: u32,
    p_next: *const c_void,
    allocation_size: VkDeviceSize,
    memory_type_index: u32,
}

#[repr(C)]
struct VkBufferCopy {
    src_offset: VkDeviceSize,
    dst_offset: VkDeviceSize,
    size: VkDeviceSize,
}

#[repr(C)]
struct VkMemoryBarrier {
    s_type: u32,
    p_next: *const c_void,
    src_access_mask: VkFlags,
    dst_access_mask: VkFlags,
}

#[repr(C)]
struct VkShaderModuleCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: VkFlags,
    code_size: usize,
    p_code: *const u32,
}

#[repr(C)]
struct VkDescriptorSetLayoutBinding {
    binding: u32,
    descriptor_type: u32,
    descriptor_count: u32,
    stage_flags: VkFlags,
    p_immutable_samplers: *const c_void,
}

#[repr(C)]
struct VkDescriptorSetLayoutCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: VkFlags,
    binding_count: u32,
    p_bindings: *const VkDescriptorSetLayoutBinding,
}

#[repr(C)]
struct VkPipelineLayoutCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: VkFlags,
    set_layout_count: u32,
    p_set_layouts: *const VkNonDispatch,
    push_constant_range_count: u32,
    p_push_constant_ranges: *const c_void,
}

#[repr(C)]
struct VkPipelineShaderStageCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: VkFlags,
    stage: VkFlags,
    module: VkNonDispatch,
    p_name: *const c_char,
    p_specialization_info: *const c_void,
}

#[repr(C)]
struct VkComputePipelineCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: VkFlags,
    stage: VkPipelineShaderStageCreateInfo,
    layout: VkNonDispatch,
    base_pipeline_handle: VkNonDispatch,
    base_pipeline_index: i32,
}

#[repr(C)]
struct VkDescriptorPoolSize {
    ty: u32,
    descriptor_count: u32,
}

#[repr(C)]
struct VkDescriptorPoolCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: VkFlags,
    max_sets: u32,
    pool_size_count: u32,
    p_pool_sizes: *const VkDescriptorPoolSize,
}

#[repr(C)]
struct VkDescriptorSetAllocateInfo {
    s_type: u32,
    p_next: *const c_void,
    descriptor_pool: VkNonDispatch,
    descriptor_set_count: u32,
    p_set_layouts: *const VkNonDispatch,
}

#[repr(C)]
struct VkDescriptorBufferInfo {
    buffer: VkNonDispatch,
    offset: VkDeviceSize,
    range: VkDeviceSize,
}

#[repr(C)]
struct VkWriteDescriptorSet {
    s_type: u32,
    p_next: *const c_void,
    dst_set: VkNonDispatch,
    dst_binding: u32,
    dst_array_element: u32,
    descriptor_count: u32,
    descriptor_type: u32,
    p_image_info: *const c_void,
    p_buffer_info: *const VkDescriptorBufferInfo,
    p_texel_buffer_view: *const c_void,
}

#[repr(C)]
struct VkSubmitInfo {
    s_type: u32,
    p_next: *const c_void,
    wait_semaphore_count: u32,
    p_wait_semaphores: *const VkNonDispatch,
    p_wait_dst_stage_mask: *const VkFlags,
    command_buffer_count: u32,
    p_command_buffers: *const VkHandle,
    signal_semaphore_count: u32,
    p_signal_semaphores: *const VkNonDispatch,
}

type PfnGetInstanceProcAddr = unsafe extern "C" fn(VkHandle, *const c_char) -> *mut c_void;

struct VkInstanceFns {
    destroy_instance: unsafe extern "C" fn(VkHandle, *const c_void),
    enumerate_physical_devices:
        unsafe extern "C" fn(VkHandle, *mut u32, *mut VkHandle) -> VkResult,
    get_physical_device_properties: unsafe extern "C" fn(VkHandle, *mut c_void),
    get_physical_device_queue_family_properties:
        unsafe extern "C" fn(VkHandle, *mut u32, *mut VkQueueFamilyProperties),
    get_physical_device_memory_properties:
        unsafe extern "C" fn(VkHandle, *mut VkPhysicalDeviceMemoryProperties),
    create_device: unsafe extern "C" fn(
        VkHandle,
        *const VkDeviceCreateInfo,
        *const c_void,
        *mut VkHandle,
    ) -> VkResult,
}

struct VkDeviceFns {
    destroy_device: unsafe extern "C" fn(VkHandle, *const c_void),
    get_device_queue: unsafe extern "C" fn(VkHandle, u32, u32, *mut VkHandle),
    device_wait_idle: unsafe extern "C" fn(VkHandle) -> VkResult,
    create_buffer: unsafe extern "C" fn(
        VkHandle,
        *const VkBufferCreateInfo,
        *const c_void,
        *mut VkNonDispatch,
    ) -> VkResult,
    destroy_buffer: unsafe extern "C" fn(VkHandle, VkNonDispatch, *const c_void),
    get_buffer_memory_requirements:
        unsafe extern "C" fn(VkHandle, VkNonDispatch, *mut VkMemoryRequirements),
    allocate_memory: unsafe extern "C" fn(
        VkHandle,
        *const VkMemoryAllocateInfo,
        *const c_void,
        *mut VkNonDispatch,
    ) -> VkResult,
    free_memory: unsafe extern "C" fn(VkHandle, VkNonDispatch, *const c_void),
    bind_buffer_memory:
        unsafe extern "C" fn(VkHandle, VkNonDispatch, VkNonDispatch, VkDeviceSize) -> VkResult,
    map_memory: unsafe extern "C" fn(
        VkHandle,
        VkNonDispatch,
        VkDeviceSize,
        VkDeviceSize,
        VkFlags,
        *mut *mut c_void,
    ) -> VkResult,
    unmap_memory: unsafe extern "C" fn(VkHandle, VkNonDispatch),
    create_shader_module: unsafe extern "C" fn(
        VkHandle,
        *const VkShaderModuleCreateInfo,
        *const c_void,
        *mut VkNonDispatch,
    ) -> VkResult,
    destroy_shader_module: unsafe extern "C" fn(VkHandle, VkNonDispatch, *const c_void),
    create_descriptor_set_layout: unsafe extern "C" fn(
        VkHandle,
        *const VkDescriptorSetLayoutCreateInfo,
        *const c_void,
        *mut VkNonDispatch,
    ) -> VkResult,
    destroy_descriptor_set_layout: unsafe extern "C" fn(VkHandle, VkNonDispatch, *const c_void),
    create_pipeline_layout: unsafe extern "C" fn(
        VkHandle,
        *const VkPipelineLayoutCreateInfo,
        *const c_void,
        *mut VkNonDispatch,
    ) -> VkResult,
    destroy_pipeline_layout: unsafe extern "C" fn(VkHandle, VkNonDispatch, *const c_void),
    create_compute_pipelines: unsafe extern "C" fn(
        VkHandle,
        VkNonDispatch,
        u32,
        *const VkComputePipelineCreateInfo,
        *const c_void,
        *mut VkNonDispatch,
    ) -> VkResult,
    destroy_pipeline: unsafe extern "C" fn(VkHandle, VkNonDispatch, *const c_void),
    create_descriptor_pool: unsafe extern "C" fn(
        VkHandle,
        *const VkDescriptorPoolCreateInfo,
        *const c_void,
        *mut VkNonDispatch,
    ) -> VkResult,
    destroy_descriptor_pool: unsafe extern "C" fn(VkHandle, VkNonDispatch, *const c_void),
    allocate_descriptor_sets: unsafe extern "C" fn(
        VkHandle,
        *const VkDescriptorSetAllocateInfo,
        *mut VkNonDispatch,
    ) -> VkResult,
    update_descriptor_sets:
        unsafe extern "C" fn(VkHandle, u32, *const VkWriteDescriptorSet, u32, *const c_void),
    create_command_pool: unsafe extern "C" fn(
        VkHandle,
        *const VkCommandPoolCreateInfo,
        *const c_void,
        *mut VkNonDispatch,
    ) -> VkResult,
    destroy_command_pool: unsafe extern "C" fn(VkHandle, VkNonDispatch, *const c_void),
    allocate_command_buffers: unsafe extern "C" fn(
        VkHandle,
        *const VkCommandBufferAllocateInfo,
        *mut VkHandle,
    ) -> VkResult,
    reset_command_buffer: unsafe extern "C" fn(VkHandle, VkFlags) -> VkResult,
    begin_command_buffer:
        unsafe extern "C" fn(VkHandle, *const VkCommandBufferBeginInfo) -> VkResult,
    end_command_buffer: unsafe extern "C" fn(VkHandle) -> VkResult,
    cmd_copy_buffer:
        unsafe extern "C" fn(VkHandle, VkNonDispatch, VkNonDispatch, u32, *const VkBufferCopy),
    cmd_pipeline_barrier: unsafe extern "C" fn(
        VkHandle,
        VkFlags,
        VkFlags,
        VkFlags,
        u32,
        *const VkMemoryBarrier,
        u32,
        *const c_void,
        u32,
        *const c_void,
    ),
    cmd_bind_pipeline: unsafe extern "C" fn(VkHandle, u32, VkNonDispatch),
    cmd_bind_descriptor_sets: unsafe extern "C" fn(
        VkHandle,
        u32,
        VkNonDispatch,
        u32,
        u32,
        *const VkNonDispatch,
        u32,
        *const u32,
    ),
    cmd_dispatch: unsafe extern "C" fn(VkHandle, u32, u32, u32),
    cmd_reset_query_pool: unsafe extern "C" fn(VkHandle, VkNonDispatch, u32, u32),
    cmd_write_timestamp: unsafe extern "C" fn(VkHandle, VkFlags, VkNonDispatch, u32),
    create_fence: unsafe extern "C" fn(
        VkHandle,
        *const VkFenceCreateInfo,
        *const c_void,
        *mut VkNonDispatch,
    ) -> VkResult,
    destroy_fence: unsafe extern "C" fn(VkHandle, VkNonDispatch, *const c_void),
    reset_fences: unsafe extern "C" fn(VkHandle, u32, *const VkNonDispatch) -> VkResult,
    wait_for_fences:
        unsafe extern "C" fn(VkHandle, u32, *const VkNonDispatch, u32, u64) -> VkResult,
    queue_submit:
        unsafe extern "C" fn(VkHandle, u32, *const VkSubmitInfo, VkNonDispatch) -> VkResult,
    create_query_pool: unsafe extern "C" fn(
        VkHandle,
        *const VkQueryPoolCreateInfo,
        *const c_void,
        *mut VkNonDispatch,
    ) -> VkResult,
    destroy_query_pool: unsafe extern "C" fn(VkHandle, VkNonDispatch, *const c_void),
    get_query_pool_results: unsafe extern "C" fn(
        VkHandle,
        VkNonDispatch,
        u32,
        u32,
        usize,
        *mut c_void,
        VkDeviceSize,
        VkFlags,
    ) -> VkResult,
}

unsafe fn load_proc<F: Copy>(
    gipa: PfnGetInstanceProcAddr,
    inst: VkHandle,
    name: &'static CStr,
) -> Result<F, String> {
    let p = gipa(inst, name.as_ptr());
    if p.is_null() {
        return Err(format!("Vulkan symbol `{name:?}` resolved to NULL"));
    }
    assert_eq!(size_of::<F>(), size_of::<*mut c_void>());
    Ok(ptr::read(&p as *const *mut c_void as *const F))
}

fn open_vulkan_loader_and_instance() -> Result<(DynLib, PfnGetInstanceProcAddr, VkHandle, VkInstanceFns), String> {
    let lib = DynLib::open_cstr(c"libvulkan.so.1")
        .or_else(|_| DynLib::open_cstr(c"libvulkan.so"))
        .or_else(|_| DynLib::open_cstr(c"libvulkan.1.dylib"))
        .or_else(|_| DynLib::open_cstr(c"libMoltenVK.dylib"))
        .map_err(|e| format!("libvulkan loader not found: {e}"))?;

    let gipa_raw = lib.get_raw("vkGetInstanceProcAddr")?;
    let gipa: PfnGetInstanceProcAddr = unsafe { transmute(gipa_raw) };

    type PfnCreateInstance = unsafe extern "C" fn(
        *const VkInstanceCreateInfo,
        *const c_void,
        *mut VkHandle,
    ) -> VkResult;
    let create_instance: PfnCreateInstance =
        unsafe { load_proc(gipa, null_mut(), c"vkCreateInstance")? };

    let mut app = VkApplicationInfo {
        s_type: STYPE_APPLICATION_INFO,
        p_next: null(),
        p_application_name: c"erminea-compute".as_ptr(),
        application_version: 1,
        p_engine_name: null(),
        engine_version: 0,
        api_version: make_vk_version(1, 3, 0),
    };
    let make_ici = |app_ref: &VkApplicationInfo| VkInstanceCreateInfo {
        s_type: STYPE_INSTANCE_CREATE_INFO,
        p_next: null(),
        flags: 0,
        p_application_info: app_ref,
        enabled_layer_count: 0,
        pp_enabled_layer_names: null(),
        enabled_extension_count: 0,
        pp_enabled_extension_names: null(),
    };

    let mut inst: VkHandle = null_mut();
    let ici_v13 = make_ici(&app);
    let mut rc = unsafe { create_instance(&ici_v13, null(), &mut inst) };
    if rc != VK_SUCCESS {
        app.api_version = make_vk_version(1, 1, 0);
        let ici_v11 = make_ici(&app);
        rc = unsafe { create_instance(&ici_v11, null(), &mut inst) };
        if rc != VK_SUCCESS {
            return Err(format!("vkCreateInstance failed (code {rc})"));
        }
    }

    let destroy_instance: unsafe extern "C" fn(VkHandle, *const c_void) =
        unsafe { load_proc(gipa, inst, c"vkDestroyInstance")? };
    let ifns = (|| -> Result<VkInstanceFns, String> {
        unsafe {
            Ok(VkInstanceFns {
                destroy_instance,
                enumerate_physical_devices: load_proc(gipa, inst, c"vkEnumeratePhysicalDevices")?,
                get_physical_device_properties: load_proc(
                    gipa,
                    inst,
                    c"vkGetPhysicalDeviceProperties",
                )?,
                get_physical_device_queue_family_properties: load_proc(
                    gipa,
                    inst,
                    c"vkGetPhysicalDeviceQueueFamilyProperties",
                )?,
                get_physical_device_memory_properties: load_proc(
                    gipa,
                    inst,
                    c"vkGetPhysicalDeviceMemoryProperties",
                )?,
                create_device: load_proc(gipa, inst, c"vkCreateDevice")?,
            })
        }
    })()
    .inspect_err(|_| {
        unsafe { destroy_instance(inst, null()) };
    })?;

    Ok((lib, gipa, inst, ifns))
}

struct SelectedPhysDev {
    pdev: VkHandle,
    api_version: u32,
    device_type: u32,
    device_name: String,
    timestamp_period_ns: f32,
    queue_family_index: u32,
    timestamp_valid_bits: u32,
}

/// Decodes `VkPhysicalDeviceProperties` (824 bytes on 64-bit Vulkan ABI: `apiVersion` @ 0,
/// `deviceType` @ 16, `deviceName` @ 20..276, `limits.timestampPeriod` @ 720).
fn read_phys_device_props(ifns: &VkInstanceFns, pdev: VkHandle) -> (u32, u32, String, f32) {
    let mut aligned_buf = [0u64; 112]; // 896 bytes >= 824
    unsafe {
        (ifns.get_physical_device_properties)(pdev, aligned_buf.as_mut_ptr().cast::<c_void>());
    }
    let bytes: &[u8] = unsafe {
        std::slice::from_raw_parts(aligned_buf.as_ptr().cast::<u8>(), aligned_buf.len() * 8)
    };
    let api_version = u32::from_ne_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    let device_type = u32::from_ne_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
    let ts_period = f32::from_ne_bytes([bytes[720], bytes[721], bytes[722], bytes[723]]);
    let name_slice = &bytes[20..276];
    let nul_pos = name_slice.iter().position(|&b| b == 0).unwrap_or(256);
    let device_name = String::from_utf8_lossy(&name_slice[..nul_pos]).into_owned();
    (api_version, device_type, device_name, ts_period)
}

fn select_compute_device(inst: VkHandle, ifns: &VkInstanceFns) -> Result<SelectedPhysDev, String> {
    let mut count = 0u32;
    let rc = unsafe { (ifns.enumerate_physical_devices)(inst, &mut count, null_mut()) };
    if (rc != VK_SUCCESS && rc != VK_INCOMPLETE) || count == 0 {
        return Err("no Vulkan physical devices reported by ICD loader".to_string());
    }
    let mut pdevs = vec![null_mut(); count as usize];
    let rc2 = unsafe { (ifns.enumerate_physical_devices)(inst, &mut count, pdevs.as_mut_ptr()) };
    if rc2 != VK_SUCCESS && rc2 != VK_INCOMPLETE {
        return Err(format!("vkEnumeratePhysicalDevices failed (code {rc2})"));
    }
    pdevs.truncate((count as usize).min(pdevs.len()));

    let mut candidates: Vec<(usize, SelectedPhysDev)> = Vec::new();
    for (dev_idx, pdev) in pdevs.into_iter().enumerate() {
        let (api_ver, dev_type, dev_name, ts_period) = read_phys_device_props(ifns, pdev);
        let mut qf_count = 0u32;
        unsafe {
            (ifns.get_physical_device_queue_family_properties)(pdev, &mut qf_count, null_mut());
        }
        let mut qfs = vec![VkQueueFamilyProperties::default(); qf_count as usize];
        unsafe {
            (ifns.get_physical_device_queue_family_properties)(
                pdev,
                &mut qf_count,
                qfs.as_mut_ptr(),
            );
        }
        qfs.truncate((qf_count as usize).min(qfs.len()));
        for (qfi, qf) in qfs.iter().enumerate() {
            if (qf.queue_flags & VK_QUEUE_COMPUTE_BIT) != 0 {
                candidates.push((
                    dev_idx,
                    SelectedPhysDev {
                        pdev,
                        api_version: api_ver,
                        device_type: dev_type,
                        device_name: dev_name,
                        timestamp_period_ns: if ts_period > 0.0 { ts_period } else { 1.0 },
                        queue_family_index: qfi as u32,
                        timestamp_valid_bits: qf.timestamp_valid_bits,
                    },
                ));
                break;
            }
        }
    }

    if candidates.is_empty() {
        return Err("no Vulkan device with VK_QUEUE_COMPUTE_BIT found".to_string());
    }

    if let Ok(sel_env) = std::env::var("ERMINEA_VK_DEVICE") {
        let needle = sel_env.trim();
        if !needle.is_empty() {
            if let Ok(target_idx) = needle.parse::<usize>() {
                return candidates
                    .into_iter()
                    .find(|(idx, _)| *idx == target_idx)
                    .map(|(_, dev)| dev)
                    .ok_or_else(|| {
                        format!(
                            "ERMINEA_VK_DEVICE={target_idx} did not match any compute-capable Vulkan device"
                        )
                    });
            }
            let needle_lc = needle.to_ascii_lowercase();
            let avail: Vec<String> = candidates
                .iter()
                .map(|(idx, d)| format!("{idx}:{}", d.device_name))
                .collect();
            return candidates
                .into_iter()
                .find(|(_, d)| d.device_name.to_ascii_lowercase().contains(&needle_lc))
                .map(|(_, dev)| dev)
                .ok_or_else(|| {
                    format!(
                        "ERMINEA_VK_DEVICE={needle:?} did not match any compute device (available: {})",
                        avail.join(", ")
                    )
                });
        }
    }

    candidates
        .into_iter()
        .max_by_key(|(_, d)| device_type_rank(d.device_type))
        .map(|(_, dev)| dev)
        .ok_or_else(|| "no Vulkan device with VK_QUEUE_COMPUTE_BIT found".to_string())
}

/// Probes headless Vulkan compute availability and hardware timestamp resolution without panicking.
pub fn probe_vulkan_device() -> VulkanDeviceProbe {
    let (_lib, _gipa, inst, ifns) = match open_vulkan_loader_and_instance() {
        Ok(v) => v,
        Err(reason) => {
            return VulkanDeviceProbe {
                available: false,
                device_name: None,
                device_type: None,
                api_version: None,
                timestamp_period_ns: None,
                timestamp_valid_bits: None,
                note: Some(reason),
            }
        }
    };

    let probe = match select_compute_device(inst, &ifns) {
        Ok(sel) => VulkanDeviceProbe {
            available: true,
            device_name: Some(sel.device_name),
            device_type: Some(device_type_label(sel.device_type).to_string()),
            api_version: Some(format_vk_version(sel.api_version)),
            timestamp_period_ns: Some(sel.timestamp_period_ns),
            timestamp_valid_bits: Some(sel.timestamp_valid_bits),
            note: None,
        },
        Err(reason) => VulkanDeviceProbe {
            available: false,
            device_name: None,
            device_type: None,
            api_version: None,
            timestamp_period_ns: None,
            timestamp_valid_bits: None,
            note: Some(reason),
        },
    };

    unsafe {
        (ifns.destroy_instance)(inst, null());
    }
    probe
}

fn find_memory_type_index(
    mem_req: &VkMemoryRequirements,
    mem_props: &VkPhysicalDeviceMemoryProperties,
    required: VkFlags,
    excluded: VkFlags,
) -> Option<u32> {
    let count = (mem_props.memory_type_count as usize).min(32);
    for (i, mt) in mem_props.memory_types[..count].iter().enumerate() {
        if (mem_req.memory_type_bits & (1u32 << i)) != 0
            && (mt.property_flags & required) == required
            && (mt.property_flags & excluded) == 0
        {
            return Some(i as u32);
        }
    }
    None
}

fn find_pure_device_local_memory_type(
    mem_req: &VkMemoryRequirements,
    mem_props: &VkPhysicalDeviceMemoryProperties,
) -> Option<u32> {
    find_memory_type_index(
        mem_req,
        mem_props,
        VK_MEM_DEVICE_LOCAL_BIT,
        VK_MEM_HOST_VISIBLE_BIT,
    )
    .or_else(|| find_memory_type_index(mem_req, mem_props, VK_MEM_DEVICE_LOCAL_BIT, 0))
}

unsafe fn load_device_fns(gipa: PfnGetInstanceProcAddr, inst: VkHandle) -> Result<VkDeviceFns, String> {
    Ok(VkDeviceFns {
        destroy_device: load_proc(gipa, inst, c"vkDestroyDevice")?,
        get_device_queue: load_proc(gipa, inst, c"vkGetDeviceQueue")?,
        device_wait_idle: load_proc(gipa, inst, c"vkDeviceWaitIdle")?,
        create_buffer: load_proc(gipa, inst, c"vkCreateBuffer")?,
        destroy_buffer: load_proc(gipa, inst, c"vkDestroyBuffer")?,
        get_buffer_memory_requirements: load_proc(
            gipa,
            inst,
            c"vkGetBufferMemoryRequirements",
        )?,
        allocate_memory: load_proc(gipa, inst, c"vkAllocateMemory")?,
        free_memory: load_proc(gipa, inst, c"vkFreeMemory")?,
        bind_buffer_memory: load_proc(gipa, inst, c"vkBindBufferMemory")?,
        map_memory: load_proc(gipa, inst, c"vkMapMemory")?,
        unmap_memory: load_proc(gipa, inst, c"vkUnmapMemory")?,
        create_shader_module: load_proc(gipa, inst, c"vkCreateShaderModule")?,
        destroy_shader_module: load_proc(gipa, inst, c"vkDestroyShaderModule")?,
        create_descriptor_set_layout: load_proc(gipa, inst, c"vkCreateDescriptorSetLayout")?,
        destroy_descriptor_set_layout: load_proc(gipa, inst, c"vkDestroyDescriptorSetLayout")?,
        create_pipeline_layout: load_proc(gipa, inst, c"vkCreatePipelineLayout")?,
        destroy_pipeline_layout: load_proc(gipa, inst, c"vkDestroyPipelineLayout")?,
        create_compute_pipelines: load_proc(gipa, inst, c"vkCreateComputePipelines")?,
        destroy_pipeline: load_proc(gipa, inst, c"vkDestroyPipeline")?,
        create_descriptor_pool: load_proc(gipa, inst, c"vkCreateDescriptorPool")?,
        destroy_descriptor_pool: load_proc(gipa, inst, c"vkDestroyDescriptorPool")?,
        allocate_descriptor_sets: load_proc(gipa, inst, c"vkAllocateDescriptorSets")?,
        update_descriptor_sets: load_proc(gipa, inst, c"vkUpdateDescriptorSets")?,
        create_command_pool: load_proc(gipa, inst, c"vkCreateCommandPool")?,
        destroy_command_pool: load_proc(gipa, inst, c"vkDestroyCommandPool")?,
        allocate_command_buffers: load_proc(gipa, inst, c"vkAllocateCommandBuffers")?,
        reset_command_buffer: load_proc(gipa, inst, c"vkResetCommandBuffer")?,
        begin_command_buffer: load_proc(gipa, inst, c"vkBeginCommandBuffer")?,
        end_command_buffer: load_proc(gipa, inst, c"vkEndCommandBuffer")?,
        cmd_copy_buffer: load_proc(gipa, inst, c"vkCmdCopyBuffer")?,
        cmd_pipeline_barrier: load_proc(gipa, inst, c"vkCmdPipelineBarrier")?,
        cmd_bind_pipeline: load_proc(gipa, inst, c"vkCmdBindPipeline")?,
        cmd_bind_descriptor_sets: load_proc(gipa, inst, c"vkCmdBindDescriptorSets")?,
        cmd_dispatch: load_proc(gipa, inst, c"vkCmdDispatch")?,
        cmd_reset_query_pool: load_proc(gipa, inst, c"vkCmdResetQueryPool")?,
        cmd_write_timestamp: load_proc(gipa, inst, c"vkCmdWriteTimestamp")?,
        create_fence: load_proc(gipa, inst, c"vkCreateFence")?,
        destroy_fence: load_proc(gipa, inst, c"vkDestroyFence")?,
        reset_fences: load_proc(gipa, inst, c"vkResetFences")?,
        wait_for_fences: load_proc(gipa, inst, c"vkWaitForFences")?,
        queue_submit: load_proc(gipa, inst, c"vkQueueSubmit")?,
        create_query_pool: load_proc(gipa, inst, c"vkCreateQueryPool")?,
        destroy_query_pool: load_proc(gipa, inst, c"vkDestroyQueryPool")?,
        get_query_pool_results: load_proc(gipa, inst, c"vkGetQueryPoolResults")?,
    })
}

struct GpuStorageSlot<'a, T: Copy> {
    device: VkHandle,
    dfns: &'a VkDeviceFns,
    staging_buffer: VkNonDispatch,
    staging_memory: VkNonDispatch,
    mapped_ptr: *mut T,
    device_buffer: Option<VkNonDispatch>,
    device_memory: Option<VkNonDispatch>,
    len_elems: usize,
    byte_size: VkDeviceSize,
}

impl<'a, T: Copy> GpuStorageSlot<'a, T> {
    fn create(
        device: VkHandle,
        dfns: &'a VkDeviceFns,
        mem_props: &VkPhysicalDeviceMemoryProperties,
        init_data: &[T],
        request_device_local: bool,
    ) -> Result<Self, String> {
        let len_elems = init_data.len();
        let byte_size = (size_of_val(init_data).max(4)) as VkDeviceSize;
        let staging_usage = if request_device_local {
            VK_BUF_TRANSFER_SRC_BIT | VK_BUF_TRANSFER_DST_BIT | VK_BUF_STORAGE_BUFFER_BIT
        } else {
            VK_BUF_STORAGE_BUFFER_BIT
        };

        let stg_info = VkBufferCreateInfo {
            s_type: STYPE_BUFFER_CREATE_INFO,
            p_next: null(),
            flags: 0,
            size: byte_size,
            usage: staging_usage,
            sharing_mode: 0,
            queue_family_index_count: 0,
            p_queue_family_indices: null(),
        };
        let mut staging_buffer: VkNonDispatch = 0;
        let rc = unsafe { (dfns.create_buffer)(device, &stg_info, null(), &mut staging_buffer) };
        if rc != VK_SUCCESS {
            return Err(format!("vkCreateBuffer (staging) failed (code {rc})"));
        }

        let mut stg_req = VkMemoryRequirements::default();
        unsafe {
            (dfns.get_buffer_memory_requirements)(device, staging_buffer, &mut stg_req);
        }
        let Some(stg_type) = find_memory_type_index(
            &stg_req,
            mem_props,
            VK_MEM_HOST_VISIBLE_BIT | VK_MEM_HOST_COHERENT_BIT,
            0,
        ) else {
            unsafe {
                (dfns.destroy_buffer)(device, staging_buffer, null());
            }
            return Err("no HOST_VISIBLE | HOST_COHERENT memory type available".to_string());
        };

        let stg_alloc = VkMemoryAllocateInfo {
            s_type: STYPE_MEMORY_ALLOCATE_INFO,
            p_next: null(),
            allocation_size: stg_req.size,
            memory_type_index: stg_type,
        };
        let mut staging_memory: VkNonDispatch = 0;
        let rc_a = unsafe { (dfns.allocate_memory)(device, &stg_alloc, null(), &mut staging_memory) };
        if rc_a != VK_SUCCESS {
            unsafe {
                (dfns.destroy_buffer)(device, staging_buffer, null());
            }
            return Err(format!("vkAllocateMemory (staging) failed (code {rc_a})"));
        }

        if unsafe { (dfns.bind_buffer_memory)(device, staging_buffer, staging_memory, 0) }
            != VK_SUCCESS
        {
            unsafe {
                (dfns.destroy_buffer)(device, staging_buffer, null());
                (dfns.free_memory)(device, staging_memory, null());
            }
            return Err("vkBindBufferMemory (staging) failed".to_string());
        }

        let mut raw_map: *mut c_void = null_mut();
        if unsafe { (dfns.map_memory)(device, staging_memory, 0, byte_size, 0, &mut raw_map) }
            != VK_SUCCESS
        {
            unsafe {
                (dfns.destroy_buffer)(device, staging_buffer, null());
                (dfns.free_memory)(device, staging_memory, null());
            }
            return Err("vkMapMemory (staging) failed".to_string());
        }
        let mapped_ptr = raw_map.cast::<T>();

        if len_elems > 0 {
            unsafe {
                ptr::copy_nonoverlapping(init_data.as_ptr(), mapped_ptr, len_elems);
            }
        }

        let mut device_buffer = None;
        let mut device_memory = None;

        if request_device_local {
            let dev_info = VkBufferCreateInfo {
                s_type: STYPE_BUFFER_CREATE_INFO,
                p_next: null(),
                flags: 0,
                size: byte_size,
                usage: VK_BUF_STORAGE_BUFFER_BIT | VK_BUF_TRANSFER_SRC_BIT | VK_BUF_TRANSFER_DST_BIT,
                sharing_mode: 0,
                queue_family_index_count: 0,
                p_queue_family_indices: null(),
            };
            let mut dbuf: VkNonDispatch = 0;
            if unsafe { (dfns.create_buffer)(device, &dev_info, null(), &mut dbuf) } == VK_SUCCESS {
                let mut dreq = VkMemoryRequirements::default();
                unsafe {
                    (dfns.get_buffer_memory_requirements)(device, dbuf, &mut dreq);
                }
                if let Some(dtype) = find_pure_device_local_memory_type(&dreq, mem_props) {
                    let dalloc = VkMemoryAllocateInfo {
                        s_type: STYPE_MEMORY_ALLOCATE_INFO,
                        p_next: null(),
                        allocation_size: dreq.size,
                        memory_type_index: dtype,
                    };
                    let mut dmem: VkNonDispatch = 0;
                    if unsafe { (dfns.allocate_memory)(device, &dalloc, null(), &mut dmem) }
                        == VK_SUCCESS
                    {
                        if unsafe { (dfns.bind_buffer_memory)(device, dbuf, dmem, 0) } == VK_SUCCESS
                        {
                            device_buffer = Some(dbuf);
                            device_memory = Some(dmem);
                        } else {
                            unsafe {
                                (dfns.destroy_buffer)(device, dbuf, null());
                                (dfns.free_memory)(device, dmem, null());
                            }
                        }
                    } else {
                        unsafe {
                            (dfns.destroy_buffer)(device, dbuf, null());
                        }
                    }
                } else {
                    unsafe {
                        (dfns.destroy_buffer)(device, dbuf, null());
                    }
                }
            }
        }

        Ok(Self {
            device,
            dfns,
            staging_buffer,
            staging_memory,
            mapped_ptr,
            device_buffer,
            device_memory,
            len_elems,
            byte_size,
        })
    }

    fn compute_buffer(&self) -> VkNonDispatch {
        self.device_buffer.unwrap_or(self.staging_buffer)
    }

    fn is_device_local(&self) -> bool {
        self.device_buffer.is_some()
    }

    fn record_upload(&self, cmd: VkHandle) {
        if let Some(dev_buf) = self.device_buffer {
            let reg = VkBufferCopy {
                src_offset: 0,
                dst_offset: 0,
                size: self.byte_size,
            };
            unsafe {
                (self.dfns.cmd_copy_buffer)(cmd, self.staging_buffer, dev_buf, 1, &reg);
            }
        }
    }

    fn record_download(&self, cmd: VkHandle) {
        if let Some(dev_buf) = self.device_buffer {
            let reg = VkBufferCopy {
                src_offset: 0,
                dst_offset: 0,
                size: self.byte_size,
            };
            unsafe {
                (self.dfns.cmd_copy_buffer)(cmd, dev_buf, self.staging_buffer, 1, &reg);
            }
        }
    }

    fn write_slice(&self, src: &[T]) {
        assert_eq!(src.len(), self.len_elems);
        if self.len_elems > 0 {
            unsafe {
                ptr::copy_nonoverlapping(src.as_ptr(), self.mapped_ptr, self.len_elems);
            }
        }
    }

    fn read_into_slice(&self, dst: &mut [T]) {
        assert_eq!(dst.len(), self.len_elems);
        if self.len_elems > 0 {
            unsafe {
                ptr::copy_nonoverlapping(self.mapped_ptr, dst.as_mut_ptr(), self.len_elems);
            }
        }
    }
}

impl<T: Copy> Drop for GpuStorageSlot<'_, T> {
    fn drop(&mut self) {
        unsafe {
            if let Some(dbuf) = self.device_buffer {
                (self.dfns.destroy_buffer)(self.device, dbuf, null());
            }
            if let Some(dmem) = self.device_memory {
                (self.dfns.free_memory)(self.device, dmem, null());
            }
            (self.dfns.unmap_memory)(self.device, self.staging_memory);
            (self.dfns.destroy_buffer)(self.device, self.staging_buffer, null());
            (self.dfns.free_memory)(self.device, self.staging_memory, null());
        }
    }
}

pub struct VulkanComputeRunner {
    _lib: DynLib,
    instance: VkHandle,
    ifns: VkInstanceFns,
    device: VkHandle,
    dfns: VkDeviceFns,
    queue: VkHandle,
    mem_props: VkPhysicalDeviceMemoryProperties,
    command_pool: VkNonDispatch,
    command_buffer: VkHandle,
    fence: VkNonDispatch,
    query_pool: VkNonDispatch,
    device_name: String,
    timestamp_period_ns: f32,
    timestamp_valid_bits: u32,
}

unsafe impl Send for VulkanComputeRunner {}

impl VulkanComputeRunner {
    pub fn new() -> Result<Self, String> {
        let (lib, gipa, instance, ifns) = open_vulkan_loader_and_instance()?;
        let sel = match select_compute_device(instance, &ifns) {
            Ok(s) => s,
            Err(e) => {
                unsafe {
                    (ifns.destroy_instance)(instance, null());
                }
                return Err(e);
            }
        };

        let mut mem_props = VkPhysicalDeviceMemoryProperties::default();
        unsafe {
            (ifns.get_physical_device_memory_properties)(sel.pdev, &mut mem_props);
        }

        let prio = 1.0f32;
        let qci = VkDeviceQueueCreateInfo {
            s_type: STYPE_DEVICE_QUEUE_CREATE_INFO,
            p_next: null(),
            flags: 0,
            queue_family_index: sel.queue_family_index,
            queue_count: 1,
            p_queue_priorities: &prio,
        };
        let dci = VkDeviceCreateInfo {
            s_type: STYPE_DEVICE_CREATE_INFO,
            p_next: null(),
            flags: 0,
            queue_create_info_count: 1,
            p_queue_create_infos: &qci,
            enabled_layer_count: 0,
            pp_enabled_layer_names: null(),
            enabled_extension_count: 0,
            pp_enabled_extension_names: null(),
            p_enabled_features: null(),
        };

        let mut device: VkHandle = null_mut();
        let rc = unsafe { (ifns.create_device)(sel.pdev, &dci, null(), &mut device) };
        if rc != VK_SUCCESS {
            unsafe {
                (ifns.destroy_instance)(instance, null());
            }
            return Err(format!("vkCreateDevice failed (code {rc})"));
        }

        let dfns = match unsafe { load_device_fns(gipa, instance) } {
            Ok(d) => d,
            Err(e) => {
                unsafe {
                    if let Ok(destroy_dev) = load_proc::<unsafe extern "C" fn(VkHandle, *const c_void)>(
                        gipa,
                        instance,
                        c"vkDestroyDevice",
                    ) {
                        destroy_dev(device, null());
                    }
                    (ifns.destroy_instance)(instance, null());
                }
                return Err(e);
            }
        };

        let mut queue: VkHandle = null_mut();
        unsafe {
            (dfns.get_device_queue)(device, sel.queue_family_index, 0, &mut queue);
        }

        let cpci = VkCommandPoolCreateInfo {
            s_type: STYPE_CMD_POOL_CREATE_INFO,
            p_next: null(),
            flags: VK_CMD_POOL_RESET_BUFFER_BIT,
            queue_family_index: sel.queue_family_index,
        };
        let mut command_pool: VkNonDispatch = 0;
        if unsafe { (dfns.create_command_pool)(device, &cpci, null(), &mut command_pool) }
            != VK_SUCCESS
        {
            unsafe {
                (dfns.destroy_device)(device, null());
                (ifns.destroy_instance)(instance, null());
            }
            return Err("vkCreateCommandPool failed".to_string());
        }

        let cbai = VkCommandBufferAllocateInfo {
            s_type: STYPE_CMD_BUF_ALLOC_INFO,
            p_next: null(),
            command_pool,
            level: 0,
            command_buffer_count: 1,
        };
        let mut command_buffer: VkHandle = null_mut();
        if unsafe { (dfns.allocate_command_buffers)(device, &cbai, &mut command_buffer) }
            != VK_SUCCESS
        {
            unsafe {
                (dfns.destroy_command_pool)(device, command_pool, null());
                (dfns.destroy_device)(device, null());
                (ifns.destroy_instance)(instance, null());
            }
            return Err("vkAllocateCommandBuffers failed".to_string());
        }

        let fci = VkFenceCreateInfo {
            s_type: STYPE_FENCE_CREATE_INFO,
            p_next: null(),
            flags: 0,
        };
        let mut fence: VkNonDispatch = 0;
        if unsafe { (dfns.create_fence)(device, &fci, null(), &mut fence) } != VK_SUCCESS {
            unsafe {
                (dfns.destroy_command_pool)(device, command_pool, null());
                (dfns.destroy_device)(device, null());
                (ifns.destroy_instance)(instance, null());
            }
            return Err("vkCreateFence failed".to_string());
        }

        let mut query_pool: VkNonDispatch = 0;
        if sel.timestamp_valid_bits > 0 && sel.timestamp_period_ns > 0.0 {
            let qpci = VkQueryPoolCreateInfo {
                s_type: STYPE_QUERY_POOL_CREATE_INFO,
                p_next: null(),
                flags: 0,
                query_type: VK_QUERY_TYPE_TIMESTAMP,
                query_count: 4,
                pipeline_statistics: 0,
            };
            if unsafe { (dfns.create_query_pool)(device, &qpci, null(), &mut query_pool) }
                != VK_SUCCESS
            {
                query_pool = 0;
            }
        }

        Ok(Self {
            _lib: lib,
            instance,
            ifns,
            device,
            dfns,
            queue,
            mem_props,
            command_pool,
            command_buffer,
            fence,
            query_pool,
            device_name: sel.device_name,
            timestamp_period_ns: sel.timestamp_period_ns,
            timestamp_valid_bits: sel.timestamp_valid_bits,
        })
    }

    pub fn device_name(&self) -> &str {
        &self.device_name
    }

    fn ticks_to_ns(&self, t_start: u64, t_end: u64) -> f64 {
        let mask = if self.timestamp_valid_bits >= 64 {
            u64::MAX
        } else {
            (1u64 << self.timestamp_valid_bits) - 1
        };
        let ticks = t_end.wrapping_sub(t_start) & mask;
        (ticks as f64) * (self.timestamp_period_ns as f64)
    }

    pub fn run_word_storage_kernel_ext(
        &self,
        spv_words: &[u32],
        entry_name: &str,
        workgroups_x: u32,
        word_buffers: &mut [&mut [u32]],
        bench_iterations: u32,
        request_device_local: bool,
    ) -> Result<GpuPerfMetrics, String> {
        self.run_typed_storage_kernel_ext(
            spv_words,
            entry_name,
            workgroups_x,
            word_buffers,
            bench_iterations,
            request_device_local,
        )
    }

    fn run_typed_storage_kernel_ext<T: Copy>(
        &self,
        spv_words: &[u32],
        entry_name: &str,
        workgroups_x: u32,
        buffers: &mut [&mut [T]],
        bench_iterations: u32,
        request_device_local: bool,
    ) -> Result<GpuPerfMetrics, String> {
        if spv_words.is_empty() || spv_words[0] != erminea_ir::SPIRV_MAGIC {
            return Err("invalid SPIR-V word stream passed to VulkanComputeRunner".to_string());
        }
        if buffers.is_empty() {
            return Err("at least one StorageBuffer slice is required".to_string());
        }

        let entry_cstr =
            CString::new(entry_name).map_err(|_| "entry_name contains interior NUL".to_string())?;

        let initial_snapshots: Vec<Vec<T>> = buffers.iter().map(|s| s.to_vec()).collect();
        let mut gpu_slots = Vec::with_capacity(buffers.len());
        for snap in &initial_snapshots {
            gpu_slots.push(GpuStorageSlot::create(
                self.device,
                &self.dfns,
                &self.mem_props,
                snap,
                request_device_local,
            )?);
        }
        let mut vram_device_local = gpu_slots.iter().all(|s| s.is_device_local());
        if request_device_local && !vram_device_local {
            // Roll back partial DEVICE_LOCAL allocations so all slots bind host-visible staging uniformly.
            gpu_slots.clear();
            for snap in &initial_snapshots {
                gpu_slots.push(GpuStorageSlot::create(
                    self.device,
                    &self.dfns,
                    &self.mem_props,
                    snap,
                    false,
                )?);
            }
            vram_device_local = false;
        }

        let smci = VkShaderModuleCreateInfo {
            s_type: STYPE_SHADER_MODULE_CREATE_INFO,
            p_next: null(),
            flags: 0,
            code_size: spv_words.len() * 4,
            p_code: spv_words.as_ptr(),
        };
        let mut shader_module: VkNonDispatch = 0;
        let rc_s =
            unsafe { (self.dfns.create_shader_module)(self.device, &smci, null(), &mut shader_module) };
        if rc_s != VK_SUCCESS {
            return Err(format!("vkCreateShaderModule failed (code {rc_s})"));
        }

        let bindings: Vec<VkDescriptorSetLayoutBinding> = (0..buffers.len())
            .map(|i| VkDescriptorSetLayoutBinding {
                binding: i as u32,
                descriptor_type: VK_DESC_TYPE_STORAGE_BUFFER,
                descriptor_count: 1,
                stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                p_immutable_samplers: null(),
            })
            .collect();

        let dslci = VkDescriptorSetLayoutCreateInfo {
            s_type: STYPE_DSL_CREATE_INFO,
            p_next: null(),
            flags: 0,
            binding_count: bindings.len() as u32,
            p_bindings: bindings.as_ptr(),
        };
        let mut desc_set_layout: VkNonDispatch = 0;
        if unsafe {
            (self.dfns.create_descriptor_set_layout)(
                self.device,
                &dslci,
                null(),
                &mut desc_set_layout,
            )
        } != VK_SUCCESS
        {
            unsafe {
                (self.dfns.destroy_shader_module)(self.device, shader_module, null());
            }
            return Err("vkCreateDescriptorSetLayout failed".to_string());
        }

        let plci = VkPipelineLayoutCreateInfo {
            s_type: STYPE_PIPELINE_LAYOUT_CREATE_INFO,
            p_next: null(),
            flags: 0,
            set_layout_count: 1,
            p_set_layouts: &desc_set_layout,
            push_constant_range_count: 0,
            p_push_constant_ranges: null(),
        };
        let mut pipeline_layout: VkNonDispatch = 0;
        if unsafe {
            (self.dfns.create_pipeline_layout)(self.device, &plci, null(), &mut pipeline_layout)
        } != VK_SUCCESS
        {
            unsafe {
                (self.dfns.destroy_descriptor_set_layout)(self.device, desc_set_layout, null());
                (self.dfns.destroy_shader_module)(self.device, shader_module, null());
            }
            return Err("vkCreatePipelineLayout failed".to_string());
        }

        let cp_info = VkComputePipelineCreateInfo {
            s_type: STYPE_COMPUTE_PIPELINE_CREATE_INFO,
            p_next: null(),
            flags: 0,
            stage: VkPipelineShaderStageCreateInfo {
                s_type: STYPE_SHADER_STAGE_CREATE_INFO,
                p_next: null(),
                flags: 0,
                stage: VK_SHADER_STAGE_COMPUTE_BIT,
                module: shader_module,
                p_name: entry_cstr.as_ptr(),
                p_specialization_info: null(),
            },
            layout: pipeline_layout,
            base_pipeline_handle: 0,
            base_pipeline_index: -1,
        };
        let mut pipeline: VkNonDispatch = 0;
        let rc_p = unsafe {
            (self.dfns.create_compute_pipelines)(
                self.device,
                0,
                1,
                &cp_info,
                null(),
                &mut pipeline,
            )
        };
        if rc_p != VK_SUCCESS {
            unsafe {
                (self.dfns.destroy_pipeline_layout)(self.device, pipeline_layout, null());
                (self.dfns.destroy_descriptor_set_layout)(self.device, desc_set_layout, null());
                (self.dfns.destroy_shader_module)(self.device, shader_module, null());
            }
            return Err(format!("vkCreateComputePipelines failed (code {rc_p})"));
        }

        let pool_size = VkDescriptorPoolSize {
            ty: VK_DESC_TYPE_STORAGE_BUFFER,
            descriptor_count: buffers.len() as u32,
        };
        let dpci = VkDescriptorPoolCreateInfo {
            s_type: STYPE_DESC_POOL_CREATE_INFO,
            p_next: null(),
            flags: 0,
            max_sets: 1,
            pool_size_count: 1,
            p_pool_sizes: &pool_size,
        };
        let mut descriptor_pool: VkNonDispatch = 0;
        if unsafe {
            (self.dfns.create_descriptor_pool)(self.device, &dpci, null(), &mut descriptor_pool)
        } != VK_SUCCESS
        {
            unsafe {
                (self.dfns.destroy_pipeline)(self.device, pipeline, null());
                (self.dfns.destroy_pipeline_layout)(self.device, pipeline_layout, null());
                (self.dfns.destroy_descriptor_set_layout)(self.device, desc_set_layout, null());
                (self.dfns.destroy_shader_module)(self.device, shader_module, null());
            }
            return Err("vkCreateDescriptorPool failed".to_string());
        }

        let run_result = (|| -> Result<GpuPerfMetrics, String> {
            let dsai = VkDescriptorSetAllocateInfo {
                s_type: STYPE_DESC_SET_ALLOC_INFO,
                p_next: null(),
                descriptor_pool,
                descriptor_set_count: 1,
                p_set_layouts: &desc_set_layout,
            };
            let mut desc_set: VkNonDispatch = 0;
            if unsafe { (self.dfns.allocate_descriptor_sets)(self.device, &dsai, &mut desc_set) }
                != VK_SUCCESS
            {
                return Err("vkAllocateDescriptorSets failed".to_string());
            }

            let buf_infos: Vec<VkDescriptorBufferInfo> = gpu_slots
                .iter()
                .map(|gs| VkDescriptorBufferInfo {
                    buffer: gs.compute_buffer(),
                    offset: 0,
                    range: gs.byte_size,
                })
                .collect();

            let writes: Vec<VkWriteDescriptorSet> = buf_infos
                .iter()
                .enumerate()
                .map(|(i, info)| VkWriteDescriptorSet {
                    s_type: STYPE_WRITE_DESC_SET,
                    p_next: null(),
                    dst_set: desc_set,
                    dst_binding: i as u32,
                    dst_array_element: 0,
                    descriptor_count: 1,
                    descriptor_type: VK_DESC_TYPE_STORAGE_BUFFER,
                    p_image_info: null(),
                    p_buffer_info: info,
                    p_texel_buffer_view: null(),
                })
                .collect();

            unsafe {
                (self.dfns.update_descriptor_sets)(
                    self.device,
                    writes.len() as u32,
                    writes.as_ptr(),
                    0,
                    null(),
                );
            }

            let has_timestamps = self.query_pool != 0;
            let h2d_barrier = VkMemoryBarrier {
                s_type: STYPE_MEMORY_BARRIER,
                p_next: null(),
                src_access_mask: VK_ACCESS_TRANSFER_WRITE_BIT,
                dst_access_mask: VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
            };
            let d2h_pre_barrier = VkMemoryBarrier {
                s_type: STYPE_MEMORY_BARRIER,
                p_next: null(),
                src_access_mask: VK_ACCESS_SHADER_WRITE_BIT,
                dst_access_mask: VK_ACCESS_TRANSFER_READ_BIT,
            };
            let d2h_host_barrier = VkMemoryBarrier {
                s_type: STYPE_MEMORY_BARRIER,
                p_next: null(),
                src_access_mask: VK_ACCESS_TRANSFER_WRITE_BIT,
                dst_access_mask: VK_ACCESS_HOST_READ_BIT,
            };
            let direct_host_barrier = VkMemoryBarrier {
                s_type: STYPE_MEMORY_BARRIER,
                p_next: null(),
                src_access_mask: VK_ACCESS_SHADER_WRITE_BIT,
                dst_access_mask: VK_ACCESS_HOST_READ_BIT,
            };
            let begin_info = VkCommandBufferBeginInfo {
                s_type: STYPE_CMD_BUF_BEGIN_INFO,
                p_next: null(),
                flags: VK_CMD_BUF_ONE_TIME_SUBMIT_BIT,
                p_inheritance_info: null(),
            };

            // Pass 1: Single exact H2D -> Compute -> D2H verification & PCIe roundtrip measurement.
            unsafe {
                let _ = (self.dfns.reset_fences)(self.device, 1, &self.fence);
                let _ = (self.dfns.reset_command_buffer)(self.command_buffer, 0);
                if (self.dfns.begin_command_buffer)(self.command_buffer, &begin_info) != VK_SUCCESS
                {
                    return Err("vkBeginCommandBuffer failed".to_string());
                }

                if has_timestamps {
                    (self.dfns.cmd_reset_query_pool)(self.command_buffer, self.query_pool, 0, 4);
                    (self.dfns.cmd_write_timestamp)(
                        self.command_buffer,
                        VK_STAGE_TOP_OF_PIPE_BIT,
                        self.query_pool,
                        0,
                    );
                }

                if vram_device_local {
                    for slot in &gpu_slots {
                        slot.record_upload(self.command_buffer);
                    }
                    (self.dfns.cmd_pipeline_barrier)(
                        self.command_buffer,
                        VK_STAGE_TRANSFER_BIT,
                        VK_STAGE_COMPUTE_SHADER_BIT,
                        0,
                        1,
                        &h2d_barrier,
                        0,
                        null(),
                        0,
                        null(),
                    );
                }

                if has_timestamps {
                    (self.dfns.cmd_write_timestamp)(
                        self.command_buffer,
                        VK_STAGE_TOP_OF_PIPE_BIT,
                        self.query_pool,
                        1,
                    );
                }

                (self.dfns.cmd_bind_pipeline)(
                    self.command_buffer,
                    VK_PIPELINE_BIND_COMPUTE,
                    pipeline,
                );
                (self.dfns.cmd_bind_descriptor_sets)(
                    self.command_buffer,
                    VK_PIPELINE_BIND_COMPUTE,
                    pipeline_layout,
                    0,
                    1,
                    &desc_set,
                    0,
                    null(),
                );
                (self.dfns.cmd_dispatch)(self.command_buffer, workgroups_x.max(1), 1, 1);

                if has_timestamps {
                    (self.dfns.cmd_write_timestamp)(
                        self.command_buffer,
                        VK_STAGE_BOTTOM_OF_PIPE_BIT,
                        self.query_pool,
                        2,
                    );
                }

                if vram_device_local {
                    (self.dfns.cmd_pipeline_barrier)(
                        self.command_buffer,
                        VK_STAGE_COMPUTE_SHADER_BIT,
                        VK_STAGE_TRANSFER_BIT,
                        0,
                        1,
                        &d2h_pre_barrier,
                        0,
                        null(),
                        0,
                        null(),
                    );
                    for slot in &gpu_slots {
                        slot.record_download(self.command_buffer);
                    }
                    (self.dfns.cmd_pipeline_barrier)(
                        self.command_buffer,
                        VK_STAGE_TRANSFER_BIT,
                        VK_STAGE_HOST_BIT,
                        0,
                        1,
                        &d2h_host_barrier,
                        0,
                        null(),
                        0,
                        null(),
                    );
                } else {
                    (self.dfns.cmd_pipeline_barrier)(
                        self.command_buffer,
                        VK_STAGE_COMPUTE_SHADER_BIT,
                        VK_STAGE_HOST_BIT,
                        0,
                        1,
                        &direct_host_barrier,
                        0,
                        null(),
                        0,
                        null(),
                    );
                }

                if has_timestamps {
                    (self.dfns.cmd_write_timestamp)(
                        self.command_buffer,
                        VK_STAGE_BOTTOM_OF_PIPE_BIT,
                        self.query_pool,
                        3,
                    );
                }

                if (self.dfns.end_command_buffer)(self.command_buffer) != VK_SUCCESS {
                    return Err("vkEndCommandBuffer failed".to_string());
                }

                let sub = VkSubmitInfo {
                    s_type: STYPE_SUBMIT_INFO,
                    p_next: null(),
                    wait_semaphore_count: 0,
                    p_wait_semaphores: null(),
                    p_wait_dst_stage_mask: null(),
                    command_buffer_count: 1,
                    p_command_buffers: &self.command_buffer,
                    signal_semaphore_count: 0,
                    p_signal_semaphores: null(),
                };
                if (self.dfns.queue_submit)(self.queue, 1, &sub, self.fence) != VK_SUCCESS {
                    return Err("vkQueueSubmit failed".to_string());
                }
                let wait_rc = (self.dfns.wait_for_fences)(
                    self.device,
                    1,
                    &self.fence,
                    1,
                    FENCE_TIMEOUT_NS,
                );
                if wait_rc == VK_TIMEOUT {
                    let _ = (self.dfns.device_wait_idle)(self.device);
                    return Err("vkWaitForFences timed out after 5s".to_string());
                }
                if wait_rc != VK_SUCCESS {
                    let _ = (self.dfns.device_wait_idle)(self.device);
                    return Err(format!("vkWaitForFences failed (code {wait_rc})"));
                }
            }

            for (gs, out_slice) in gpu_slots.iter().zip(buffers.iter_mut()) {
                gs.read_into_slice(out_slice);
            }

            let single_e2e_with_dma_gpu_ns = if has_timestamps {
                let mut ts4 = [0u64; 4];
                let qrc = unsafe {
                    (self.dfns.get_query_pool_results)(
                        self.device,
                        self.query_pool,
                        0,
                        4,
                        size_of_val(&ts4),
                        ts4.as_mut_ptr().cast::<c_void>(),
                        size_of::<u64>() as VkDeviceSize,
                        VK_QUERY_RESULT_64_WAIT,
                    )
                };
                if qrc == VK_SUCCESS {
                    Some(self.ticks_to_ns(ts4[0], ts4[3]))
                } else {
                    None
                }
            } else {
                None
            };

            // Pass 2: Sustained DEVICE_LOCAL VRAM-resident multi-iteration Roofline benchmark.
            let iters = bench_iterations.max(1);
            for (gs, snap) in gpu_slots.iter().zip(initial_snapshots.iter()) {
                gs.write_slice(snap);
            }

            let compute_barrier = VkMemoryBarrier {
                s_type: STYPE_MEMORY_BARRIER,
                p_next: null(),
                src_access_mask: VK_ACCESS_SHADER_WRITE_BIT,
                dst_access_mask: VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
            };

            let bench_begin_info = VkCommandBufferBeginInfo {
                s_type: STYPE_CMD_BUF_BEGIN_INFO,
                p_next: null(),
                flags: 0,
                p_inheritance_info: null(),
            };
            unsafe {
                let _ = (self.dfns.reset_fences)(self.device, 1, &self.fence);
                let _ = (self.dfns.reset_command_buffer)(self.command_buffer, 0);
                if (self.dfns.begin_command_buffer)(self.command_buffer, &bench_begin_info)
                    != VK_SUCCESS
                {
                    return Err("vkBeginCommandBuffer (bench) failed".to_string());
                }

                if vram_device_local {
                    for slot in &gpu_slots {
                        slot.record_upload(self.command_buffer);
                    }
                    (self.dfns.cmd_pipeline_barrier)(
                        self.command_buffer,
                        VK_STAGE_TRANSFER_BIT,
                        VK_STAGE_COMPUTE_SHADER_BIT,
                        0,
                        1,
                        &h2d_barrier,
                        0,
                        null(),
                        0,
                        null(),
                    );
                }

                if has_timestamps {
                    (self.dfns.cmd_reset_query_pool)(self.command_buffer, self.query_pool, 0, 2);
                    (self.dfns.cmd_write_timestamp)(
                        self.command_buffer,
                        VK_STAGE_TOP_OF_PIPE_BIT,
                        self.query_pool,
                        0,
                    );
                }

                (self.dfns.cmd_bind_pipeline)(
                    self.command_buffer,
                    VK_PIPELINE_BIND_COMPUTE,
                    pipeline,
                );
                (self.dfns.cmd_bind_descriptor_sets)(
                    self.command_buffer,
                    VK_PIPELINE_BIND_COMPUTE,
                    pipeline_layout,
                    0,
                    1,
                    &desc_set,
                    0,
                    null(),
                );

                for step in 0..iters {
                    if step > 0 {
                        (self.dfns.cmd_pipeline_barrier)(
                            self.command_buffer,
                            VK_STAGE_COMPUTE_SHADER_BIT,
                            VK_STAGE_COMPUTE_SHADER_BIT,
                            0,
                            1,
                            &compute_barrier,
                            0,
                            null(),
                            0,
                            null(),
                        );
                    }
                    (self.dfns.cmd_dispatch)(self.command_buffer, workgroups_x.max(1), 1, 1);
                }

                if has_timestamps {
                    (self.dfns.cmd_write_timestamp)(
                        self.command_buffer,
                        VK_STAGE_BOTTOM_OF_PIPE_BIT,
                        self.query_pool,
                        1,
                    );
                }

                if (self.dfns.end_command_buffer)(self.command_buffer) != VK_SUCCESS {
                    return Err("vkEndCommandBuffer (bench) failed".to_string());
                }
            }

            let sub = VkSubmitInfo {
                s_type: STYPE_SUBMIT_INFO,
                p_next: null(),
                wait_semaphore_count: 0,
                p_wait_semaphores: null(),
                p_wait_dst_stage_mask: null(),
                command_buffer_count: 1,
                p_command_buffers: &self.command_buffer,
                signal_semaphore_count: 0,
                p_signal_semaphores: null(),
            };
            let trials = crate::resolve_bench_trials();
            let mut trial_records: Vec<(f64, u64, Option<u64>, Option<f64>)> =
                Vec::with_capacity(trials);
            for _ in 0..trials {
                if !vram_device_local {
                    for (gs, snap) in gpu_slots.iter().zip(initial_snapshots.iter()) {
                        gs.write_slice(snap);
                    }
                }
                let t0 = Instant::now();
                unsafe {
                    if (self.dfns.reset_fences)(self.device, 1, &self.fence) != VK_SUCCESS {
                        return Err("vkResetFences (bench) failed".to_string());
                    }
                    if (self.dfns.queue_submit)(self.queue, 1, &sub, self.fence) != VK_SUCCESS {
                        return Err("vkQueueSubmit (bench) failed".to_string());
                    }
                    let wait_rc = (self.dfns.wait_for_fences)(
                        self.device,
                        1,
                        &self.fence,
                        1,
                        FENCE_TIMEOUT_NS,
                    );
                    if wait_rc == VK_TIMEOUT {
                        let _ = (self.dfns.device_wait_idle)(self.device);
                        return Err("vkWaitForFences (bench) timed out after 5s".to_string());
                    }
                    if wait_rc != VK_SUCCESS {
                        let _ = (self.dfns.device_wait_idle)(self.device);
                        return Err(format!("vkWaitForFences (bench) failed (code {wait_rc})"));
                    }
                }
                let wall_ns = t0.elapsed().as_nanos() as u64;
                let (t_gpu, p_gpu) = if has_timestamps {
                    let mut ts = [0u64; 2];
                    let qrc = unsafe {
                        (self.dfns.get_query_pool_results)(
                            self.device,
                            self.query_pool,
                            0,
                            2,
                            size_of_val(&ts),
                            ts.as_mut_ptr().cast::<c_void>(),
                            size_of::<u64>() as VkDeviceSize,
                            VK_QUERY_RESULT_64_WAIT,
                        )
                    };
                    if qrc == VK_SUCCESS {
                        let ns_f64 = self.ticks_to_ns(ts[0], ts[1]);
                        (Some(ns_f64.round() as u64), Some(ns_f64 / (iters as f64)))
                    } else {
                        (None, None)
                    }
                } else {
                    (None, None)
                };
                let sort_ns = p_gpu.unwrap_or((wall_ns as f64) / (iters as f64));
                trial_records.push((sort_ns, wall_ns, t_gpu, p_gpu));
            }

            trial_records.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
            let mut per_iter_samples: Vec<f64> = trial_records.iter().map(|r| r.0).collect();
            let (median_ns, iqr_ns) = crate::median_and_iqr_f64(&mut per_iter_samples);
            let mid_rec = &trial_records[trial_records.len() / 2];
            let host_wall_ns = mid_rec.1;
            let all_ts_ok = trial_records.iter().all(|r| r.3.is_some());
            let (total_gpu_ns, per_iter_gpu_ns) = if all_ts_ok {
                (mid_rec.2, Some(median_ns))
            } else {
                (None, None)
            };

            Ok(GpuPerfMetrics {
                device_name: self.device_name.clone(),
                vram_device_local,
                iterations: iters,
                trials,
                gpu_timestamp_supported: total_gpu_ns.is_some(),
                total_gpu_ns,
                per_iter_gpu_ns,
                iqr_ns,
                single_e2e_with_dma_gpu_ns,
                total_host_wall_ns: host_wall_ns,
            })
        })();

        unsafe {
            (self.dfns.destroy_descriptor_pool)(self.device, descriptor_pool, null());
            (self.dfns.destroy_pipeline)(self.device, pipeline, null());
            (self.dfns.destroy_pipeline_layout)(self.device, pipeline_layout, null());
            (self.dfns.destroy_descriptor_set_layout)(self.device, desc_set_layout, null());
            (self.dfns.destroy_shader_module)(self.device, shader_module, null());
        }

        run_result
    }
}

impl Drop for VulkanComputeRunner {
    fn drop(&mut self) {
        unsafe {
            let _ = (self.dfns.device_wait_idle)(self.device);
            if self.query_pool != 0 {
                (self.dfns.destroy_query_pool)(self.device, self.query_pool, null());
            }
            (self.dfns.destroy_fence)(self.device, self.fence, null());
            (self.dfns.destroy_command_pool)(self.device, self.command_pool, null());
            (self.dfns.destroy_device)(self.device, null());
            (self.ifns.destroy_instance)(self.instance, null());
        }
    }
}


#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{align_of, size_of};

    #[test]
    fn vulkan_x86_64_abi_struct_sizes_match_khronos_spec() {
        assert_eq!(size_of::<VkApplicationInfo>(), 48);
        assert_eq!(size_of::<VkInstanceCreateInfo>(), 64);
        assert_eq!(size_of::<VkQueueFamilyProperties>(), 24);
        assert_eq!(size_of::<VkMemoryType>(), 8);
        assert_eq!(size_of::<VkMemoryHeap>(), 16);
        assert_eq!(size_of::<VkPhysicalDeviceMemoryProperties>(), 520);
        assert_eq!(size_of::<VkMemoryRequirements>(), 24);
        assert_eq!(align_of::<VkSubmitInfo>(), 8);
        assert_eq!(format_vk_version(make_vk_version(1, 3, 290)), "1.3.290");
    }
}
