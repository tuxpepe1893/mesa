/* SPDX-License-Identifier: MIT */

/* Exercise SPIR-V inlining through the uncached Vulkan compute pipeline path.
 * A return-only callee needs no actual CF splits, but both block pointer
 * arrays are reserved before its call is removed.
 */
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_control_flow.h"
#include "hk_device.h"
#include "hk_entrypoints.h"
#include "hk_instance.h"
#include "hk_physical_device.h"
#include "hk_shader.h"
#include "vk_common_entrypoints.h"

#include <stdio.h>
#include <stdlib.h>

#include "hk-fs2cs-test.h"

/* SPIR-V 1.0, local size (1, 1, 1), void helper() {} void main() { helper(); } */
static const uint32_t code[] = {
   0x07230203, 0x10000, 0x70000, 8, 0,
   0x20011, 1,                         /* OpCapability Shader */
   0x3000e, 0, 1,                      /* OpMemoryModel Logical GLSL450 */
   0x5000f, 5, 1, 0x6e69616d, 0,       /* OpEntryPoint GLCompute %1 "main" */
   0x60010, 1, 17, 1, 1, 1,            /* OpExecutionMode %1 LocalSize 1 1 1 */
   0x20013, 2,                         /* %2 = OpTypeVoid */
   0x30021, 3, 2,                      /* %3 = OpTypeFunction %2 */
   0x50036, 2, 4, 0, 3,                /* %4 = OpFunction %2 None %3 */
   0x200f8, 5, 0x100fd, 0x10038,       /* OpLabel, OpReturn, OpFunctionEnd */
   0x50036, 2, 1, 0, 3,                /* %1 = OpFunction %2 None %3 */
   0x200f8, 6,                         /* %6 = OpLabel */
   0x40039, 2, 7, 4,                   /* %7 = OpFunctionCall %2 %4 */
   0x100fd, 0x10038,                   /* OpReturn, OpFunctionEnd */
};

#include "hk-inline-oom.h"

static unsigned
count_ops(nir_function_impl *impl, nir_intrinsic_op op)
{
   unsigned count = 0;
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(instr)->intrinsic == op)
            count++;
      }
   }
   return count;
}

static void
test_fragment_epilog(void)
{
   nir_builder fs = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "split main");
   nir_builder ep = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "split epilog");
   nir_def *rgba[4];
   for (unsigned c = 0; c < 4; c++) {
      nir_export_agx(&fs, nir_imm_float(&fs, 0.25f * (c + 1)), .base = c * 2);
      rgba[c] = nir_load_exported_agx(&ep, 1, 32, .base = c * 2);
   }
   nir_def *mask = nir_imm_intN_t(&ep, 0xff, 16);
   nir_def *dst = nir_load_local_pixel_agx(&ep, 4, 32, mask, .base = 0,
                                           .format = PIPE_FORMAT_R8_UNORM);
   nir_def *sum = nir_fadd(&ep, dst, nir_vec(&ep, rgba, 4));
   nir_store_local_pixel_agx(&ep, nir_fmul_imm(&ep, sum, 0.5f), mask,
                             nir_undef(&ep, 2, 16), .base = 0,
                             .write_mask = 0xf, .format = PIPE_FORMAT_R8_UNORM);

   for (unsigned i = 1; i <= 2; i++) {
      nir_shader *candidate = nir_shader_clone(NULL, fs.shader);
      CHECK(candidate);
      nir_function_impl *impl = nir_shader_get_entrypoint(candidate);
      const unsigned original_ssa = impl->ssa_alloc;
      pool_calls = 0;
      fail_pool = i;
      CHECK(!hk_nir_inline_epilog(impl, ep.impl));
      CHECK(!fail_pool && pool_calls == i && impl->ssa_alloc == original_ssa);
      CHECK(count_ops(impl, nir_intrinsic_export_agx) == 4);
      CHECK(count_ops(impl, nir_intrinsic_load_exported_agx) == 0);
      CHECK(count_ops(impl, nir_intrinsic_store_local_pixel_agx) == 0);
      nir_validate_shader(candidate, "epilog inline declined");

      pool_calls = 0;
      CHECK(hk_nir_inline_epilog(impl, ep.impl));
      CHECK(pool_calls == 2);
      CHECK(count_ops(impl, nir_intrinsic_load_exported_agx) == 4);
      CHECK(count_ops(impl, nir_intrinsic_store_local_pixel_agx) == 1);
      nir_validate_shader(candidate, "epilog inline retry");
      ralloc_free(candidate);

      /* The split pair survives even after freeing the candidate. */
      CHECK(count_ops(fs.impl, nir_intrinsic_export_agx) == 4);
      CHECK(count_ops(fs.impl, nir_intrinsic_store_local_pixel_agx) == 0);
      CHECK(count_ops(ep.impl, nir_intrinsic_load_exported_agx) == 4);
      CHECK(count_ops(ep.impl, nir_intrinsic_store_local_pixel_agx) == 1);
      nir_validate_shader(fs.shader, "split main");
      nir_validate_shader(ep.shader, "split epilog");
   }
   ralloc_free(ep.shader);
   ralloc_free(fs.shader);
}

static void
test_fused_stages(void)
{
   nir_shader *vs = make_fullscreen_vs();
   nir_shader *fs = make_test_fs(TEST_FS_AFFINE_TEX);
   struct hk_fs2cs_key key = {
      .vs_id = 1,
      .fs_id = 2,
      .num_verts = 3,
      .topology = HK_FS2CS_TOPO_TRI_LIST,
      .rt_count = 1,
      .pbe_set = 2,
      .rts = { make_rt_key(HK_FS2CS_RT_FLOAT, 0) },
   };
   struct agx_robustness rs = {0};

   /* Three vertex instances plus the fast and slow fragment paths. */
   pool_calls = 0;
   nir_shader *cs = hk_nir_build_fs2cs(vs, fs, &key, rs, NULL);
   CHECK(cs && pool_calls == 10);
   ralloc_free(cs);
   for (unsigned i = 1; i <= 10; i++) {
      pool_calls = 0;
      fail_pool = i;
      bool uses_txd = true;
      CHECK(!hk_nir_build_fs2cs(vs, fs, &key, rs, &uses_txd));
      CHECK(!uses_txd && !fail_pool && pool_calls == i);
      nir_validate_shader(vs, "vertex stage after failed fusion");
      nir_validate_shader(fs, "fragment stage after failed fusion");
      pool_calls = 0;
      cs = hk_nir_build_fs2cs(vs, fs, &key, rs, &uses_txd);
      CHECK(cs && !uses_txd && pool_calls == 10);
      CHECK(count_ops(nir_shader_get_entrypoint(cs),
                      nir_intrinsic_bindless_image_store) == 2);
      ralloc_free(cs);
   }
   ralloc_free(fs);
   ralloc_free(vs);
}

/* Keep one reference so the real shader destructor can drop its own without
 * involving a kernel BO. The successful retry still runs the AGX compiler.
 */
static uint8_t storage[65536];
static struct agx_va va;
static struct agx_bo bo;
static uint32_t used;

struct agx_bo *__wrap_hk_code_alloc(struct hk_device *, size_t, uint32_t *);

struct agx_bo *
__wrap_hk_code_alloc(struct hk_device *dev, size_t size, uint32_t *offset)
{
   CHECK(size <= sizeof(storage) - used);
   *offset = used;
   used += ALIGN_POT(size, 256);
   agx_bo_reference(&bo);
   return &bo;
}

/* The fast linker also requests a separate executable buffer. */
static struct agx_bo linked_bo;
static struct agx_va linked_va;
static uint8_t linked_storage[65536];

struct agx_bo *__wrap_agx_bo_create(struct agx_device *, size_t, unsigned,
                                    enum agx_bo_flags, const char *);

struct agx_bo *
__wrap_agx_bo_create(struct agx_device *dev, size_t size, unsigned alignment,
                     enum agx_bo_flags flags, const char *label)
{
   CHECK(size <= sizeof(linked_storage) && alignment <= 65536);
   CHECK(p_atomic_read(&linked_bo.refcnt) <= 1);
   linked_va.addr = dev->shader_base + 0x200000;
   linked_va.size_B = sizeof(linked_storage);
   linked_bo.dev = dev;
   linked_bo.va = &linked_va;
   linked_bo.size = sizeof(linked_storage);
   linked_bo._map = linked_storage;
   linked_bo.flags = flags;
   p_atomic_set(&linked_bo.refcnt, 2);
   return &linked_bo;
}

int
main(void)
{
   const VkApplicationInfo app = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
      .pApplicationName = "hk inline allocation test",
      .pEngineName = "test",
      .apiVersion = VK_API_VERSION_1_4,
   };
   const VkInstanceCreateInfo instance_info = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &app,
   };
   VkInstance instance;
   CHECK(hk_CreateInstance(&instance_info, NULL, &instance) == VK_SUCCESS);
   test_fragment_epilog();
   test_fused_stages();

   struct hk_physical_device *pdev = calloc(1, sizeof(*pdev));
   struct hk_device *dev = calloc(1, sizeof(*dev));
   CHECK(pdev && dev);
   pdev->vk.base.type = VK_OBJECT_TYPE_PHYSICAL_DEVICE;
   pdev->vk.instance = &hk_instance_from_handle(instance)->vk;
   pdev->vk.properties.subgroupSize = 32;
   pdev->vk.properties.minSubgroupSize = 32;
   pdev->vk.properties.maxSubgroupSize = 32;
   pdev->dev.chip = AGX_CHIP_G16G;
   pdev->dev.params.num_clusters_total = 1;
   pdev->dev.params.num_cores_per_cluster = 10;
   pdev->dev.shader_base = UINT64_C(0x100000000);
   dev->dev = pdev->dev;
   dev->vk.base.type = VK_OBJECT_TYPE_DEVICE;
   dev->vk.base.device = &dev->vk;
   dev->vk.physical = &pdev->vk;
   dev->vk.alloc = *vk_default_allocator();
   dev->vk.shader_ops = &hk_device_shader_ops;
   dev->vk.robustness_state = vk_robustness_disabled;
   dev->vk.enabled_features.maintenance5 = true;

   va.addr = dev->dev.shader_base + 0x100000;
   va.size_B = sizeof(storage);
   bo.dev = &dev->dev;
   bo.va = &va;
   bo.size = sizeof(storage);
   bo._map = storage;
   p_atomic_set(&bo.refcnt, 1);

   VkDevice device = vk_device_to_handle(&dev->vk);
   const VkPipelineLayoutCreateInfo layout_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
   };
   VkPipelineLayout layout;
   CHECK(vk_common_CreatePipelineLayout(device, &layout_info, NULL, &layout) ==
         VK_SUCCESS);

   const VkShaderModuleCreateInfo module = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = sizeof(code),
      .pCode = code,
   };
   const VkComputePipelineCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .stage = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .pNext = &module,
         .stage = VK_SHADER_STAGE_COMPUTE_BIT,
         .pName = "main",
      },
      .layout = layout,
   };

   for (unsigned i = 1; i <= 2; ++i) {
      VkPipeline pipeline = (VkPipeline)(uintptr_t)1;
      fail_pool = i;
      pool_calls = 0;
      CHECK(hk_CreateComputePipelines(device, VK_NULL_HANDLE, 1, &info, NULL,
                                      &pipeline) == VK_ERROR_OUT_OF_HOST_MEMORY);
      CHECK(!fail_pool && pool_calls == i && pipeline == VK_NULL_HANDLE);

      pool_calls = 0;
      CHECK(hk_CreateComputePipelines(device, VK_NULL_HANDLE, 1, &info, NULL,
                                      &pipeline) == VK_SUCCESS);
      CHECK(pool_calls >= 2 && pipeline != VK_NULL_HANDLE);
      vk_common_DestroyPipeline(device, pipeline, NULL);
      CHECK(p_atomic_read(&bo.refcnt) == 1);
   }

   vk_common_DestroyPipelineLayout(device, layout, NULL);
   free(dev);
   free(pdev);
   hk_DestroyInstance(instance, NULL);
   return 0;
}
