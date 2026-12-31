/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_instance.h"
#include "hk_nir_lower_softfloat64.h"
#include "hk_physical_device.h"
#include "hk_shader.h"
#include "aurora/compiler/agx_compile.h"
#include "aurora/libagx/libagx.h"
#include "compiler/glsl_types.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_serialize.h"
#include "vk_alloc.h"
#include "vk_pipeline.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(x) do { if (!(x)) { \
   fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); abort(); \
} } while (0)

#include "hk-inline-oom.h"

static bool fail_context, probe_legacy_owner, legacy_owner_freed;

void *__real_ralloc_context(const void *);
void *__wrap_ralloc_context(const void *);

void *
__wrap_ralloc_context(const void *parent)
{
   if (fail_context && !parent) {
      fail_context = false;
      return NULL;
   }
   return __real_ralloc_context(parent);
}

static void
legacy_owner_destroyed(void *owner)
{
   CHECK(!legacy_owner_freed);
   legacy_owner_freed = true;
}

nir_function *__real_nir_deserialize_function(
   void *, const nir_shader_compiler_options *, struct blob_reader *);
nir_function *__wrap_nir_deserialize_function(
   void *, const nir_shader_compiler_options *, struct blob_reader *);

nir_function *
__wrap_nir_deserialize_function(void *ctx,
                                const nir_shader_compiler_options *options,
                                struct blob_reader *blob)
{
   if (!probe_legacy_owner)
      return __real_nir_deserialize_function(ctx, options, blob);

   /* Only fault the bindgen parent allocation. Debug validation inside the
    * deserializer creates its own unrelated context.
    */
   CHECK(fail_context && !ctx);
   fail_context = false;
   nir_function *fn = __real_nir_deserialize_function(ctx, options, blob);
   CHECK(fn && !ralloc_parent(fn->shader));
   ralloc_set_destructor(fn->shader, legacy_owner_destroyed);
   return fn;
}

static void
check_gen9_serialized_call(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "Gen9 texture levels");
   nir_def *ptr = nir_imm_int64(&b, UINT64_C(0x200000000));
   nir_def *tail = nir_imm_int(&b, 1);
   b.cursor = nir_before_instr(nir_def_instr(tail));

   /* Legacy bindings need neither a parent nor split-block pools. */
   pool_calls = 0;
   probe_legacy_owner = true;
   fail_context = true;
   nir_def *legacy = libagx_texture_levels_gen9(&b, ptr);
   probe_legacy_owner = false;
   CHECK(legacy_owner_freed && !pool_calls);
   CHECK(legacy && legacy->bit_size == 32);
   CHECK(nir_def_block(legacy)->impl == b.impl);
   CHECK(nir_cursors_equal(b.cursor, nir_before_instr(nir_def_instr(tail))));

   const unsigned ssa = b.impl->ssa_alloc;
   nir_def *levels = NULL;
   fail_context = true;
   CHECK(!libagx_texture_levels_gen9_checked(&b, ptr, &levels));
   CHECK(!fail_context && !pool_calls && !levels && b.impl->ssa_alloc == ssa);
   CHECK(nir_cursors_equal(b.cursor, nir_before_instr(nir_def_instr(tail))));
   nir_validate_shader(b.shader, "Gen9 checked call declined");

   CHECK(libagx_texture_levels_gen9_checked(&b, ptr, &levels));
   CHECK(pool_calls == 2 && levels && levels->bit_size == 32);
   CHECK(nir_cursors_equal(b.cursor, nir_before_instr(nir_def_instr(tail))));
   nir_store_global(&b, nir_iadd(&b, legacy, levels), ptr, .write_mask = 1);
   nir_validate_shader(b.shader, "Gen9 checked call retry");
   ralloc_free(b.shader);
}

/* Geometry lowering inlines the pre-GS helper before the deferred FP64
 * atomics. Test the first two pools there, then independently arm the same
 * faults inside the softfloat library build (cold) or its use (warm).
 */
static unsigned fp64_fail_pool;

bool __real_hk_nir_lower_softfloat64(struct hk_device *, nir_shader *, bool *);
bool __wrap_hk_nir_lower_softfloat64(struct hk_device *, nir_shader *, bool *);

bool
__wrap_hk_nir_lower_softfloat64(struct hk_device *dev, nir_shader *nir,
                                bool *progress)
{
   if (!fp64_fail_pool || !hk_nir_uses_float64(nir))
      return __real_hk_nir_lower_softfloat64(dev, nir, progress);

   pool_calls = 0;
   fail_pool = fp64_fail_pool;
   fp64_fail_pool = 0;
   bool ok = __real_hk_nir_lower_softfloat64(dev, nir, progress);
   CHECK(!fail_pool);
   CHECK(!ok);
   return ok;
}

struct fake_code_bo {
   struct agx_bo bo;
   struct agx_va va;
   uint8_t *data;
};

static struct fake_code_bo fake_code_storage[64];
static unsigned fake_code_next;

static void
free_fake_bos_from(unsigned first)
{
   while (fake_code_next > first) {
      struct fake_code_bo *slot = &fake_code_storage[--fake_code_next];
      free(slot->data);
      slot->data = NULL;
   }
}

static struct agx_bo *
alloc_fake_bo(struct agx_device *dev, size_t size)
{
   CHECK(fake_code_next < ARRAY_SIZE(fake_code_storage));
   const size_t alloc_size = size ? ALIGN_POT(size, 4096) : 4096;
   struct fake_code_bo *slot = &fake_code_storage[fake_code_next++];
   memset(slot, 0, sizeof(*slot));
   slot->data = calloc(1, alloc_size);
   CHECK(slot->data);
   slot->va.addr = dev->shader_base + 0x100000 +
                   (uint64_t)fake_code_next * 0x100000;
   slot->va.size_B = alloc_size;
   slot->bo.dev = dev;
   slot->bo.va = &slot->va;
   slot->bo.size = alloc_size;
   slot->bo._map = slot->data;
   return &slot->bo;
}

struct agx_bo *__wrap_hk_code_alloc(struct hk_device *dev, size_t size,
                                    uint32_t *offset_out);
struct agx_bo *__wrap_agx_bo_create(struct agx_device *dev, size_t size,
                                    unsigned align, enum agx_bo_flags flags,
                                    const char *label);

struct agx_bo *
__wrap_hk_code_alloc(struct hk_device *dev, size_t size, uint32_t *offset_out)
{
   *offset_out = 0;
   return alloc_fake_bo(&dev->dev, size);
}

struct agx_bo *
__wrap_agx_bo_create(struct agx_device *dev, size_t size, unsigned align,
                     enum agx_bo_flags flags, const char *label)
{
   return alloc_fake_bo(dev, size);
}

static void
destroy_fake_shader(struct hk_device *dev, struct hk_api_shader *api_shader)
{
   hk_foreach_variant(api_shader, s) {
      s->bo = NULL;
      if (s->only_linked) {
         s->only_linked->b.bo = NULL;
         if (s->only_linked->g17p_layout)
            s->only_linked->g17p_layout->bo = NULL;
         if (s->only_linked->variant_source)
            s->only_linked->variant_source->bo = NULL;
      }
   }
   hk_api_shader_destroy(&dev->vk, &api_shader->vk, &dev->vk.alloc);
}

/* Compute shader with zero descriptor sets, zero push constants, no
 * gl_NumWorkGroups, a caller-chosen shared memory size, and one 64-bit shared
 * atomic whose result is stored to a literal buffer device address. */
static nir_shader *
build_shared_atomic64_cs(uint32_t shared_size)
{
   CHECK(shared_size >= 8u);
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options,
                                                  "shared_atomic64_root");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_variable *sarr = nir_variable_create(
      b.shader, nir_var_mem_shared,
      glsl_array_type(glsl_uint64_t_type(), shared_size / 8u, 8u), "sdata");
   const uint32_t rem = shared_size % 8u;
   nir_variable *spad = NULL;
   if (rem) {
      spad = nir_variable_create(
         b.shader, nir_var_mem_shared,
         glsl_array_type(glsl_uint8_t_type(), rem, 1u), "spad");
   }

   nir_def *lid = nir_load_local_invocation_index(&b);
   nir_deref_instr *elem0 =
      nir_build_deref_array_imm(&b, nir_build_deref_var(&b, sarr), 0);
   nir_def *old = nir_deref_atomic(&b, 64, &elem0->def, nir_u2u64(&b, lid),
                                   .atomic_op = nir_atomic_op_iadd);
   if (spad) {
      nir_deref_instr *p0 =
         nir_build_deref_array_imm(&b, nir_build_deref_var(&b, spad), 0);
      nir_store_deref(&b, p0, nir_u2u8(&b, lid), 1);
   }
   nir_def *out_va =
      nir_iadd(&b, nir_imm_int64(&b, UINT64_C(0x200000000)),
               nir_u2u64(&b, nir_ishl_imm(&b, lid, 3)));
   nir_store_global(&b, old, out_va, .align_mul = 8, .write_mask = 1);

   nir_shader_gather_info(b.shader, b.impl);
   return b.shader;
}

static void
check_case(enum agx_chip chip, uint32_t shared_size, bool expect_uses_root)
{
   fake_code_next = 0;

   struct hk_instance *instance = calloc(1, sizeof(*instance));
   struct hk_physical_device *pdev = calloc(1, sizeof(*pdev));
   struct hk_device *dev = calloc(1, sizeof(*dev));
   CHECK(instance && pdev && dev);
   pdev->vk.instance = &instance->vk;
   pdev->dev.chip = chip;
   pdev->dev.params.num_clusters_total = 1;
   pdev->dev.params.num_cores_per_cluster = 10;
   pdev->dev.shader_base = UINT64_C(0x100000000);
   dev->vk.base.device = &dev->vk;
   dev->vk.physical = &pdev->vk;
   dev->vk.alloc = *vk_default_allocator();
   dev->dev = pdev->dev;

   struct vk_shader_compile_info info = {
      .stage = MESA_SHADER_COMPUTE,
      .nir = build_shared_atomic64_cs(shared_size),
      .robustness = &vk_robustness_disabled,
      .set_layout_count = 0,
      .set_layouts = NULL,
   };
   struct vk_features vk_feats = {0};
   struct hk_api_shader *api_shader = NULL;
   VkResult res = hk_compile_shader(dev, &info, NULL, &vk_feats,
                                    &dev->vk.alloc, &api_shader);
   CHECK(res == VK_SUCCESS && api_shader != NULL);

   struct hk_shader *shader = &api_shader->variants[0];
   CHECK(shader->compiled);
   CHECK(shader->info.set_count == 0);
   CHECK(shader->info.agx3_uses_root == expect_uses_root);
   CHECK((shader->info.agx3_root_reads & HK_ROOT_PROVEN_CS_NO_GROUP_COUNT) != 0);
   CHECK((shader->info.agx3_root_reads & HK_ROOT_READS_ADDRESS) == 0);
   CHECK((shader->info.agx3_root_reads & HK_ROOT_PROVEN_WG_COALESCE_SAFE) == 0);
   if (expect_uses_root) {
      CHECK(shader->root_descriptor_size >=
            hk_root_descriptor_offset(shared_atomic64_locks) + sizeof(uint64_t));
   }

   destroy_fake_shader(dev, api_shader);
   free_fake_bos_from(0);
   free(dev);
   free(pdev);
   free(instance);
}

static nir_shader *
build_global_atomic64_shader(mesa_shader_stage stage, bool test_float64)
{
   nir_builder b = nir_builder_init_simple_shader(stage, &agx_nir_options,
                                                  "global_atomic64_root");
   if (stage == MESA_SHADER_COMPUTE) {
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
   }

   nir_def *base = nir_imm_int64(&b, UINT64_C(0x200000000));
   nir_def *lane = stage == MESA_SHADER_COMPUTE
                      ? nir_load_local_invocation_index(&b)
                      : nir_imm_int(&b, 1);
   nir_def *addr = nir_iadd(&b, base, nir_u2u64(&b, nir_ishl_imm(&b, lane, 3)));
   nir_def *res;

   if (test_float64) {
      nir_def *fval = nir_imm_double(&b, 1.5);
      nir_def *a = nir_global_atomic(&b, 64, addr, fval,
                                     .atomic_op = nir_atomic_op_fadd);
      nir_def *bmin = nir_global_atomic(&b, 64, nir_iadd_imm(&b, addr, 8), a,
                                        .atomic_op = nir_atomic_op_fmin);
      nir_def *bmax = nir_global_atomic(&b, 64, nir_iadd_imm(&b, addr, 16), bmin,
                                        .atomic_op = nir_atomic_op_fmax);
      res = nir_global_atomic(&b, 64, nir_iadd_imm(&b, addr, 24), bmax,
                              .atomic_op = nir_atomic_op_xchg);
   } else {
      nir_def *v64 = nir_u2u64(&b, lane);
      nir_def *a = nir_global_atomic(&b, 64, addr, v64,
                                     .atomic_op = nir_atomic_op_iadd);
      nir_def *swp = nir_global_atomic_swap(
         &b, 64, nir_iadd_imm(&b, addr, 8), a, nir_iadd_imm(&b, a, 1),
         .atomic_op = nir_atomic_op_cmpxchg);
      nir_def *ald = nir_load_global(&b, 1, 64, nir_iadd_imm(&b, addr, 16),
                                     .align_mul = 8,
                                     .access = ACCESS_ATOMIC | ACCESS_COHERENT);
      res = nir_iadd(&b, swp, ald);
      nir_store_global(&b, res, nir_iadd_imm(&b, addr, 24), .align_mul = 8,
                       .write_mask = 1,
                       .access = ACCESS_ATOMIC | ACCESS_COHERENT);
   }

   nir_store_global(&b, res, nir_iadd_imm(&b, addr, 1024), .align_mul = 8,
                    .write_mask = 1);

   nir_shader_gather_info(b.shader, b.impl);
   return b.shader;
}

static void
check_pool_failures(struct hk_device *dev, struct hk_physical_device *pdev,
                    const struct vk_shader_compile_info *info, bool warm,
                    bool fp64)
{
   for (unsigned pool = 1; pool <= 2; ++pool) {
      struct vk_shader_compile_info attempt = *info;
      attempt.nir = nir_shader_clone(NULL, info->nir);
      CHECK(attempt.nir);
      struct hk_api_shader *out = NULL;
      struct vk_features features = {0};
      const unsigned before = fake_code_next;
      const nir_shader *library = pdev->float64_shader;
      pool_calls = 0;
      if (fp64)
         fp64_fail_pool = pool;
      else
         fail_pool = pool;
      VkResult res = hk_compile_shader(dev, &attempt, NULL, &features,
                                       &dev->vk.alloc, &out);
      CHECK(!fp64_fail_pool);
      CHECK(!fail_pool && pool_calls == pool);
      CHECK(res == VK_ERROR_OUT_OF_HOST_MEMORY && !out);
      CHECK(fake_code_next == before);
      CHECK(!!pdev->float64_shader == warm);
      CHECK(pdev->float64_shader == library);
      nir_validate_shader(info->nir, "unchanged FP64 retry input");

      attempt = *info;
      attempt.nir = nir_shader_clone(NULL, info->nir);
      CHECK(attempt.nir);
      res = hk_compile_shader(dev, &attempt, NULL, &features,
                              &dev->vk.alloc, &out);
      CHECK(res == VK_SUCCESS && out && pdev->float64_shader);
      if (info->stage == MESA_SHADER_GEOMETRY) {
         CHECK(hk_main_gs_variant(out)->compiled);
         CHECK(hk_pre_gs_variant(out)->compiled);
      } else {
         CHECK(hk_only_variant(out)->compiled);
      }
      destroy_fake_shader(dev, out);
      free_fake_bos_from(before);
      if (!warm) {
         ralloc_free(pdev->float64_shader);
         pdev->float64_shader = NULL;
      }
   }
}

/* Conditional emission requires a count shader and a dynamic index buffer.
 * The explicit end and the implicit end at shader exit both write a strip.
 */
static void
check_dynamic_gs_oom(struct hk_device *dev)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_GEOMETRY,
                                                  &agx_nir_options,
                                                  "dynamic GS helper OOM");
   b.shader->info.gs.input_primitive = MESA_PRIM_POINTS;
   b.shader->info.gs.output_primitive = MESA_PRIM_TRIANGLE_STRIP;
   b.shader->info.gs.vertices_in = 1;
   b.shader->info.gs.vertices_out = 3;
   b.shader->info.gs.invocations = 1;
   b.shader->info.gs.active_stream_mask = 1;

   nir_variable *pos = nir_variable_create(
      b.shader, nir_var_shader_out, glsl_vec4_type(), "gl_Position");
   pos->data.location = VARYING_SLOT_POS;
   nir_push_if(&b, nir_ine_imm(&b, nir_load_primitive_id(&b), 0));
   for (unsigned v = 0; v < 3; ++v) {
      nir_store_var(&b, pos, nir_imm_vec4(&b, v == 1, v == 2, 0.0f, 1.0f), 0xf);
      nir_emit_vertex(&b, .stream_id = 0);
   }
   nir_end_primitive(&b, .stream_id = 0);
   nir_pop_if(&b, NULL);
   nir_shader_gather_info(b.shader, b.impl);

   /* Copy and destination pools for the count address, two strip writes,
    * index padding and the pre-GS program.
    */
   const unsigned pools = 2 * 5;
   const unsigned before = fake_code_next;
   for (unsigned pool = 1; pool <= pools; ++pool) {
      struct vk_shader_compile_info info = {
         .stage = MESA_SHADER_GEOMETRY,
         .nir = nir_shader_clone(NULL, b.shader),
         .robustness = &vk_robustness_disabled,
      };
      CHECK(info.nir);
      struct vk_features features = {0};
      struct hk_api_shader *out = NULL;
      pool_calls = 0;
      fail_pool = pool;
      VkResult res = hk_compile_shader(dev, &info, NULL, &features,
                                       &dev->vk.alloc, &out);
      CHECK(!fail_pool && pool_calls == pool);
      CHECK(res == VK_ERROR_OUT_OF_HOST_MEMORY && !out);
      CHECK(fake_code_next == before);
      nir_validate_shader(b.shader, "unchanged dynamic GS retry input");

      info.nir = nir_shader_clone(NULL, b.shader);
      CHECK(info.nir);
      pool_calls = 0;
      res = hk_compile_shader(dev, &info, NULL, &features,
                              &dev->vk.alloc, &out);
      CHECK(res == VK_SUCCESS && out && pool_calls == pools);
      CHECK(hk_main_gs_variant(out)->compiled);
      CHECK(hk_pre_gs_variant(out)->compiled);
      struct hk_shader *count = hk_count_gs_variant(out);
      CHECK(count->compiled && count->info.gs.count_words == 1);
      CHECK(count->info.gs.shape == POLY_GS_SHAPE_DYNAMIC_INDEXED);
      destroy_fake_shader(dev, out);
      free_fake_bos_from(before);
   }
   ralloc_free(b.shader);
}

static void
check_inline_oom(struct hk_device *dev, struct hk_physical_device *pdev,
                 const struct vk_shader_compile_info *info)
{
   /* vk_error() reports the injected failures through this mock instance. */
   struct vk_instance *instance = pdev->vk.instance;
   instance->base.type = VK_OBJECT_TYPE_INSTANCE;
   instance->base.client_visible = true;
   list_inithead(&instance->debug_utils.callbacks);
   list_inithead(&instance->debug_utils.instance_callbacks);
   list_inithead(&instance->debug_report.callbacks);
   pdev->vk.base.type = VK_OBJECT_TYPE_PHYSICAL_DEVICE;
   dev->vk.base.type = VK_OBJECT_TYPE_DEVICE;

   if (info->stage == MESA_SHADER_GEOMETRY)
      check_dynamic_gs_oom(dev);

   for (unsigned warm = 0; warm < 2; ++warm) {
      if (warm) {
         pdev->float64_shader = hk_create_softfloat64_shader();
         CHECK(pdev->float64_shader);
      }
      if (info->stage == MESA_SHADER_GEOMETRY)
         check_pool_failures(dev, pdev, info, warm, false);
      check_pool_failures(dev, pdev, info, warm, true);
   }
}

static void
check_global_case(enum agx_chip chip, mesa_shader_stage stage,
                  bool test_float64)
{
   fake_code_next = 0;

   struct hk_instance *instance = calloc(1, sizeof(*instance));
   struct hk_physical_device *pdev = calloc(1, sizeof(*pdev));
   struct hk_device *dev = calloc(1, sizeof(*dev));
   CHECK(instance && pdev && dev);
   pdev->vk.instance = &instance->vk;
   pdev->dev.chip = chip;
   pdev->dev.params.num_clusters_total = 1;
   pdev->dev.params.num_cores_per_cluster = 10;
   pdev->dev.shader_base = UINT64_C(0x100000000);
   dev->vk.base.device = &dev->vk;
   dev->vk.physical = &pdev->vk;
   dev->vk.alloc = *vk_default_allocator();
   dev->dev = pdev->dev;
   simple_mtx_init(&pdev->float64_lock, mtx_plain);

   struct vk_shader_compile_info info = {
      .stage = stage,
      .nir = build_global_atomic64_shader(stage, test_float64),
      .robustness = &vk_robustness_disabled,
      .set_layout_count = 0,
      .set_layouts = NULL,
   };
   if (chip == AGX_CHIP_G16G && test_float64 && stage == MESA_SHADER_COMPUTE)
      check_inline_oom(dev, pdev, &info);
   struct vk_features vk_feats = {0};
   struct hk_api_shader *api_shader = NULL;
   VkResult res = hk_compile_shader(dev, &info, NULL, &vk_feats,
                                    &dev->vk.alloc, &api_shader);
   CHECK(res == VK_SUCCESS && api_shader != NULL);

   struct hk_shader *shader = &api_shader->variants[0];
   CHECK(shader->compiled);
   CHECK(shader->b.info.uses_global_atomics);
   if (agx_chip_agx3_path(chip))
      CHECK(shader->info.agx3_uses_root);
   CHECK(shader->root_descriptor_size >=
         hk_root_descriptor_offset(shared_atomic64_locks) + sizeof(uint64_t));

   destroy_fake_shader(dev, api_shader);
   ralloc_free(pdev->float64_shader);
   simple_mtx_destroy(&pdev->float64_lock);
   free_fake_bos_from(0);
   free(dev);
   free(pdev);
   free(instance);
}

static nir_shader *
build_gs_float64_atomic_shader(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_GEOMETRY,
                                                  &agx_nir_options,
                                                  "gs_float64_atomic64");
   b.shader->info.gs.input_primitive = MESA_PRIM_POINTS;
   b.shader->info.gs.output_primitive = MESA_PRIM_POINTS;
   b.shader->info.gs.vertices_in = 1;
   b.shader->info.gs.vertices_out = 1;
   b.shader->info.gs.invocations = 1;
   b.shader->info.gs.active_stream_mask = 1;

   nir_variable *out_pos = nir_variable_create(
      b.shader, nir_var_shader_out, glsl_vec4_type(), "gl_Position");
   out_pos->data.location = VARYING_SLOT_POS;

   nir_def *addr = nir_imm_int64(&b, UINT64_C(0x200000000));
   nir_def *a = nir_global_atomic(&b, 64, addr, nir_imm_double(&b, 1.5),
                                  .atomic_op = nir_atomic_op_fadd);
   nir_def *bmin = nir_global_atomic(&b, 64, nir_iadd_imm(&b, addr, 8), a,
                                     .atomic_op = nir_atomic_op_fmin);
   nir_def *bmax = nir_global_atomic(&b, 64, nir_iadd_imm(&b, addr, 16), bmin,
                                     .atomic_op = nir_atomic_op_fmax);
   nir_store_global(&b, bmax, nir_iadd_imm(&b, addr, 256), .align_mul = 8,
                    .write_mask = 1);

   nir_store_var(&b, out_pos, nir_imm_vec4(&b, 0.0f, 0.0f, 0.0f, 1.0f), 0xf);
   nir_emit_vertex(&b, .stream_id = 0);
   nir_end_primitive(&b, .stream_id = 0);

   nir_shader_gather_info(b.shader, b.impl);
   return b.shader;
}

static void
check_gs_float64_case(enum agx_chip chip)
{
   fake_code_next = 0;

   struct hk_instance *instance = calloc(1, sizeof(*instance));
   struct hk_physical_device *pdev = calloc(1, sizeof(*pdev));
   struct hk_device *dev = calloc(1, sizeof(*dev));
   CHECK(instance && pdev && dev);
   pdev->vk.instance = &instance->vk;
   pdev->dev.chip = chip;
   pdev->dev.params.num_clusters_total = 1;
   pdev->dev.params.num_cores_per_cluster = 10;
   pdev->dev.shader_base = UINT64_C(0x100000000);
   dev->vk.base.device = &dev->vk;
   dev->vk.physical = &pdev->vk;
   dev->vk.alloc = *vk_default_allocator();
   dev->dev = pdev->dev;
   dev->heap_slots[0] = alloc_fake_bo(&dev->dev, 4096);
   simple_mtx_init(&pdev->float64_lock, mtx_plain);

   struct vk_shader_compile_info info = {
      .stage = MESA_SHADER_GEOMETRY,
      .nir = build_gs_float64_atomic_shader(),
      .robustness = &vk_robustness_disabled,
      .set_layout_count = 0,
      .set_layouts = NULL,
   };
   if (chip == AGX_CHIP_G16G)
      check_inline_oom(dev, pdev, &info);
   struct vk_features vk_feats = {0};
   struct hk_api_shader *api_shader = NULL;
   VkResult res = hk_compile_shader(dev, &info, NULL, &vk_feats,
                                    &dev->vk.alloc, &api_shader);
   CHECK(res == VK_SUCCESS && api_shader != NULL);

   struct hk_shader *shader = &api_shader->variants[HK_GS_VARIANT_MAIN];
   CHECK(shader->compiled);
   CHECK(shader->b.info.uses_global_atomics);
   CHECK(shader->root_descriptor_size >=
         hk_root_descriptor_offset(shared_atomic64_locks) + sizeof(uint64_t));

   destroy_fake_shader(dev, api_shader);
   ralloc_free(pdev->float64_shader);
   simple_mtx_destroy(&pdev->float64_lock);
   free_fake_bos_from(0);
   free(dev);
   free(pdev);
   free(instance);
}

static void
check_m5_sparse_bda_atomic64_case(void)
{
   fake_code_next = 0;

   struct hk_instance *instance = calloc(1, sizeof(*instance));
   struct hk_physical_device *pdev = calloc(1, sizeof(*pdev));
   struct hk_device *dev = calloc(1, sizeof(*dev));
   CHECK(instance && pdev && dev);
   pdev->vk.instance = &instance->vk;
   pdev->dev.chip = AGX_CHIP_G17S;
   pdev->dev.params.num_clusters_total = 1;
   pdev->dev.params.num_cores_per_cluster = 10;
   pdev->dev.params.features = DRM_ASAHI_FEATURE_SOFT_FAULTS;
   pdev->dev.shader_base = UINT64_C(0x100000000);
   p_atomic_set(&pdev->sparse_bda_residency, 1);
   dev->vk.base.device = &dev->vk;
   dev->vk.physical = &pdev->vk;
   dev->vk.alloc = *vk_default_allocator();
   dev->vk.enabled_features.sparseResidencyBuffer = true;
   dev->vk.enabled_features.bufferDeviceAddress = true;
   dev->vk.enabled_features.shaderBufferInt64Atomics = true;
   dev->dev = pdev->dev;
   simple_mtx_init(&pdev->float64_lock, mtx_plain);

   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options,
                                                  "m5_sparse_bda_atomic64");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_deref_instr *ptr = nir_build_deref_cast(
      &b, nir_imm_int64(&b, UINT64_C(0x200000000)), nir_var_mem_global,
      glsl_uint64_t_type(), 8);
   nir_def *v = nir_load_deref_with_access(
      &b, ptr, ACCESS_ATOMIC | ACCESS_COHERENT);
   nir_store_global(&b, v, nir_imm_int64(&b, UINT64_C(0x300000000)),
                    .align_mul = 8, .write_mask = 1);
   nir_shader_gather_info(b.shader, b.impl);

   struct vk_shader_compile_info info = {
      .stage = MESA_SHADER_COMPUTE,
      .nir = b.shader,
      .robustness = &vk_robustness_disabled,
      .set_layout_count = 0,
      .set_layouts = NULL,
   };
   struct vk_features vk_feats = dev->vk.enabled_features;
   struct hk_api_shader *api_shader = NULL;
   VkResult res = hk_compile_shader(dev, &info, NULL, &vk_feats,
                                    &dev->vk.alloc, &api_shader);
   CHECK(res == VK_SUCCESS && api_shader != NULL);

   struct hk_shader *shader = &api_shader->variants[0];
   CHECK(shader->compiled);
   CHECK(shader->b.info.uses_global_atomics);
   CHECK(shader->root_descriptor_size >=
         hk_root_descriptor_offset(shared_atomic64_locks) + sizeof(uint64_t));

   destroy_fake_shader(dev, api_shader);
   ralloc_free(pdev->float64_shader);
   simple_mtx_destroy(&pdev->float64_lock);
   free_fake_bos_from(0);
   free(dev);
   free(pdev);
   free(instance);
}

int
main(void)
{
   glsl_type_singleton_init_or_ref();
   check_gen9_serialized_call();
   const enum agx_chip chips[] = {
      AGX_CHIP_G17P,
      AGX_CHIP_G17G,
      AGX_CHIP_G18G,
   };

   for (unsigned i = 0; i < ARRAY_SIZE(chips); ++i) {
      /* 32764 B leaves 4 B for an in-shared lock word: no root read needed. */
      check_case(chips[i], 32764u, false);
      /* 32765 B (align(32765, 4) + 4 > 32768) and 32768 B take the overflow
       * lock buffer path, which emits load_root_agx and must set
       * agx3_uses_root so compute launches publish the root uniform range. */
      check_case(chips[i], 32765u, true);
      check_case(chips[i], 32768u, true);
   }

   const enum agx_chip all_chips[] = {
      AGX_CHIP_G13G,
      AGX_CHIP_G15S,
      AGX_CHIP_G16G,
      AGX_CHIP_G17P,
      AGX_CHIP_G17S,
      AGX_CHIP_G18G,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(all_chips); ++i) {
      check_global_case(all_chips[i], MESA_SHADER_COMPUTE, false);
      check_global_case(all_chips[i], MESA_SHADER_COMPUTE, true);
      check_global_case(all_chips[i], MESA_SHADER_FRAGMENT, false);
      check_global_case(all_chips[i], MESA_SHADER_FRAGMENT, true);
   }

   check_gs_float64_case(AGX_CHIP_G13G);
   check_gs_float64_case(AGX_CHIP_G16G);
   check_gs_float64_case(AGX_CHIP_G17P);
   check_gs_float64_case(AGX_CHIP_G17S);
   check_m5_sparse_bda_atomic64_case();

   glsl_type_singleton_decref();
   printf("hk_shared_atomic64_root: OK\n");
   return 0;
}
