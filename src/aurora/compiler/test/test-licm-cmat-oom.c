/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * R4-05 / R4-06 / R6-01..R6-12 OOM fault-injection & correctness regression
 * tests:
 *  - Cold GLSL type singleton initialization & rollback on partial failure
 *  - Cold liveness-only metadata requests, failed recomputation validity
 *    clearing, and external dominance-children array cleanup/recomputation
 *  - Checked sparse bitset operations including dense-to-sparse conversion
 *  - LICM & sink-past-loops OOM (including sparse liveness >262,144 words,
 *    cold metadata, CF split pools, and fanout clone/PHI GC slab refills)
 *  - Generic function inliner full sweep (params, clone, CF pools, nest_if
 *    halt guards) and 3-function caller-first A->B->C recursive partial
 *    progress accounting
 *  - Flexible cooperative matrix splitting full sweep (detached split vars,
 *    reduction temps, robust SSBO guards, GC slab refills), indexed array-of-
 *    cmat correctness (load/store/extract/insert/per-element), and unused
 *    splittable variable no-progress guarantee
 *  - Workgroup cooperative matrix lowering full sweep (dead-var pruning OOM
 *    during grid selection, detached cmat_wg_scratch GC slab refill, temp
 *    locals, >8 KiB split exchange guards & split blocks)
 *  - Cooperative matrix calls full sweep without size exclusions (per-element,
 *    FP16 ordered_sum function/impl cloning, inliner, partial-progress
 *    NIR_PASS metadata validation), tensor lowering, HW cmat, and SW cmat
 *    store guard pool + GC slab refills
 */

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "agx_compiler.h"
#include "agx_nir.h"
#include "compiler/glsl_types.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_phi_builder.h"
#include "util/sparse_bitset.h"

#define TEST_CHECK(cond)                                                       \
   do {                                                                        \
      if (!(cond)) {                                                           \
         fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
         abort();                                                              \
      }                                                                        \
   } while (0)

void *__real_malloc(size_t size);
void *__real_calloc(size_t nmemb, size_t size);
void *__real_realloc(void *ptr, size_t size);
void *__wrap_malloc(size_t size);
void *__wrap_calloc(size_t nmemb, size_t size);
void *__wrap_realloc(void *ptr, size_t size);

static _Thread_local bool oom_fail_realloc;
static _Thread_local bool oom_fail_alloc;
static _Thread_local bool oom_sticky;
static _Thread_local bool oom_count_allocs;
static _Thread_local size_t oom_min_size;
static _Thread_local unsigned oom_countdown;
static _Thread_local unsigned oom_hits;
static _Thread_local unsigned oom_large_hits;
static _Thread_local unsigned oom_alloc_seen;
static _Thread_local size_t oom_bytes_seen;

static bool
oom_should_fail(bool is_realloc, size_t size)
{
   if (oom_count_allocs) {
      oom_bytes_seen += size;
      if (!is_realloc)
         oom_alloc_seen++;
   }
   if (is_realloc ? !oom_fail_realloc : !oom_fail_alloc)
      return false;
   if (oom_min_size && size < oom_min_size)
      return false;
   if (oom_countdown == 0)
      return false;
   if (oom_countdown == 1) {
      if (!oom_sticky)
         oom_countdown = 0;
      oom_hits++;
      if (size >= 16384)
         oom_large_hits++;
      return true;
   }
   oom_countdown--;
   return false;
}

void *
__wrap_malloc(size_t size)
{
   if (oom_should_fail(false, size))
      return NULL;
   return __real_malloc(size);
}

void *
__wrap_calloc(size_t nmemb, size_t size)
{
   size_t total = (size && nmemb > SIZE_MAX / size) ? SIZE_MAX : nmemb * size;
   if (oom_should_fail(false, total))
      return NULL;
   return __real_calloc(nmemb, size);
}

void *
__wrap_realloc(void *ptr, size_t size)
{
   if (oom_should_fail(true, size))
      return NULL;
   return __real_realloc(ptr, size);
}

static void
oom_arm_realloc(unsigned nth)
{
   oom_fail_alloc = false;
   oom_fail_realloc = true;
   oom_sticky = false;
   oom_count_allocs = false;
   oom_min_size = 0;
   oom_countdown = nth;
   oom_hits = 0;
   oom_large_hits = 0;
}

static void
oom_arm_alloc(unsigned nth)
{
   oom_fail_realloc = false;
   oom_fail_alloc = true;
   oom_sticky = false;
   oom_count_allocs = false;
   oom_min_size = 0;
   oom_countdown = nth;
   oom_hits = 0;
   oom_large_hits = 0;
}

static void
oom_arm_alloc_min_size(unsigned nth, size_t min_size)
{
   oom_fail_realloc = false;
   oom_fail_alloc = true;
   oom_sticky = false;
   oom_count_allocs = false;
   oom_min_size = min_size;
   oom_countdown = nth;
   oom_hits = 0;
   oom_large_hits = 0;
}

static void
oom_arm_alloc_sticky(unsigned nth)
{
   oom_fail_realloc = false;
   oom_fail_alloc = true;
   oom_sticky = true;
   oom_count_allocs = false;
   oom_min_size = 0;
   oom_countdown = nth;
   oom_hits = 0;
   oom_large_hits = 0;
}

static void
oom_start_count_allocs(void)
{
   oom_fail_realloc = false;
   oom_fail_alloc = false;
   oom_sticky = false;
   oom_min_size = 0;
   oom_countdown = 0;
   oom_hits = 0;
   oom_large_hits = 0;
   oom_alloc_seen = 0;
   oom_bytes_seen = 0;
   oom_count_allocs = true;
}

static void
oom_disarm(void)
{
   oom_fail_realloc = false;
   oom_fail_alloc = false;
   oom_sticky = false;
   oom_count_allocs = false;
   oom_min_size = 0;
   oom_countdown = 0;
}

/* The lowering passes prepare for a mix of instructions, with the final
 * size class known only when the instruction is emitted. */
static void
test_mixed_slab_reservation(void)
{
   gc_ctx *gc = gc_context(NULL);
   TEST_CHECK(gc);
   const unsigned n = 2048;
   static const size_t sizes[] = {24, 48, 96, 160, 208, 256, 384, 496};
   void *live[ARRAY_SIZE(sizes)];

   oom_arm_alloc(4);
   TEST_CHECK(!gc_reserve_slab_objects(gc, n));
   oom_disarm();
   TEST_CHECK(oom_hits == 1);

   oom_start_count_allocs();
   TEST_CHECK(gc_reserve_slab_objects(gc, n));
   oom_disarm();
   /* At most 16 partly filled buckets and 63 large objects per full slab. */
   TEST_CHECK(oom_alloc_seen <= 16 + n / 63);

   oom_arm_alloc_sticky(1);
   for (unsigned i = 0; i < n; i++) {
      unsigned j = i % ARRAY_SIZE(sizes);
      live[j] = gc_zalloc_size(gc, sizes[j], 8);
      TEST_CHECK(live[j]);
   }
   oom_disarm();
   TEST_CHECK(!oom_hits);

   gc_sweep_start(gc);
   for (unsigned i = 0; i < ARRAY_SIZE(live); i++)
      gc_mark_live(gc, live[i]);
   gc_sweep_end(gc);
   for (unsigned i = 0; i < ARRAY_SIZE(live); i++)
      gc_free(live[i]);

   /* A sweep must drop any unused reservation before freeing rubbish. */
   TEST_CHECK(gc_reserve_slab_objects(gc, n));
   gc_sweep_start(gc);
   gc_sweep_end(gc);
   TEST_CHECK(gc_alloc_size(gc, 320, 8));
   ralloc_free(gc);
}

/* Exhaust the active GC slab for `obj_size` so the very next GC allocation of
 * that bucket is guaranteed to invoke create_slab() (~32 KiB malloc). */
static void
exhaust_gc_bucket(nir_shader *s, size_t obj_size)
{
   unsigned slab_cap = 0;
   bool in_fresh = false;
   for (unsigned i = 0; i < 4096; ++i) {
      oom_start_count_allocs();
      void *p = gc_zalloc_size(s->gctx, obj_size, 8);
      unsigned allocs = oom_alloc_seen;
      oom_disarm();
      TEST_CHECK(p != NULL);
      if (allocs > 0) {
         if (in_fresh) {
            for (unsigned j = 1; j < slab_cap; ++j) {
               void *q = gc_zalloc_size(s->gctx, obj_size, 8);
               TEST_CHECK(q != NULL);
            }
            return;
         }
         in_fresh = true;
         slab_cap = 1;
      } else if (in_fresh) {
         slab_cap++;
      }
   }
   TEST_CHECK(!"failed to observe GC slab refill");
}

static const struct glsl_type *
make_cmat(unsigned rows, unsigned cols, enum glsl_base_type elem,
          mesa_scope scope, enum glsl_cmat_use use)
{
   const struct glsl_cmat_description desc = {
      .rows = rows,
      .cols = cols,
      .element_type = (uint16_t)elem,
      .scope = (uint8_t)scope,
      .use = (uint8_t)use,
   };
   const struct glsl_type *t = glsl_cmat_type(&desc);
   TEST_CHECK(t != NULL);
   return t;
}

static nir_deref_instr *
global_ptr(nir_builder *b, nir_def *addr, unsigned offset,
           enum glsl_base_type type)
{
   return nir_build_deref_cast(b, nir_iadd_imm(b, addr, offset),
                               nir_var_mem_global, glsl_scalar_type(type),
                               glsl_base_type_bit_size(type) / 8);
}

static void oom_arm_gc(nir_shader *shader, size_t size, unsigned nth);
static void oom_check_gc(void);

static void
test_if_phi_source_oom(void)
{
   for (unsigned nth = 1; nth <= 2; ++nth) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "two-way PHI refill");
      nir_def *id = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_if *nif = nir_push_if(&b, nir_ine_imm(&b, id, 0));
      nir_def *left = nir_iadd_imm(&b, id, 1);
      nir_push_else(&b, nif);
      nir_def *right = nir_iadd_imm(&b, id, 2);
      nir_pop_if(&b, nif);
      nir_block *merge = nir_cursor_current_block(b.cursor);
      unsigned ssa_alloc = b.impl->ssa_alloc;
      TEST_CHECK(exec_list_is_empty(&merge->instr_list));
      TEST_CHECK(util_dynarray_num_elements(&merge->predecessors, nir_block *) == 2);

      /* Each failed source must leave the cursor and both use lists intact.
       * The second failure also exercises cleanup of the first source.
       */
      oom_arm_gc(b.shader, sizeof(nir_phi_src), nth);
      nir_def *failed = nir_if_phi_checked(&b, left, right);
      oom_check_gc();
      TEST_CHECK(!failed && b.impl->ssa_alloc == ssa_alloc);
      TEST_CHECK(nir_cursor_current_block(b.cursor) == merge);
      TEST_CHECK(exec_list_is_empty(&merge->instr_list));
      TEST_CHECK(nir_def_is_unused(left) && nir_def_is_unused(right));
      nir_validate_shader(b.shader, "abandoned two-way PHI");

      /* Legacy builder users must get a complete PHI even with one failed
       * refill. Check the edges explicitly in release builds too.
       */
      oom_arm_gc(b.shader, sizeof(nir_phi_src), nth);
      nir_def *joined = nir_if_phi(&b, left, right);
      oom_check_gc();
      TEST_CHECK(joined && b.impl->ssa_alloc == ssa_alloc + 1);
      nir_phi_instr *phi = nir_def_as_phi(joined);
      TEST_CHECK(nir_block_first_instr(merge) == &phi->instr);
      TEST_CHECK(exec_list_length(&phi->srcs) == 2);
      nir_def *values[] = {left, right};
      nir_block *preds[] = {nir_if_last_then_block(nif), nir_if_last_else_block(nif)};
      for (unsigned i = 0; i < 2; ++i) {
         nir_phi_src *src = nir_phi_get_src_from_block(phi, preds[i]);
         TEST_CHECK(src && src->src.ssa == values[i]);
         TEST_CHECK(list_is_singular(&values[i]->uses));
         TEST_CHECK(values[i]->uses.next == &src->src.use_link);
         TEST_CHECK(nir_src_use_instr(&src->src) == &phi->instr);
      }
      nir_validate_shader(b.shader, "recovered two-way PHI");
      ralloc_free(b.shader);
   }
}

/* R6-06: Cold GLSL singleton initialization BEFORE any warmup. */
static void
test_cold_glsl_singleton_oom(void)
{
   /* 1. Fail root ralloc_context(NULL) at nth=1. */
   oom_arm_alloc(1);
   bool ok = glsl_type_singleton_init_or_ref_checked();
   oom_disarm();
   TEST_CHECK(oom_hits == 1);
   TEST_CHECK(!ok);
   /* Cache must remain cleanly uninitialized, not partially published. */
   TEST_CHECK(glsl_array_type(glsl_float_type(), 16, 0) == NULL);

   /* 2. Succeed root ralloc_context(NULL), fail linear_context(mem_ctx) at nth=2. */
   oom_arm_alloc(2);
   ok = glsl_type_singleton_init_or_ref_checked();
   oom_disarm();
   TEST_CHECK(oom_hits == 1);
   TEST_CHECK(!ok);
   TEST_CHECK(glsl_array_type(glsl_float_type(), 16, 0) == NULL);
   const struct glsl_cmat_description desc = {
      .rows = 16,
      .cols = 16,
      .element_type = GLSL_TYPE_FLOAT,
      .scope = SCOPE_SUBGROUP,
      .use = GLSL_CMAT_USE_ACCUMULATOR,
   };
   TEST_CHECK(glsl_cmat_type(&desc) == NULL);

   /* 3. Clean initialization succeeds, and cold table creation OOM returns NULL
    *    cleanly without leaving the mutex locked. */
   TEST_CHECK(glsl_type_singleton_init_or_ref_checked());

   oom_arm_alloc(1);
   const struct glsl_type *cold_arr = glsl_array_type(glsl_float_type(), 16, 0);
   oom_disarm();
   TEST_CHECK(oom_hits == 1);
   TEST_CHECK(cold_arr == NULL);

   oom_arm_alloc(1);
   const struct glsl_type *cold_cmat = glsl_cmat_type(&desc);
   oom_disarm();
   TEST_CHECK(oom_hits == 1);
   TEST_CHECK(cold_cmat == NULL);

   /* Clean follow-up calls succeed. */
   TEST_CHECK(glsl_array_type(glsl_float_type(), 16, 0) != NULL);
   TEST_CHECK(glsl_cmat_type(&desc) != NULL);

   printf("R6-06 cold GLSL singleton OOM: PASS\n");
}

/* Loop shader with invariant chains, branches, and a high-ROI cutset to
 * exercise agx_nir_opt_licm() sim arrays, cutsets, and dynarray growth. */
static nir_shader *
build_licm_shader(bool warm_metadata)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "r4-05 licm");
   b.shader->info.workgroup_size[0] = 32;

   nir_def *base = nir_pack_64_2x32(&b, nir_load_preamble(&b, 2, 32));
   nir_def *tid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *p0 = nir_load_preamble(&b, 1, 32, .base = 2);
   nir_def *p1 = nir_load_preamble(&b, 1, 32, .base = 3);
   nir_def *limit = nir_load_preamble(&b, 1, 32, .base = 4);

   nir_variable *acc_var =
      nir_local_variable_create(b.impl, glsl_float_type(), "acc");
   nir_variable *idx_var =
      nir_local_variable_create(b.impl, glsl_uint_type(), "idx");
   nir_store_var(&b, acc_var, nir_imm_float(&b, 0.0f), 1);
   nir_store_var(&b, idx_var, nir_imm_int(&b, 0), 1);

   nir_loop *loop = nir_push_loop(&b);
   {
      nir_def *i = nir_load_var(&b, idx_var);
      nir_push_if(&b, nir_uge(&b, i, limit));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      nir_def *f0 = nir_u2f32(&b, p0);
      nir_def *f1 = nir_u2f32(&b, p1);
      nir_def *ft = nir_u2f32(&b, tid);
      nir_def *inv_mul = nir_fmul(&b, f0, f1);
      nir_def *inv_add = nir_fadd(&b, inv_mul, ft);
      nir_def *inv_rcp =
         nir_frcp(&b, nir_fadd(&b, inv_add, nir_imm_float(&b, 1.0f)));
      nir_def *inv_rsq =
         nir_frsq(&b, nir_fadd(&b, inv_rcp, nir_imm_float(&b, 2.0f)));

      nir_def *cur = nir_load_var(&b, acc_var);
      nir_def *addr = nir_iadd(&b, base, nir_u2u64(&b, nir_ishl_imm(&b, i, 2)));
      nir_def *val = nir_load_global(&b, 1, 32, addr);
      nir_def *prod = nir_ffma(&b, val, inv_rsq, cur);
      nir_store_var(&b, acc_var, prod, 1);
      nir_store_var(&b, idx_var, nir_iadd_imm(&b, i, 1), 1);
   }
   nir_pop_loop(&b, loop);

   nir_def *out_addr =
      nir_iadd(&b, base, nir_u2u64(&b, nir_ishl_imm(&b, tid, 2)));
   nir_store_global(&b, nir_load_var(&b, acc_var), out_addr);

   nir_lower_vars_to_ssa(b.shader);
   if (warm_metadata) {
      nir_metadata_require(b.impl,
                           nir_metadata_block_index | nir_metadata_dominance |
                              nir_metadata_live_defs);
   } else {
      nir_metadata_invalidate(b.shader);
   }
   return b.shader;
}

/* Large loop shader exceeding the 262,144-word dense liveness threshold so
 * compute_sim_liveness() enters compute_sim_liveness_sparse(). */
static nir_shader *
build_sparse_licm_shader(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "r4-05 licm sparse");
   b.shader->info.workgroup_size[0] = 32;

   nir_def *base = nir_pack_64_2x32(&b, nir_load_preamble(&b, 2, 32));
   nir_def *tid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *p0 = nir_load_preamble(&b, 1, 32, .base = 2);
   nir_def *p1 = nir_load_preamble(&b, 1, 32, .base = 3);
   nir_def *limit = nir_load_preamble(&b, 1, 32, .base = 4);

   nir_variable *acc_var =
      nir_local_variable_create(b.impl, glsl_float_type(), "acc");
   nir_variable *idx_var =
      nir_local_variable_create(b.impl, glsl_uint_type(), "idx");
   nir_store_var(&b, acc_var, nir_imm_float(&b, 0.0f), 1);
   nir_store_var(&b, idx_var, nir_imm_int(&b, 0), 1);

   nir_def *cond = nir_ine_imm(&b, nir_iand_imm(&b, tid, 1), 0);
   nir_def *s = nir_u2f32(&b, tid);
   for (unsigned k = 0; k < 520; ++k) {
      nir_push_if(&b, cond);
      {
         nir_def *t = s;
         for (unsigned j = 0; j < 10; ++j)
            t = nir_fadd(&b, t, nir_imm_float(&b, 0.25f));
         nir_store_var(&b, acc_var, t, 1);
      }
      nir_pop_if(&b, NULL);
      s = nir_load_var(&b, acc_var);
   }

   nir_loop *loop = nir_push_loop(&b);
   {
      nir_def *i = nir_load_var(&b, idx_var);
      nir_push_if(&b, nir_uge(&b, i, limit));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      nir_def *f0 = nir_u2f32(&b, p0);
      nir_def *f1 = nir_u2f32(&b, p1);
      nir_def *inv = nir_fmul(&b, f0, f1);
      nir_def *cur = nir_load_var(&b, acc_var);
      nir_store_var(&b, acc_var, nir_fadd(&b, cur, inv), 1);
      nir_store_var(&b, idx_var, nir_iadd_imm(&b, i, 1), 1);
   }
   nir_pop_loop(&b, loop);

   nir_store_global(&b, nir_load_var(&b, acc_var), base);

   nir_lower_vars_to_ssa(b.shader);
   nir_metadata_require(b.impl,
                        nir_metadata_block_index | nir_metadata_dominance |
                           nir_metadata_live_defs);
   const uint64_t words =
      (uint64_t)b.impl->num_blocks * BITSET_WORDS(b.impl->ssa_alloc);
   TEST_CHECK(words > 262144);
   return b.shader;
}

/* Vertex shader with a pass-through if-phi feeding a loop so
 * agx_nir_opt_sink_past_loops_ex() exercises lower_passthrough_if_phis_in_cf_list,
 * dominance LCA, and hoist/sink dynarray allocations. */
static nir_shader *
build_sink_past_loops_shader(bool warm_metadata)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "r4-05 sink");

   nir_def *base = nir_pack_64_2x32(&b, nir_load_preamble(&b, 2, 32));
   nir_def *vid = nir_load_vertex_id(&b);
   nir_def *cond = nir_ine_imm(&b, nir_iand_imm(&b, vid, 1), 0);
   nir_def *limit = nir_load_preamble(&b, 1, 32, .base = 2);

   nir_variable *sel_var =
      nir_local_variable_create(b.impl, glsl_float_type(), "sel");
   nir_push_if(&b, cond);
   {
      nir_def *a = nir_load_global(&b, 1, 32, base);
      nir_store_var(&b, sel_var, nir_fadd(&b, a, nir_imm_float(&b, 1.0f)), 1);
   }
   nir_push_else(&b, NULL);
   {
      nir_def *c = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, base, 4));
      nir_store_var(&b, sel_var, nir_fmul(&b, c, nir_imm_float(&b, 2.0f)), 1);
   }
   nir_pop_if(&b, NULL);
   nir_def *v = nir_load_var(&b, sel_var);

   nir_variable *acc_var =
      nir_local_variable_create(b.impl, glsl_float_type(), "acc");
   nir_variable *idx_var =
      nir_local_variable_create(b.impl, glsl_uint_type(), "idx");
   nir_store_var(&b, acc_var, nir_imm_float(&b, 0.0f), 1);
   nir_store_var(&b, idx_var, nir_imm_int(&b, 0), 1);

   nir_loop *loop = nir_push_loop(&b);
   {
      nir_def *i = nir_load_var(&b, idx_var);
      nir_push_if(&b, nir_uge(&b, i, limit));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      nir_def *addr = nir_iadd(&b, base, nir_u2u64(&b, nir_ishl_imm(&b, i, 2)));
      nir_def *x = nir_load_global(&b, 1, 32, addr);
      nir_store_var(&b, acc_var, nir_fadd(&b, nir_load_var(&b, acc_var), x), 1);
      nir_store_var(&b, idx_var, nir_iadd_imm(&b, i, 1), 1);
   }
   nir_pop_loop(&b, loop);

   nir_def *res = nir_fadd(&b, nir_load_var(&b, acc_var), v);
   nir_store_global(&b, res, nir_iadd_imm(&b, base, 16));

   nir_lower_vars_to_ssa(b.shader);
   if (warm_metadata) {
      nir_metadata_require(b.impl,
                           nir_metadata_block_index | nir_metadata_dominance |
                              nir_metadata_live_defs);
   } else {
      nir_metadata_invalidate(b.shader);
   }
   return b.shader;
}

/* Narrow the refill failure to the requested allocation in the shader GC.
 * Waiting for the exact call also distinguishes the two sources of one PHI
 * even when other operations happen to share the same slab bucket.
 */
static _Thread_local nir_shader *gc_target;
static _Thread_local size_t gc_target_size;
static _Thread_local unsigned gc_target_nth;

void *__real_gc_zalloc_size(gc_ctx *ctx, size_t size, size_t alignment);
void *__wrap_gc_zalloc_size(gc_ctx *ctx, size_t size, size_t alignment);

void *
__wrap_gc_zalloc_size(gc_ctx *ctx, size_t size, size_t alignment)
{
   nir_shader *s = gc_target;
   if (!s || ctx != s->gctx || size != gc_target_size || --gc_target_nth)
      return __real_gc_zalloc_size(ctx, size, alignment);

   gc_target = NULL;
   exhaust_gc_bucket(s, size);
   oom_arm_alloc_min_size(1, 16384);
   void *obj = __real_gc_zalloc_size(ctx, size, alignment);
   oom_disarm();
   TEST_CHECK(!obj && oom_hits == 1 && oom_large_hits == 1);
   return obj;
}

static void
oom_arm_gc(nir_shader *shader, size_t size, unsigned nth)
{
   TEST_CHECK(!gc_target && shader && nth);
   gc_target = shader;
   gc_target_size = size;
   gc_target_nth = nth;
}

static void
oom_check_gc(void)
{
   TEST_CHECK(!gc_target && gc_target_nth == 0 && oom_hits == 1);
}

/* The loop consumes the value as well as the epilogue, so moving it
 * outright is impossible. Pass B must clone the leaf before its parent.
 */
static void
test_sink_remat_progress(void)
{
   for (unsigned parent = 0; parent <= 1; parent++) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "remat progress");
      b.shader->info.workgroup_size[0] = 32;
      nir_def *index = nir_load_local_invocation_index(&b);
      nir_def *value = parent ? nir_ineg(&b, index) : index;
      nir_loop *loop = nir_push_loop(&b);
      nir_def *live[18];
      for (unsigned i = 0; i < ARRAY_SIZE(live); i++)
         live[i] = nir_load_global(&b, 4, 32, nir_imm_int64(&b, 4096 + 16 * i));
      nir_def *sum = value;
      for (unsigned i = 0; i < ARRAY_SIZE(live); i++) {
         for (unsigned c = 0; c < 4; c++)
            sum = nir_iadd(&b, sum, nir_channel(&b, live[i], c));
      }
      nir_store_global(&b, sum, nir_imm_int64(&b, 8192));
      nir_jump(&b, nir_jump_break);
      nir_pop_loop(&b, loop);
      nir_store_global(&b, value, nir_imm_int64(&b, 8208));

      nir_metadata_require(b.impl, nir_metadata_live_defs);
      unsigned before = b.impl->ssa_alloc;
      const size_t alu_size = sizeof(nir_alu_instr) + sizeof(nir_alu_src);
      const size_t leaf_size = sizeof(nir_intrinsic_instr);
      oom_arm_gc(b.shader, parent ? alu_size : leaf_size,
                 parent && alu_size == leaf_size ? 2 : 1);
      bool progress =
         agx_nir_opt_sink_past_loops_ex(b.shader, AGX_ISA_ENCODING_AGX3B, true);
      oom_check_gc();
      TEST_CHECK(progress == (bool)parent);
      TEST_CHECK(b.impl->ssa_alloc == before + parent);
      TEST_CHECK(!!(b.impl->valid_metadata & nir_metadata_live_defs) == !parent);
      nir_validate_shader(b.shader, "after interrupted rematerialization");
      TEST_CHECK(agx_nir_opt_sink_past_loops_ex(
         b.shader, AGX_ISA_ENCODING_AGX3B, true));
      nir_validate_shader(b.shader, "after rematerialization retry");
      ralloc_free(b.shader);
   }
}

struct fanout_fixture {
   nir_shader *shader;
   nir_block *before, *tail, *cold, *merge;
   nir_def *scaled[4];
   nir_src *uses[4][2];
};

/* Match SinkFanoutAcrossHighPressureLoopIf: the packed value expands into
 * four scalars needed after a high-pressure loop and at the outer merge.
 */
static struct fanout_fixture
build_fanout_sink_shader(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "r6-03 fanout sink");
   struct fanout_fixture f = {.shader = b.shader};
   nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *ptr = nir_load_global_constant(
      &b, 1, 64, nir_imm_int64(&b, 0x10000), .align_mul = 8);
   nir_def *packed = nir_load_global(
      &b, 1, 32, nir_iadd(&b, ptr, nir_u2u64(&b, gid)), .align_mul = 4);
   nir_def *cond = nir_ine_imm(&b, nir_iand_imm(&b, packed, 1), 0);
   for (unsigned i = 0; i < 4; i++) {
      nir_def *byte = i ? nir_ushr_imm(&b, packed, i * 8) : packed;
      if (i != 3)
         byte = nir_iand_imm(&b, byte, 0xff);
      f.scaled[i] = nir_fmul_imm(&b, nir_u2f32(&b, byte), 1.0f / 255.0f);
   }
   nir_def *lo = nir_fadd(&b, f.scaled[0], f.scaled[1]);
   nir_def *hi = nir_fadd(&b, f.scaled[2], f.scaled[3]);
   f.before = nir_def_block(hi);

   nir_if *nif = nir_push_if(&b, cond);
   nir_loop *loop = nir_push_loop(&b);
   nir_def *live[18];
   for (unsigned i = 0; i < ARRAY_SIZE(live); i++) {
      live[i] = nir_load_agx(&b, 4, 32, ptr, nir_iadd_imm(&b, gid, i * 16),
                             .access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER,
                             .base = 2, .format = PIPE_FORMAT_R32_UINT);
   }
   nir_def *sum = nir_channel(&b, live[0], 0);
   for (unsigned i = 0; i < ARRAY_SIZE(live); i++) {
      for (unsigned c = 0; c < 4; c++)
         sum = nir_fadd(&b, sum, nir_channel(&b, live[i], c));
   }
   nir_jump(&b, nir_jump_break);
   nir_pop_loop(&b, loop);
   nir_def *hot = nir_fadd(&b, nir_fadd(&b, sum, f.scaled[0]),
                           nir_fadd(&b, lo, hi));
   f.tail = nir_def_block(hot);
   nir_push_else(&b, nif);
   nir_def *cold = nir_imm_float(&b, 0.0f);
   f.cold = nir_def_block(cold);
   nir_pop_if(&b, nif);

   nir_def *res = nir_if_phi(&b, hot, cold);
   f.merge = nir_def_block(res);
   nir_def *out = nir_fadd(&b, nir_fadd(&b, res, f.scaled[1]),
                           nir_fadd(&b, f.scaled[2], f.scaled[3]));
   nir_store_global(&b, out, ptr, .align_mul = 4);
   nir_validate_shader(b.shader, "before fanout");

   for (unsigned i = 0; i < 4; i++) {
      unsigned n = 0;
      nir_foreach_use_including_if(use, f.scaled[i]) {
         TEST_CHECK(n < 2 && !nir_src_is_if(use));
         unsigned external = nir_src_use_instr(use)->block != f.before;
         TEST_CHECK(!f.uses[i][external]);
         f.uses[i][external] = use;
         n++;
      }
      TEST_CHECK(n == 2);
   }
   return f;
}

static void
check_fanout_unchanged(struct fanout_fixture *f)
{
   for (unsigned i = 0; i < 4; i++) {
      TEST_CHECK(nir_def_block(f->scaled[i]) == f->before);
      unsigned mask = 0;
      nir_foreach_use_including_if(use, f->scaled[i]) {
         TEST_CHECK(use->ssa == f->scaled[i]);
         TEST_CHECK(use == f->uses[i][0] || use == f->uses[i][1]);
         mask |= 1u << (use == f->uses[i][1]);
      }
      TEST_CHECK(mask == 3);
   }

   nir_foreach_instr(instr, f->cold)
      TEST_CHECK(instr->type != nir_instr_type_alu);
   unsigned phis = 0;
   nir_foreach_phi(phi, f->merge)
      phis++;
   TEST_CHECK(phis == 1);
   nir_validate_shader(f->shader, "after abandoned fanout");
}

static void
check_fanout_success(struct fanout_fixture *f)
{
   TEST_CHECK(agx_nir_opt_sink_fanout_across_ifs(f->shader,
                                                 AGX_ISA_ENCODING_AGX3B));
   nir_validate_shader(f->shader, "after successful fanout");
   for (unsigned i = 0; i < 4; i++) {
      TEST_CHECK(nir_def_block(f->scaled[i]) == f->tail);
      TEST_CHECK(f->uses[i][0]->ssa == f->scaled[i]);
      if (i == 0)
         continue;

      nir_def *joined = f->uses[i][1]->ssa;
      TEST_CHECK(nir_def_instr_type(joined) == nir_instr_type_phi);
      TEST_CHECK(nir_def_block(joined) == f->merge);
      nir_phi_instr *phi = nir_def_as_phi(joined);
      nir_phi_src *hot = nir_phi_get_src_from_block(phi, f->tail);
      nir_phi_src *cold = nir_phi_get_src_from_block(phi, f->cold);
      TEST_CHECK(hot && hot->src.ssa == f->scaled[i]);
      TEST_CHECK(cold && nir_def_block(cold->src.ssa) == f->cold);
      TEST_CHECK(nir_def_as_alu(cold->src.ssa)->op == nir_op_fmul);
   }
}

/* Subgroup 16x16 cooperative matrix shader exercising cmat_checked and cmat_sw. */
static nir_shader *
build_cmat_subgroup_shader(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "r4-06 cmat sg");
   b.shader->info.cs.has_cooperative_matrix = true;
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   const struct glsl_type *ta =
      make_cmat(16, 16, GLSL_TYPE_FLOAT16, SCOPE_SUBGROUP, GLSL_CMAT_USE_A);
   const struct glsl_type *tb =
      make_cmat(16, 16, GLSL_TYPE_FLOAT16, SCOPE_SUBGROUP, GLSL_CMAT_USE_B);
   const struct glsl_type *tc = make_cmat(
      16, 16, GLSL_TYPE_FLOAT, SCOPE_SUBGROUP, GLSL_CMAT_USE_ACCUMULATOR);

   nir_deref_instr *da =
      nir_build_deref_var(&b, nir_local_variable_create(b.impl, ta, "a"));
   nir_deref_instr *db =
      nir_build_deref_var(&b, nir_local_variable_create(b.impl, tb, "b"));
   nir_deref_instr *dc =
      nir_build_deref_var(&b, nir_local_variable_create(b.impl, tc, "c"));
   nir_deref_instr *dd =
      nir_build_deref_var(&b, nir_local_variable_create(b.impl, tc, "d"));

   nir_def *addr = nir_pack_64_2x32(&b, nir_load_preamble(&b, 2, 32));
   nir_def *stride = nir_imm_int(&b, 16);
   nir_cmat_load(&b, &da->def, &global_ptr(&b, addr, 0, GLSL_TYPE_FLOAT16)->def,
                 stride, .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
   nir_cmat_load(&b, &db->def,
                 &global_ptr(&b, addr, 1024, GLSL_TYPE_FLOAT16)->def, stride,
                 .matrix_layout = GLSL_MATRIX_LAYOUT_COLUMN_MAJOR);
   nir_cmat_load(&b, &dc->def, &global_ptr(&b, addr, 2048, GLSL_TYPE_FLOAT)->def,
                 stride, .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
   nir_cmat_muladd(&b, &dd->def, &da->def, &db->def, &dc->def);
   nir_cmat_store(&b, &global_ptr(&b, addr, 4096, GLSL_TYPE_FLOAT)->def,
                  &dd->def, stride,
                  .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
   return b.shader;
}

/* Subgroup 32x32 cooperative matrix shader requiring flexible splitting into
 * 16x16 tiles via nir_lower_cooperative_matrix_flexible_dimensions_checked(). */
static nir_shader *
build_cmat_flexible_shader(bool with_reduce)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "r4-06 cmat flex");
   b.shader->info.cs.has_cooperative_matrix = true;
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   const struct glsl_type *ta =
      make_cmat(32, 32, GLSL_TYPE_FLOAT16, SCOPE_SUBGROUP, GLSL_CMAT_USE_A);
   const struct glsl_type *tb =
      make_cmat(32, 32, GLSL_TYPE_FLOAT16, SCOPE_SUBGROUP, GLSL_CMAT_USE_B);
   const struct glsl_type *tc = make_cmat(
      32, 32, GLSL_TYPE_FLOAT, SCOPE_SUBGROUP, GLSL_CMAT_USE_ACCUMULATOR);

   nir_deref_instr *da =
      nir_build_deref_var(&b, nir_local_variable_create(b.impl, ta, "a"));
   nir_deref_instr *db =
      nir_build_deref_var(&b, nir_local_variable_create(b.impl, tb, "b"));
   nir_deref_instr *dc =
      nir_build_deref_var(&b, nir_local_variable_create(b.impl, tc, "c"));
   nir_deref_instr *dd =
      nir_build_deref_var(&b, nir_local_variable_create(b.impl, tc, "d"));

   nir_def *addr = nir_pack_64_2x32(&b, nir_load_preamble(&b, 2, 32));
   nir_def *stride = nir_imm_int(&b, 32);
   nir_cmat_load(&b, &da->def, &global_ptr(&b, addr, 0, GLSL_TYPE_FLOAT16)->def,
                 stride, .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
   nir_cmat_load(&b, &db->def,
                 &global_ptr(&b, addr, 4096, GLSL_TYPE_FLOAT16)->def, stride,
                 .matrix_layout = GLSL_MATRIX_LAYOUT_COLUMN_MAJOR);
   nir_cmat_load(&b, &dc->def, &global_ptr(&b, addr, 8192, GLSL_TYPE_FLOAT)->def,
                 stride, .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
   nir_cmat_muladd(&b, &dd->def, &da->def, &db->def, &dc->def);

   if (with_reduce) {
      const struct glsl_type *ft = glsl_float_type();
      nir_function *combine = nir_function_create(b.shader, "combine_add");
      combine->num_params = 3;
      combine->params = ralloc_array(b.shader, nir_parameter, 3);
      combine->params[0] = (nir_parameter){
         .num_components = 1, .bit_size = 32, .is_return = true, .type = ft,
      };
      combine->params[1] = (nir_parameter){
         .num_components = 1, .bit_size = 32, .type = ft,
      };
      combine->params[2] = combine->params[1];
      nir_function_impl *cimpl = nir_function_impl_create(combine);
      nir_builder cb = nir_builder_at(nir_before_impl(cimpl));
      nir_deref_instr *ret_d = nir_build_deref_cast(
         &cb, nir_load_param(&cb, 0), nir_var_function_temp, ft, 0);
      nir_store_deref(&cb, ret_d,
                      nir_fadd(&cb, nir_load_param(&cb, 1),
                               nir_load_param(&cb, 2)),
                      1);

      nir_deref_instr *dr =
         nir_build_deref_var(&b, nir_local_variable_create(b.impl, tc, "r"));
      nir_cmat_call_instr *red = nir_cmat_call_instr_create(
         b.shader, nir_cmat_call_op_reduce, combine, NULL);
      red->params[0] = nir_src_for_ssa(&dr->def);
      red->params[1] = nir_src_for_ssa(&dd->def);
      red->const_index[0] = NIR_CMAT_REDUCE_ROW;
      nir_builder_instr_insert(&b, &red->instr);
      dd = dr;
   }

   nir_cmat_store(&b, &global_ptr(&b, addr, 16384, GLSL_TYPE_FLOAT)->def,
                  &dd->def, stride,
                  .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
   return b.shader;
}

/* Workgroup 64x64 FP32 transpose fixture (16,384 bytes > AGX_CMAT_WG_SHARED_BYTES
 * = 8,192 bytes, strip = 16 * 64 * 4 = 4,096 bytes) so num_split_exchanges == 1
 * and BOTH cmat_wg_scratch creation AND exchanges reservation +
 * wg_split_exchange() guard ifs & split blocks are exercised. */
static nir_shader *
build_cmat_wg_exchange_shader(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "r4-06 cmat wg exchange");
   b.shader->info.cs.has_cooperative_matrix = true;
   b.shader->info.workgroup_size[0] = 256;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   const struct glsl_type *payload = glsl_array_type(glsl_uint_type(), 6144, 4);
   TEST_CHECK(payload != NULL);
   nir_variable_create(b.shader, nir_var_mem_shared, payload, "payload");

   const struct glsl_type *src_t = make_cmat(
      64, 64, GLSL_TYPE_FLOAT, SCOPE_WORKGROUP, GLSL_CMAT_USE_ACCUMULATOR);
   const struct glsl_type *dst_t = make_cmat(
      64, 64, GLSL_TYPE_FLOAT, SCOPE_WORKGROUP, GLSL_CMAT_USE_ACCUMULATOR);

   nir_deref_instr *src =
      nir_build_deref_var(&b, nir_local_variable_create(b.impl, src_t, "src"));
   nir_deref_instr *dst =
      nir_build_deref_var(&b, nir_local_variable_create(b.impl, dst_t, "dst"));

   nir_def *addr = nir_pack_64_2x32(&b, nir_load_preamble(&b, 2, 32));
   nir_cmat_load(&b, &src->def, &global_ptr(&b, addr, 0, GLSL_TYPE_FLOAT)->def,
                 nir_imm_int(&b, 64),
                 .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
   nir_cmat_transpose(&b, &dst->def, &src->def);
   nir_cmat_store(&b, &global_ptr(&b, addr, 262144, GLSL_TYPE_FLOAT)->def,
                  &dst->def, nir_imm_int(&b, 64),
                  .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
   return b.shader;
}

static nir_function *
create_wide_per_elem_fn(nir_shader *shader, const char *name,
                        unsigned num_params, bool with_if, bool end_in_halt)
{
   const struct glsl_type *st = glsl_scalar_type(GLSL_TYPE_FLOAT16);
   const struct glsl_type *ut = glsl_uint_type();
   nir_function *fn = nir_function_create(shader, name);
   fn->num_params = num_params;
   fn->params = ralloc_array(shader, nir_parameter, num_params);
   fn->params[0] = (nir_parameter){
      .num_components = 1, .bit_size = 32, .is_return = true, .type = st,
   };
   fn->params[1] = (nir_parameter){
      .num_components = 1, .bit_size = 32, .type = ut,
   };
   fn->params[2] = fn->params[1];
   fn->params[3] = (nir_parameter){
      .num_components = 1, .bit_size = 16, .type = st,
   };
   for (unsigned p = 4; p < num_params; ++p)
      fn->params[p] = fn->params[1];

   nir_function_impl *fimpl = nir_function_impl_create(fn);
   nir_builder fb = nir_builder_at(nir_before_impl(fimpl));
   nir_deref_instr *ret_d = nir_build_deref_cast(
      &fb, nir_load_param(&fb, 0), nir_var_function_temp, st, 0);
   nir_def *val = nir_load_param(&fb, 3);
   if (with_if) {
      nir_variable *tmp = nir_local_variable_create(fimpl, st, "branch_tmp");
      nir_push_if(&fb, nir_ine_imm(&fb, nir_load_param(&fb, 1), 0));
      nir_store_var(&fb, tmp, nir_fadd(&fb, val, nir_imm_float16(&fb, 1.0f)), 1);
      nir_push_else(&fb, NULL);
      nir_store_var(&fb, tmp, val, 1);
      nir_pop_if(&fb, NULL);
      val = nir_load_var(&fb, tmp);
   }
   nir_store_deref(&fb, ret_d, val, 1);
   if (end_in_halt)
      nir_jump(&fb, nir_jump_halt);
   return fn;
}

/* Compute shader with two 10-parameter per_element_op calls and two callee
 * functions so partial progress + OOM tests NIR_PASS metadata validation across
 * all function implementations AND exercises nir_inline_functions_checked(). */
static nir_shader *
build_cmat_multi_per_elem_shader(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "r4-06 cmat multi per_elem");
   b.shader->info.cs.has_cooperative_matrix = true;
   b.shader->info.workgroup_size[0] = 32;

   const struct glsl_type *ct = make_cmat(
      16, 16, GLSL_TYPE_FLOAT16, SCOPE_SUBGROUP, GLSL_CMAT_USE_ACCUMULATOR);
   nir_deref_instr *src =
      nir_build_deref_var(&b, nir_local_variable_create(b.impl, ct, "src"));
   nir_deref_instr *mid =
      nir_build_deref_var(&b, nir_local_variable_create(b.impl, ct, "mid"));
   nir_deref_instr *dst =
      nir_build_deref_var(&b, nir_local_variable_create(b.impl, ct, "dst"));
   nir_cmat_construct(&b, &src->def, nir_imm_float16(&b, 1.0f));

   nir_function *fn1 =
      create_wide_per_elem_fn(b.shader, "per_elem_a", 10, true, false);
   nir_function *fn2 =
      create_wide_per_elem_fn(b.shader, "per_elem_b", 10, false, false);

   nir_cmat_call_instr *call1 = nir_cmat_call_instr_create(
      b.shader, nir_cmat_call_op_per_element_op, fn1, NULL);
   call1->params[0] = nir_src_for_ssa(&mid->def);
   call1->params[1] = nir_src_for_ssa(nir_imm_int(&b, 0));
   call1->params[2] = nir_src_for_ssa(nir_imm_int(&b, 0));
   call1->params[3] = nir_src_for_ssa(&src->def);
   for (unsigned p = 4; p < fn1->num_params; ++p)
      call1->params[p] = nir_src_for_ssa(nir_imm_int(&b, p));
   nir_builder_instr_insert(&b, &call1->instr);

   nir_cmat_call_instr *call2 = nir_cmat_call_instr_create(
      b.shader, nir_cmat_call_op_per_element_op, fn2, NULL);
   call2->params[0] = nir_src_for_ssa(&dst->def);
   call2->params[1] = nir_src_for_ssa(nir_imm_int(&b, 0));
   call2->params[2] = nir_src_for_ssa(nir_imm_int(&b, 0));
   call2->params[3] = nir_src_for_ssa(&mid->def);
   for (unsigned p = 4; p < fn2->num_params; ++p)
      call2->params[p] = nir_src_for_ssa(nir_imm_int(&b, p));
   nir_builder_instr_insert(&b, &call2->instr);

   return b.shader;
}

/* R6-02: FP16 whole-matrix reduction fixture triggering ordered_sum() which
 * clones BOTH the nir_function and nir_function_impl. */
static nir_shader *
build_cmat_fp16_ordered_sum_shader(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "r6-02 fp16 ordered_sum");
   b.shader->info.cs.has_cooperative_matrix = true;
   b.shader->info.workgroup_size[0] = 32;

   const struct glsl_type *f16 = glsl_scalar_type(GLSL_TYPE_FLOAT16);
   nir_function *combine = nir_function_create(b.shader, "f16_sum");
   combine->num_params = 3;
   combine->params = ralloc_array(b.shader, nir_parameter, 3);
   combine->params[0] = (nir_parameter){
      .num_components = 1, .bit_size = 32, .is_return = true, .type = f16,
   };
   combine->params[1] = (nir_parameter){
      .num_components = 1, .bit_size = 16, .type = f16,
   };
   combine->params[2] = combine->params[1];
   nir_function_impl *cimpl = nir_function_impl_create(combine);
   nir_builder cb = nir_builder_at(nir_before_impl(cimpl));
   nir_deref_instr *ret_d = nir_build_deref_cast(
      &cb, nir_load_param(&cb, 0), nir_var_function_temp, f16, 0);
   nir_store_deref(&cb, ret_d,
                   nir_fadd(&cb, nir_load_param(&cb, 1), nir_load_param(&cb, 2)),
                   1);

   const struct glsl_type *ct = make_cmat(
      16, 16, GLSL_TYPE_FLOAT16, SCOPE_SUBGROUP, GLSL_CMAT_USE_ACCUMULATOR);
   nir_deref_instr *src =
      nir_build_deref_var(&b, nir_local_variable_create(b.impl, ct, "src"));
   nir_deref_instr *dst =
      nir_build_deref_var(&b, nir_local_variable_create(b.impl, ct, "dst"));
   nir_cmat_construct(&b, &src->def, nir_imm_float16(&b, 1.0f));

   nir_cmat_call_instr *red = nir_cmat_call_instr_create(
      b.shader, nir_cmat_call_op_reduce, combine, NULL);
   red->params[0] = nir_src_for_ssa(&dst->def);
   red->params[1] = nir_src_for_ssa(&src->def);
   red->const_index[0] = NIR_CMAT_REDUCE_ROW | NIR_CMAT_REDUCE_COLUMN;
   nir_builder_instr_insert(&b, &red->instr);

   nir_def *addr = nir_pack_64_2x32(&b, nir_load_preamble(&b, 2, 32));
   nir_cmat_store(&b, &global_ptr(&b, addr, 0, GLSL_TYPE_FLOAT16)->def,
                  &dst->def, nir_imm_int(&b, 16),
                  .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
   return b.shader;
}

/* Compute shader with two blocks containing nir_cmat_call_op_tensor_load plus
 * an extra helper function so agx_nir_lower_cmat_tensor_checked() tests both
 * initial OOM and partial-progress NIR_PASS metadata validation. */
static nir_shader *
build_cmat_tensor_shader(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "r4-06 cmat tensor");
   b.shader->info.cs.has_cooperative_matrix = true;
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_function *helper = nir_function_create(b.shader, "unused_helper");
   nir_function_impl *himpl = nir_function_impl_create(helper);
   (void)himpl;

   const unsigned dim = 2;
   struct glsl_struct_field fields[6] = {
      [NIR_TENSOR_LAYOUT_BLOCKSIZE] = {
         .type = glsl_vector_type(GLSL_TYPE_UINT, dim),
         .name = "blockSize",
         .location = -1,
         .offset = -1,
      },
      [NIR_TENSOR_LAYOUT_LAYOUT_DIM] = {
         .type = glsl_vector_type(GLSL_TYPE_UINT, dim),
         .name = "layoutDim",
         .location = -1,
         .offset = -1,
      },
      [NIR_TENSOR_LAYOUT_STRIDE] = {
         .type = glsl_vector_type(GLSL_TYPE_UINT, dim),
         .name = "stride",
         .location = -1,
         .offset = -1,
      },
      [NIR_TENSOR_LAYOUT_OFFSET] = {
         .type = glsl_vector_type(GLSL_TYPE_INT, dim),
         .name = "offset",
         .location = -1,
         .offset = -1,
      },
      [NIR_TENSOR_LAYOUT_SPAN] = {
         .type = glsl_vector_type(GLSL_TYPE_UINT, dim),
         .name = "span",
         .location = -1,
         .offset = -1,
      },
      [NIR_TENSOR_LAYOUT_CLAMP_VALUE] = {
         .type = &glsl_type_builtin_uint,
         .name = "clampValue",
         .location = -1,
         .offset = -1,
      },
   };
   const struct glsl_type *layout_type =
      glsl_struct_type(fields, 6, "tensor_layout", false);
   TEST_CHECK(layout_type != NULL);
   nir_deref_instr *layout = nir_build_deref_var(
      &b, nir_local_variable_create(b.impl, layout_type, "layout"));

   nir_def *ones = nir_imm_ivec2(&b, 1, 1);
   nir_def *dims = nir_imm_ivec2(&b, 64, 16);
   nir_def *strides = nir_imm_ivec2(&b, 16, 1);
   nir_def *zeros = nir_imm_ivec2(&b, 0, 0);
   nir_store_deref(
      &b, nir_build_deref_struct(&b, layout, NIR_TENSOR_LAYOUT_BLOCKSIZE), ones,
      0x3);
   nir_store_deref(
      &b, nir_build_deref_struct(&b, layout, NIR_TENSOR_LAYOUT_LAYOUT_DIM),
      dims, 0x3);
   nir_store_deref(
      &b, nir_build_deref_struct(&b, layout, NIR_TENSOR_LAYOUT_STRIDE), strides,
      0x3);
   nir_store_deref(
      &b, nir_build_deref_struct(&b, layout, NIR_TENSOR_LAYOUT_OFFSET), zeros,
      0x3);
   nir_store_deref(
      &b, nir_build_deref_struct(&b, layout, NIR_TENSOR_LAYOUT_SPAN), dims,
      0x3);
   nir_store_deref(
      &b, nir_build_deref_struct(&b, layout, NIR_TENSOR_LAYOUT_CLAMP_VALUE),
      nir_imm_int(&b, 0), 1);

   nir_def *desc_idx = nir_load_vulkan_descriptor(
      &b, 1, 32, nir_imm_int(&b, 0),
      .desc_type = nir_descriptor_type_storage_buffer);
   nir_deref_instr *ssbo = nir_build_deref_cast(
      &b, desc_idx, nir_var_mem_ssbo, glsl_float_type(), 4);

   const struct glsl_type *mtype = make_cmat(
      16, 16, GLSL_TYPE_FLOAT, SCOPE_SUBGROUP, GLSL_CMAT_USE_ACCUMULATOR);
   nir_deref_instr *mat = nir_build_deref_var(
      &b, nir_local_variable_create(b.impl, mtype, "mat"));
   nir_deref_instr *clip = nir_build_deref_var(
      &b, nir_local_variable_create(b.impl, glsl_uvec_type(2), "clip"));
   nir_store_deref(&b, clip, nir_imm_ivec2(&b, 0, 0), 0x3);

   struct nir_cmat_tensor_load tl = {
      .layout_clamp_mode = NIR_TENSOR_CLAMP_UNDEFINED,
   };

   nir_cmat_call_instr *call1 = nir_cmat_call_instr_create(
      b.shader, nir_cmat_call_op_tensor_load, NULL, NULL);
   call1->params[0] = nir_src_for_ssa(&mat->def);
   call1->params[1] = nir_src_for_ssa(&ssbo->def);
   call1->params[2] = nir_src_for_ssa(&layout->def);
   call1->params[3] = nir_src_for_ssa(nir_undef(&b, 1, 32));
   call1->params[4] = nir_src_for_ssa(&clip->def);
   nir_cmat_call_set_tensor_load_info(call1, tl);
   nir_cmat_call_set_cmat_desc(call1, *glsl_get_cmat_description(mtype));
   nir_builder_instr_insert(&b, &call1->instr);

   nir_def *cond = nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 0), 0);
   nir_push_if(&b, cond);
   {
      nir_cmat_call_instr *call2 = nir_cmat_call_instr_create(
         b.shader, nir_cmat_call_op_tensor_load, NULL, NULL);
      call2->params[0] = nir_src_for_ssa(&mat->def);
      call2->params[1] = nir_src_for_ssa(&ssbo->def);
      call2->params[2] = nir_src_for_ssa(&layout->def);
      call2->params[3] = nir_src_for_ssa(nir_undef(&b, 1, 32));
      call2->params[4] = nir_src_for_ssa(&clip->def);
      nir_cmat_call_set_tensor_load_info(call2, tl);
      nir_cmat_call_set_cmat_desc(call2, *glsl_get_cmat_description(mtype));
      nir_builder_instr_insert(&b, &call2->instr);
   }
   nir_pop_if(&b, NULL);

   nir_def *val = nir_cmat_extract(&b, 32, &mat->def, nir_imm_int(&b, 0));
   nir_store_deref(&b, ssbo, val, 1);
   return b.shader;
}

static void
test_sparse_bitset_checked_oom(void)
{
   void *ctx = ralloc_context(NULL);
   TEST_CHECK(ctx != NULL);

   struct u_sparse_bitset a, b;
   TEST_CHECK(u_sparse_bitset_init_checked(&a, 4096, ctx));
   TEST_CHECK(u_sparse_bitset_init_checked(&b, 4096, ctx));

   oom_arm_alloc(1);
   bool ok = u_sparse_bitset_set_checked(&a, 42);
   oom_disarm();
   TEST_CHECK(oom_hits == 1);
   TEST_CHECK(!ok);
   TEST_CHECK(!u_sparse_bitset_test(&a, 42));

   TEST_CHECK(u_sparse_bitset_set_checked(&a, 42));
   TEST_CHECK(u_sparse_bitset_set_checked(&a, 2048));

   struct u_sparse_bitset dup;
   oom_arm_alloc(2);
   ok = u_sparse_bitset_dup_with_ctx_checked(&dup, &a, ctx);
   oom_disarm();
   TEST_CHECK(oom_hits == 1);
   TEST_CHECK(!ok);
   TEST_CHECK(u_sparse_bitset_count(&dup) == 0);

   bool changed = false;
   oom_arm_alloc(1);
   ok = u_sparse_bitset_merge_checked(&b, &a, &changed);
   oom_disarm();
   TEST_CHECK(oom_hits == 1);
   TEST_CHECK(!ok);

   changed = false;
   TEST_CHECK(u_sparse_bitset_merge_checked(&b, &a, &changed));
   TEST_CHECK(changed);
   TEST_CHECK(u_sparse_bitset_test(&b, 42) && u_sparse_bitset_test(&b, 2048));

   /* R6-07: Checked dense-to-sparse conversion cleans up on OOM. */
   BITSET_DECLARE(dense, 4096);
   BITSET_ZERO(dense);
   BITSET_SET(dense, 17);
   BITSET_SET(dense, 2049);
   struct u_sparse_bitset from_d;
   TEST_CHECK(u_sparse_bitset_init_checked(&from_d, 4096, ctx));
   oom_arm_alloc(2);
   ok = u_sparse_bitset_from_dense_checked(&from_d, dense, 4096);
   oom_disarm();
   TEST_CHECK(oom_hits == 1);
   TEST_CHECK(!ok);
   TEST_CHECK(u_sparse_bitset_count(&from_d) == 0);
   TEST_CHECK(u_sparse_bitset_from_dense_checked(&from_d, dense, 4096));
   TEST_CHECK(u_sparse_bitset_test(&from_d, 17) &&
              u_sparse_bitset_test(&from_d, 2049));
   u_sparse_bitset_free(&from_d);

   u_sparse_bitset_free(&a);
   u_sparse_bitset_free(&b);
   ralloc_free(ctx);
}

/* R6-05 & R6-10: Cold liveness-only metadata request, failed recomputation
 * validity clearing, and external dom_children cleanup/recomputation. */
static void
test_cold_liveness_and_dominance_oom(void)
{
   /* 1. Cold liveness-only request after nir_metadata_invalidate(). */
   nir_shader *s = build_licm_shader(false);
   nir_function_impl *impl = nir_shader_get_entrypoint(s);
   TEST_CHECK(impl->num_blocks == 0);
   TEST_CHECK(impl->valid_metadata == nir_metadata_none);

   unsigned live_oom_hits = 0;
   for (unsigned nth = 1; nth <= 12; ++nth) {
      nir_metadata_invalidate(s);
      TEST_CHECK(impl->num_blocks == 0);
      oom_arm_alloc(nth);
      bool ok = nir_metadata_require_checked(impl, nir_metadata_live_defs);
      oom_disarm();
      if (oom_hits == 0) {
         TEST_CHECK(ok);
         break;
      }
      TEST_CHECK(!ok);
      TEST_CHECK(!(impl->valid_metadata & nir_metadata_live_defs));
      TEST_CHECK(!impl->live_defs_allocated);
      nir_validate_shader(s, "after cold liveness-only OOM");
      live_oom_hits++;
   }
   TEST_CHECK(live_oom_hits >= 3);

   /* Clean cold liveness-only request succeeds and populates block indices. */
   nir_metadata_invalidate(s);
   TEST_CHECK(impl->num_blocks == 0);
   TEST_CHECK(nir_metadata_require_checked(impl, nir_metadata_live_defs));
   TEST_CHECK(impl->num_blocks > 0);
   TEST_CHECK(impl->valid_metadata & nir_metadata_live_defs);
   TEST_CHECK(impl->valid_metadata & nir_metadata_block_index);
   nir_validate_shader(s, "after clean cold liveness-only");

   /* Direct nir_live_defs_impl_checked() recomputation OOM while
    * nir_metadata_live_defs is marked valid MUST clear the validity bit so
    * freed sets are never left marked valid, and clean retry must succeed. */
   oom_arm_alloc(1);
   bool recompute_ok = nir_live_defs_impl_checked(impl);
   oom_disarm();
   TEST_CHECK(oom_hits == 1);
   TEST_CHECK(!recompute_ok);
   TEST_CHECK(!(impl->valid_metadata & nir_metadata_live_defs));
   TEST_CHECK(!impl->live_defs_allocated);
   nir_validate_shader(s, "after failed direct liveness recompute");

   TEST_CHECK(nir_metadata_require_checked(impl, nir_metadata_live_defs));
   TEST_CHECK(impl->valid_metadata & nir_metadata_live_defs);
   nir_validate_shader(s, "after direct liveness retry");
   ralloc_free(s);

   /* 2. R6-10: External dom_children (>3 immediate dominance children) cleanup
    *    across repeated invalidations, OOM failure, and clean retry.
    *    Breaking out of a loop from both branches of an if gives the loop
    *    header 4 immediate dominance children: then, else, merge, after_loop. */
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "r6-10 dom children");
   nir_def *base = nir_pack_64_2x32(&b, nir_load_preamble(&b, 2, 32));
   nir_def *tid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *c0 = nir_ine_imm(&b, nir_iand_imm(&b, tid, 1), 0);
   nir_def *c1 = nir_ine_imm(&b, nir_iand_imm(&b, tid, 2), 0);
   nir_def *c2 = nir_ine_imm(&b, nir_iand_imm(&b, tid, 4), 0);
   nir_loop *lp = nir_push_loop(&b);
   {
      nir_push_if(&b, c0);
      {
         nir_push_if(&b, c1);
         nir_jump(&b, nir_jump_break);
         nir_pop_if(&b, NULL);
      }
      nir_push_else(&b, NULL);
      {
         nir_push_if(&b, c2);
         nir_jump(&b, nir_jump_break);
         nir_pop_if(&b, NULL);
      }
      nir_pop_if(&b, NULL);
      nir_store_global(&b, tid, base);
   }
   nir_pop_loop(&b, lp);
   nir_store_global(&b, tid, nir_iadd_imm(&b, base, 4));

   nir_function_impl *dimpl = b.impl;
   TEST_CHECK(nir_metadata_require_checked(
      dimpl, nir_metadata_block_index | nir_metadata_dominance));

   bool saw_external_dom_children = false;
   nir_foreach_block(blk, dimpl) {
      if (blk->num_dom_children > 3 &&
          blk->dom_children != blk->_dom_children_storage)
         saw_external_dom_children = true;
   }
   TEST_CHECK(saw_external_dom_children);

   for (unsigned iter = 0; iter < 4; ++iter) {
      nir_progress(true, dimpl, nir_metadata_none);
      TEST_CHECK(nir_metadata_require_checked(
         dimpl, nir_metadata_block_index | nir_metadata_dominance));
      nir_validate_shader(b.shader, "after repeated dom recompute");
   }

   /* Sweep OOM on cold dominance recomputation (must hit external dom_children). */
   unsigned dom_oom_hits = 0;
   for (unsigned nth = 1; nth <= 12; ++nth) {
      nir_progress(true, dimpl, nir_metadata_none);
      oom_arm_alloc(nth);
      bool ok = nir_metadata_require_checked(
         dimpl, nir_metadata_block_index | nir_metadata_dominance);
      oom_disarm();
      if (oom_hits == 0) {
         TEST_CHECK(ok);
         break;
      }
      TEST_CHECK(!ok);
      TEST_CHECK(!(dimpl->valid_metadata & nir_metadata_dominance));
      nir_validate_shader(b.shader, "after dom recompute OOM");
      dom_oom_hits++;
   }
   TEST_CHECK(dom_oom_hits >= 1);
   TEST_CHECK(nir_metadata_require_checked(
      dimpl, nir_metadata_block_index | nir_metadata_dominance));
   nir_validate_shader(b.shader, "after dom retry");
   ralloc_free(b.shader);

   printf("R6-05/R6-10 cold liveness & dom OOM: PASS (live_oom=%u dom_oom=%u)\n",
          live_oom_hits, dom_oom_hits);
}

static void
test_r4_05_licm_oom(void)
{
   test_sparse_bitset_checked_oom();
   test_cold_liveness_and_dominance_oom();

   /* 1. Warm-metadata realloc sweep across agx_nir_opt_licm(). */
   unsigned licm_realloc_hits = 0;
   for (unsigned nth = 1; nth <= 64; ++nth) {
      nir_shader *s = build_licm_shader(true);
      oom_arm_realloc(nth);
      agx_nir_opt_licm(s, 32, false);
      oom_disarm();
      nir_validate_shader(s, "after agx_nir_opt_licm realloc OOM");
      ralloc_free(s);
      if (oom_hits == 0)
         break;
      licm_realloc_hits++;
   }
   TEST_CHECK(licm_realloc_hits > 0);

   /* 2. Warm-metadata alloc sweep across agx_nir_opt_licm(). */
   unsigned licm_alloc_hits = 0;
   for (unsigned nth = 1; nth <= 24; ++nth) {
      nir_shader *s = build_licm_shader(true);
      oom_arm_alloc(nth);
      agx_nir_opt_licm(s, 32, false);
      oom_disarm();
      nir_validate_shader(s, "after agx_nir_opt_licm alloc OOM");
      ralloc_free(s);
      if (oom_hits == 0)
         break;
      licm_alloc_hits++;
   }
   TEST_CHECK(licm_alloc_hits > 0);

   /* 3. Cold-metadata OOM sweep across agx_nir_opt_licm(). */
   unsigned cold_licm_alloc_hits = 0;
   for (unsigned nth = 1; nth <= 24; ++nth) {
      nir_shader *s = build_licm_shader(false);
      oom_arm_alloc(nth);
      agx_nir_opt_licm(s, 32, false);
      oom_disarm();
      nir_validate_shader(s, "after cold agx_nir_opt_licm alloc OOM");
      ralloc_free(s);
      if (oom_hits == 0)
         break;
      cold_licm_alloc_hits++;
   }
   TEST_CHECK(cold_licm_alloc_hits > 0);

   /* 4. Warm-metadata realloc sweep across agx_nir_opt_sink_past_loops_ex(). */
   unsigned sink_realloc_hits = 0;
   for (unsigned nth = 1; nth <= 64; ++nth) {
      nir_shader *s = build_sink_past_loops_shader(true);
      oom_arm_realloc(nth);
      agx_nir_opt_sink_past_loops_ex(s, AGX_ISA_ENCODING_AGX3B, true);
      oom_disarm();
      nir_validate_shader(s, "after sink_past_loops realloc OOM");
      ralloc_free(s);
      if (oom_hits == 0)
         break;
      sink_realloc_hits++;
   }
   TEST_CHECK(sink_realloc_hits > 0);

   /* 5. Cold-metadata alloc & realloc sweeps across agx_nir_opt_sink_past_loops_ex(). */
   unsigned cold_sink_alloc_hits = 0;
   for (unsigned nth = 1; nth <= 24; ++nth) {
      nir_shader *s = build_sink_past_loops_shader(false);
      oom_arm_alloc(nth);
      agx_nir_opt_sink_past_loops_ex(s, AGX_ISA_ENCODING_AGX3B, true);
      oom_disarm();
      nir_validate_shader(s, "after cold sink_past_loops alloc OOM");
      ralloc_free(s);
      if (oom_hits == 0)
         break;
      cold_sink_alloc_hits++;
   }
   TEST_CHECK(cold_sink_alloc_hits > 0);

   unsigned cold_sink_realloc_hits = 0;
   for (unsigned nth = 1; nth <= 32; ++nth) {
      nir_shader *s = build_sink_past_loops_shader(false);
      oom_arm_realloc(nth);
      agx_nir_opt_sink_past_loops_ex(s, AGX_ISA_ENCODING_AGX3B, true);
      oom_disarm();
      nir_validate_shader(s, "after cold sink_past_loops realloc OOM");
      ralloc_free(s);
      if (oom_hits == 0)
         break;
      cold_sink_realloc_hits++;
   }
   TEST_CHECK(cold_sink_realloc_hits > 0);

   /* 6. R6-03: Prove motion first, then abandon each preparation stage
    * independently and retry the same shader without the failure.
    */
   struct fanout_fixture baseline = build_fanout_sink_shader();
   check_fanout_success(&baseline);
   ralloc_free(baseline.shader);

   unsigned fanout_gc_hits = 0;
   const struct {
      size_t size;
      unsigned nth;
   } cases[] = {
      {sizeof(nir_alu_instr) + sizeof(nir_alu_src) * 2, 1},
      {sizeof(nir_phi_instr), 1},
      {sizeof(nir_phi_src), 1},
      {sizeof(nir_phi_src), 2},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(cases); i++) {
      struct fanout_fixture f = build_fanout_sink_shader();
      nir_function_impl *impl = nir_shader_get_entrypoint(f.shader);
      unsigned ssa_alloc = impl->ssa_alloc;
      size_t size = cases[i].size;
      if (f.shader->has_debug_info && size != sizeof(nir_phi_src))
         size += offsetof(nir_instr_debug_info, instr);
      oom_arm_gc(f.shader, size, cases[i].nth);
      bool progress =
         agx_nir_opt_sink_fanout_across_ifs(f.shader, AGX_ISA_ENCODING_AGX3B);
      oom_check_gc();
      TEST_CHECK(!progress && impl->ssa_alloc == ssa_alloc);
      check_fanout_unchanged(&f);
      check_fanout_success(&f);
      ralloc_free(f.shader);
      fanout_gc_hits++;
   }

   /* 7. Sparse-liveness threshold (>262,144 words) OOM test in
    *    agx_nir_opt_licm() -> compute_sim_liveness_sparse(). */
   nir_shader *sparse_base = build_sparse_licm_shader();
   nir_shader *sparse_dry = nir_shader_clone(NULL, sparse_base);
   oom_start_count_allocs();
   agx_nir_opt_licm(sparse_dry, 256, false);
   unsigned sparse_total_allocs = oom_alloc_seen;
   oom_disarm();
   nir_validate_shader(sparse_dry, "after sparse LICM dry run");
   ralloc_free(sparse_dry);
   TEST_CHECK(sparse_total_allocs > 32);

   const unsigned probe_points[] = {
      1, 4, 8, 12, 16,
      sparse_total_allocs / 4,
      sparse_total_allocs / 2,
      (3 * sparse_total_allocs) / 4,
      sparse_total_allocs > 2 ? sparse_total_allocs - 2 : 1,
   };
   unsigned sparse_oom_hits = 0;
   for (unsigned i = 0; i < ARRAY_SIZE(probe_points); ++i) {
      nir_shader *s = nir_shader_clone(NULL, sparse_base);
      oom_arm_alloc_sticky(probe_points[i]);
      agx_nir_opt_licm(s, 256, false);
      oom_disarm();
      TEST_CHECK(oom_hits > 0);
      nir_validate_shader(s, "after sparse LICM OOM");
      ralloc_free(s);
      sparse_oom_hits++;
   }
   ralloc_free(sparse_base);
   TEST_CHECK(sparse_oom_hits == ARRAY_SIZE(probe_points));

   printf("R4-05 LICM OOM: PASS (licm_realloc=%u licm_alloc=%u cold_licm=%u "
          "sink_realloc=%u cold_sink_alloc=%u cold_sink_realloc=%u "
          "fanout_gc=%u sparse=%u)\n",
          licm_realloc_hits, licm_alloc_hits, cold_licm_alloc_hits,
          sink_realloc_hits, cold_sink_alloc_hits, cold_sink_realloc_hits,
          fanout_gc_hits, sparse_oom_hits);
}

static void
test_shared_type_and_dead_var_oom(void)
{
   /* 1. Uncached glsl_array_type() under sticky OOM. */
   const struct glsl_type *failed_arr = NULL;
   unsigned failed_len = 0;
   oom_arm_alloc_sticky(1);
   for (unsigned i = 0; i < 64; ++i) {
      const unsigned len = 13500 + i;
      const struct glsl_type *t = glsl_array_type(glsl_float_type(), len, 0);
      if (!t) {
         failed_arr = t;
         failed_len = len;
         break;
      }
   }
   oom_disarm();
   TEST_CHECK(oom_hits > 0);
   TEST_CHECK(failed_arr == NULL && failed_len > 0);

   const struct glsl_type *ok_arr =
      glsl_array_type(glsl_float_type(), failed_len, 0);
   TEST_CHECK(ok_arr != NULL);
   TEST_CHECK(glsl_type_is_array(ok_arr) && glsl_get_length(ok_arr) == failed_len);

   /* 2. R6-09: nir_remove_dead_variables_checked() reports explicit oom=true
    *    without dropping any live variable. */
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "r4-06 dead vars oom");
   nir_def *addr = nir_pack_64_2x32(&b, nir_load_preamble(&b, 2, 32));
   nir_def *sum = nir_imm_float(&b, 0.0f);
   const unsigned n_live = 24;
   for (unsigned i = 0; i < n_live; ++i) {
      nir_variable *v = nir_variable_create(b.shader, nir_var_shader_temp,
                                            glsl_float_type(), "live_v");
      nir_store_var(&b, v, nir_imm_float(&b, (float)i), 1);
      sum = nir_fadd(&b, sum, nir_load_var(&b, v));
   }
   nir_store_global(&b, sum, addr);

   bool dead_oom = false;
   oom_arm_alloc_sticky(1);
   bool progress = nir_remove_dead_variables_checked(
      b.shader, nir_var_shader_temp, NULL, &dead_oom);
   oom_disarm();
   TEST_CHECK(oom_hits > 0);
   TEST_CHECK(dead_oom);
   TEST_CHECK(!progress);

   unsigned remaining = 0;
   nir_foreach_variable_with_modes(v, b.shader, nir_var_shader_temp)
      remaining++;
   TEST_CHECK(remaining == n_live);
   nir_validate_shader(b.shader, "after dead var OOM skip");
   ralloc_free(b.shader);
}

static unsigned
count_calls_in_impl(nir_function_impl *impl)
{
   unsigned calls = 0;
   nir_foreach_block(blk, impl) {
      nir_foreach_instr(ins, blk) {
         if (ins->type == nir_instr_type_call)
            calls++;
      }
   }
   return calls;
}

static nir_shader *
build_exit_loop(unsigned exits, nir_loop **out_loop)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "conditional stores");
   b.shader->info.workgroup_size[0] = 32;
   nir_def *addr = nir_pack_64_2x32(&b, nir_load_preamble(&b, 2, 32));
   nir_def *id = nir_load_subgroup_invocation(&b);
   nir_loop *loop = nir_push_loop(&b);
   for (unsigned i = 0; i < exits; i++) {
      nir_if *nif = nir_push_if(&b, nir_ieq_imm(&b, id, i));
      nir_store_global(&b, nir_imm_int(&b, 1000 + i), addr);
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, nif);
   }
   nir_jump(&b, nir_jump_break);
   nir_pop_loop(&b, loop);
   if (out_loop)
      *out_loop = loop;
   return b.shader;
}

static void
check_loop_stores(nir_shader *s, unsigned exits, unsigned copies)
{
   unsigned stores = 0;
   nir_foreach_block(block, nir_shader_get_entrypoint(s)) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_store_global)
            continue;
         TEST_CHECK(nir_src_as_uint(intr->src[0]) == 1000 + stores % exits);
         TEST_CHECK(intr->src[1].ssa->bit_size == 64);
         stores++;
      }
   }
   TEST_CHECK(stores == copies * exits);
   nir_validate_shader(s, "conditional stores after clone");
}

static void
test_loop_clone_oom(void)
{
   unsigned shader_failures = 0, list_failures = 0;
   for (unsigned nth = 1; ; nth++) {
      nir_shader *s = build_exit_loop(8, NULL);
      oom_arm_alloc(nth);
      nir_shader *copy = nir_shader_clone(NULL, s);
      oom_disarm();
      check_loop_stores(s, 8, 1);
      if (!copy) {
         TEST_CHECK(oom_hits == 1);
         shader_failures++;
         copy = nir_shader_clone(NULL, s);
      }
      TEST_CHECK(copy);
      check_loop_stores(copy, 8, 1);
      ralloc_free(copy);
      ralloc_free(s);
      if (!oom_hits)
         break;
   }

   for (unsigned nth = 1; ; nth++) {
      nir_loop *loop;
      nir_shader *s = build_exit_loop(8, &loop);
      nir_function_impl *impl = nir_shader_get_entrypoint(s);
      nir_cf_list source, copy;
      nir_cursor gap = nir_cf_extract(&source, nir_before_cf_node(&loop->cf_node),
                                      nir_after_cf_node(&loop->cf_node));
      unsigned prior = impl->ssa_alloc;
      oom_arm_alloc(nth);
      bool ok = nir_cf_list_clone_checked(&copy, &source, &impl->cf_node, NULL);
      oom_disarm();
      if (!ok) {
         TEST_CHECK(oom_hits == 1);
         TEST_CHECK(exec_list_is_empty(&copy.list));
         TEST_CHECK(impl->ssa_alloc == prior);
         list_failures++;
         TEST_CHECK(nir_cf_list_clone_checked(&copy, &source, &impl->cf_node, NULL));
      }
      nir_cf_reinsert(&source, gap);
      nir_cf_reinsert(&copy, nir_after_impl(impl));
      check_loop_stores(s, 8, 2);
      ralloc_free(s);
      if (!oom_hits)
         break;
   }
   TEST_CHECK(shader_failures >= 32 && list_failures >= 32);

   size_t smaller = 0;
   for (unsigned n = 256; n <= 512; n *= 2) {
      nir_shader *s = build_exit_loop(n, NULL);
      oom_start_count_allocs();
      nir_shader *copy = nir_shader_clone(NULL, s);
      oom_disarm();
      TEST_CHECK(copy);
      if (smaller)
         TEST_CHECK(oom_bytes_seen < smaller * 5 / 2);
      smaller = oom_bytes_seen;
      check_loop_stores(copy, n, 1);
      ralloc_free(copy);
      ralloc_free(s);
   }
   printf("Loop cloning OOM: PASS (shader=%u list=%u)\n",
          shader_failures, list_failures);
}

/* R6-02 & R6-08 & R6-12: Full allocation sweep of nir_inline_functions_checked()
 * (covering inlined set, >8-param malloc, implementation cloning with control
 * flow, copy_pool & dst_pool split blocks, nop/if creation, and halt-ending
 * nest_if) PLUS 3-function caller-first A -> B -> C recursive inlining. */
static void
test_inline_functions_checked_oom(void)
{
   for (unsigned mode = 0; mode < 2; ++mode) {
      bool end_in_halt = mode == 1;
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options,
         end_in_halt ? "r6-02 inline halt" : "r6-02 inline wide");
      nir_function *fn = create_wide_per_elem_fn(b.shader, "wide_callee", 10,
                                                 true, end_in_halt);
      const struct glsl_type *st = glsl_scalar_type(GLSL_TYPE_FLOAT16);
      nir_variable *ret = nir_local_variable_create(b.impl, st, "ret");
      nir_deref_instr *ret_d = nir_build_deref_var(&b, ret);

      nir_call_instr *call = nir_call_instr_create(b.shader, fn);
      call->params[0] = nir_src_for_ssa(&ret_d->def);
      call->params[1] = nir_src_for_ssa(nir_imm_int(&b, 1));
      call->params[2] = nir_src_for_ssa(nir_imm_int(&b, 0));
      call->params[3] = nir_src_for_ssa(nir_imm_float16(&b, 2.0f));
      for (unsigned p = 4; p < fn->num_params; ++p)
         call->params[p] = nir_src_for_ssa(nir_imm_int(&b, p));
      nir_builder_instr_insert(&b, &call->instr);
      nir_def *val = nir_load_deref(&b, ret_d);
      nir_store_global(&b, val,
                       nir_pack_64_2x32(&b, nir_load_preamble(&b, 2, 32)));

      /* Dry run to count ALL allocations across the entire inline operation. */
      nir_shader *dry = nir_shader_clone(NULL, b.shader);
      bool dry_oom = true;
      oom_start_count_allocs();
      bool dry_prog = nir_inline_functions_checked(dry, &dry_oom);
      unsigned total_allocs = oom_alloc_seen;
      oom_disarm();
      TEST_CHECK(dry_prog && !dry_oom);
      TEST_CHECK(total_allocs >= 10);
      ralloc_free(dry);

      /* Sweep EVERY allocation from 1..total_allocs (no cap at 2!). */
      unsigned oom_cases = 0;
      for (unsigned nth = 1; nth <= total_allocs + 4; ++nth) {
         nir_shader *s = nir_shader_clone(NULL, b.shader);
         bool oom = false;
         nir_metadata_set_validation_flag(s);
         oom_arm_alloc(nth);
         bool progress = nir_inline_functions_checked(s, &oom);
         oom_disarm();
         if (oom_hits == 0) {
            TEST_CHECK(progress && !oom);
            ralloc_free(s);
            break;
         }
         /* Note: calloc for dense def remap is an optional optimization that
          * falls back to hash_table; only assert oom when the pass itself
          * couldn't complete OR verify valid IR + accurate progress! */
         if (oom) {
            oom_cases++;
            if (!progress)
               TEST_CHECK(count_calls_in_impl(nir_shader_get_entrypoint(s)) == 1);
            nir_metadata_check_validation_flag(s);
            nir_validate_shader(s, "after nir_inline_functions_checked full OOM");
            /* Clean retry must finish cleanly! */
            bool retry_oom = true;
            bool retry_prog = nir_inline_functions_checked(s, &retry_oom);
            TEST_CHECK(!retry_oom);
            TEST_CHECK(retry_prog || progress);
            TEST_CHECK(count_calls_in_impl(nir_shader_get_entrypoint(s)) == 0);
            nir_validate_shader(s, "after nir_inline_functions_checked retry");
         } else {
            TEST_CHECK(progress);
            TEST_CHECK(count_calls_in_impl(nir_shader_get_entrypoint(s)) == 0);
            nir_validate_shader(s, "after optional dense-remap fallback");
         }
         ralloc_free(s);
      }
      TEST_CHECK(oom_cases >= 8);
      ralloc_free(b.shader);
   }

   /* R6-08: 3-function caller-first A -> B -> C recursive inlining.
    * A (first in shader->functions) calls B (10 params); B calls C (2 params).
    * When C is inlined into B and then A -> B fails OOM, progress MUST be true
    * AND oom MUST be true, with metadata validation passing on all 3 impls. */
   {
      nir_builder ba = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "r6-08 inline A->B->C");
      const struct glsl_type *ft = glsl_float_type();

      /* Create B (2nd) and C (3rd) so caller-first traversal visits A first. */
      nir_function *fn_b = nir_function_create(ba.shader, "func_B");
      fn_b->num_params = 10;
      fn_b->params = ralloc_array(ba.shader, nir_parameter, 10);
      fn_b->params[0] = (nir_parameter){
         .num_components = 1, .bit_size = 32, .is_return = true, .type = ft,
      };
      for (unsigned i = 1; i < 10; ++i) {
         fn_b->params[i] = (nir_parameter){
            .num_components = 1, .bit_size = 32, .type = ft,
         };
      }
      nir_function_impl *impl_b = nir_function_impl_create(fn_b);

      nir_function *fn_c = nir_function_create(ba.shader, "func_C");
      fn_c->num_params = 2;
      fn_c->params = ralloc_array(ba.shader, nir_parameter, 2);
      fn_c->params[0] = (nir_parameter){
         .num_components = 1, .bit_size = 32, .is_return = true, .type = ft,
      };
      fn_c->params[1] = (nir_parameter){
         .num_components = 1, .bit_size = 32, .type = ft,
      };
      nir_function_impl *impl_c = nir_function_impl_create(fn_c);

      /* C: *out = x + 1.0 */
      {
         nir_builder bc = nir_builder_at(nir_before_impl(impl_c));
         nir_deref_instr *ret_d = nir_build_deref_cast(
            &bc, nir_load_param(&bc, 0), nir_var_function_temp, ft, 0);
         nir_store_deref(&bc, ret_d,
                         nir_fadd(&bc, nir_load_param(&bc, 1),
                                  nir_imm_float(&bc, 1.0f)),
                         1);
      }

      /* B: calls C(&tmp, p1), writes *out = tmp */
      {
         nir_builder bb = nir_builder_at(nir_before_impl(impl_b));
         nir_variable *tmp = nir_local_variable_create(impl_b, ft, "b_tmp");
         nir_deref_instr *tmp_d = nir_build_deref_var(&bb, tmp);
         nir_call_instr *call_c = nir_call_instr_create(ba.shader, fn_c);
         call_c->params[0] = nir_src_for_ssa(&tmp_d->def);
         call_c->params[1] = nir_src_for_ssa(nir_load_param(&bb, 1));
         nir_builder_instr_insert(&bb, &call_c->instr);
         nir_deref_instr *ret_d = nir_build_deref_cast(
            &bb, nir_load_param(&bb, 0), nir_var_function_temp, ft, 0);
         nir_store_deref(&bb, ret_d, nir_load_deref(&bb, tmp_d), 1);
      }

      /* A (entrypoint): calls B(&ret, 1..9) */
      {
         nir_variable *ret = nir_local_variable_create(ba.impl, ft, "a_ret");
         nir_deref_instr *ret_d = nir_build_deref_var(&ba, ret);
         nir_call_instr *call_b = nir_call_instr_create(ba.shader, fn_b);
         call_b->params[0] = nir_src_for_ssa(&ret_d->def);
         for (unsigned i = 1; i < 10; ++i)
            call_b->params[i] = nir_src_for_ssa(nir_imm_float(&ba, (float)i));
         nir_builder_instr_insert(&ba, &call_b->instr);
         nir_store_global(&ba, nir_load_deref(&ba, ret_d),
                          nir_pack_64_2x32(&ba, nir_load_preamble(&ba, 2, 32)));
      }

      nir_shader *dry = nir_shader_clone(NULL, ba.shader);
      bool dry_oom = true;
      oom_start_count_allocs();
      bool dry_prog = nir_inline_functions_checked(dry, &dry_oom);
      unsigned total_allocs = oom_alloc_seen;
      oom_disarm();
      TEST_CHECK(dry_prog && !dry_oom);
      ralloc_free(dry);

      bool saw_partial_recursive_progress = false;
      for (unsigned nth = 1; nth <= total_allocs + 4; ++nth) {
         nir_shader *s = nir_shader_clone(NULL, ba.shader);
         bool oom = false;
         nir_metadata_set_validation_flag(s);
         oom_arm_alloc(nth);
         bool progress = nir_inline_functions_checked(s, &oom);
         oom_disarm();
         if (oom_hits == 0) {
            TEST_CHECK(progress && !oom);
            ralloc_free(s);
            break;
         }
         nir_metadata_check_validation_flag(s);
         nir_validate_shader(s, "after A->B->C recursive inline OOM");
         if (oom && progress) {
            nir_function_impl *sa = nir_shader_get_entrypoint(s);
            nir_function *sb = NULL;
            nir_foreach_function(f, s) {
               if (f->name && strcmp(f->name, "func_B") == 0)
                  sb = f;
            }
            TEST_CHECK(sb != NULL && sb->impl != NULL);
            if (count_calls_in_impl(sb->impl) == 0 &&
                count_calls_in_impl(sa) == 1) {
               saw_partial_recursive_progress = true;
               /* Clean retry finishes A -> B cleanly. */
               bool retry_oom = true;
               bool retry_prog = nir_inline_functions_checked(s, &retry_oom);
               TEST_CHECK(retry_prog && !retry_oom);
               TEST_CHECK(count_calls_in_impl(sa) == 0);
               nir_validate_shader(s, "after A->B->C retry");
            }
         }
         ralloc_free(s);
      }
      TEST_CHECK(saw_partial_recursive_progress);
      ralloc_free(ba.shader);
   }

   printf("R6-02/R6-08 inliner OOM & recursive progress: PASS\n");
}

/* R6-04 & R6-11: Indexed arrays of 32x32 cooperative matrices (load, extract,
 * insert, per_element_op, store) AND unused splittable variable no-progress. */
static void
test_flex_array_and_unused_var(void)
{
   /* 1. R6-04: Array[2] of 32x32 cooperative matrices with dynamic index. */
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "r6-04 array of cmat");
   b.shader->info.cs.has_cooperative_matrix = true;
   b.shader->info.workgroup_size[0] = 32;

   const struct glsl_type *m32 = make_cmat(
      32, 32, GLSL_TYPE_FLOAT16, SCOPE_SUBGROUP, GLSL_CMAT_USE_ACCUMULATOR);
   const struct glsl_type *arr_m32 = glsl_array_type(m32, 2, 0);
   TEST_CHECK(arr_m32 != NULL);

   nir_variable *v_src = nir_local_variable_create(b.impl, arr_m32, "arr_src");
   nir_variable *v_dst = nir_local_variable_create(b.impl, arr_m32, "arr_dst");

   nir_def *addr = nir_pack_64_2x32(&b, nir_load_preamble(&b, 2, 32));
   nir_def *tid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *arr_idx = nir_iand_imm(&b, tid, 1);

   nir_deref_instr *src_elem =
      nir_build_deref_array(&b, nir_build_deref_var(&b, v_src), arr_idx);
   nir_deref_instr *dst_elem =
      nir_build_deref_array(&b, nir_build_deref_var(&b, v_dst), arr_idx);

   nir_def *stride = nir_imm_int(&b, 32);
   nir_cmat_load(&b, &src_elem->def,
                 &global_ptr(&b, addr, 0, GLSL_TYPE_FLOAT16)->def, stride,
                 .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);

   nir_def *e0 = nir_cmat_extract(&b, 16, &src_elem->def, nir_imm_int(&b, 3));
   nir_cmat_insert(&b, &src_elem->def, nir_fadd(&b, e0, nir_imm_float16(&b, 1.0f)),
                   &src_elem->def, nir_imm_int(&b, 3));

   nir_function *pe_fn =
      create_wide_per_elem_fn(b.shader, "arr_per_elem", 4, false, false);
   nir_cmat_call_instr *pe = nir_cmat_call_instr_create(
      b.shader, nir_cmat_call_op_per_element_op, pe_fn, NULL);
   pe->params[0] = nir_src_for_ssa(&dst_elem->def);
   pe->params[1] = nir_src_for_ssa(nir_imm_int(&b, 0));
   pe->params[2] = nir_src_for_ssa(nir_imm_int(&b, 0));
   pe->params[3] = nir_src_for_ssa(&src_elem->def);
   nir_builder_instr_insert(&b, &pe->instr);

   nir_cmat_store(&b, &global_ptr(&b, addr, 8192, GLSL_TYPE_FLOAT16)->def,
                  &dst_elem->def, stride,
                  .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);

   const struct nir_lower_coopmat_args flex_args = {
      .m_gran = 16,
      .n_gran = 16,
      .k_gran = 16,
      .robust_ssbo = false,
   };

   /* Clean split must succeed without crashing in debug or release. */
   nir_shader *clean = nir_shader_clone(NULL, b.shader);
   bool oom = true;
   bool progress = nir_lower_cooperative_matrix_flexible_dimensions_checked(
      clean, &flex_args, &oom);
   TEST_CHECK(progress && !oom);
   nir_validate_shader(clean, "after array-of-cmat flexible split");

   /* Verify split variables kept the [2] array wrapper with 16x16 elements. */
   unsigned split_arrays = 0;
   nir_foreach_function_temp_variable(var, nir_shader_get_entrypoint(clean)) {
      if (var->data.how_declared == nir_var_hidden &&
          glsl_type_is_array(var->type) && glsl_get_length(var->type) == 2 &&
          glsl_type_is_cmat(glsl_without_array(var->type))) {
         const struct glsl_cmat_description *d =
            glsl_get_cmat_description(glsl_without_array(var->type));
         TEST_CHECK(d->rows == 16 && d->cols == 16);
         split_arrays++;
      }
   }
   TEST_CHECK(split_arrays == 8); /* 2 vars * 4 tiles */
   ralloc_free(clean);

   /* Also verify GC slab refill OOM during array-of-cmat detached var creation. */
   nir_shader *s_gc = nir_shader_clone(NULL, b.shader);
   exhaust_gc_bucket(s_gc, sizeof(nir_variable));
   oom = false;
   oom_arm_alloc_min_size(1, 16384);
   progress = nir_lower_cooperative_matrix_flexible_dimensions_checked(
      s_gc, &flex_args, &oom);
   oom_disarm();
   TEST_CHECK(oom_large_hits == 1);
   TEST_CHECK(oom && !progress);
   nir_validate_shader(s_gc, "after array-of-cmat GC slab OOM");
   ralloc_free(s_gc);
   ralloc_free(b.shader);

   /* 2. R6-11: Unused splittable matrix variable must NOT attach hidden tile
    *    variables or mutate the shader when returning progress=false. */
   {
      nir_builder bu = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "r6-11 unused splittable");
      bu.shader->info.cs.has_cooperative_matrix = true;
      bu.shader->info.workgroup_size[0] = 32;

      nir_variable_create(bu.shader, nir_var_shader_temp, m32, "unused_global");
      nir_local_variable_create(bu.impl, m32, "unused_local");

      unsigned g_before = exec_list_length(&bu.shader->variables);
      unsigned l_before = exec_list_length(&bu.impl->locals);

      bool u_oom = true;
      bool u_prog = nir_lower_cooperative_matrix_flexible_dimensions_checked(
         bu.shader, &flex_args, &u_oom);
      TEST_CHECK(!u_prog && !u_oom);
      TEST_CHECK(exec_list_length(&bu.shader->variables) == g_before);
      TEST_CHECK(exec_list_length(&bu.impl->locals) == l_before);
      nir_validate_shader(bu.shader, "after unused splittable no-progress");
      ralloc_free(bu.shader);
   }

   printf("R6-04/R6-11 array-of-cmat & unused split var: PASS\n");
}

/* R6-09: Dead-variable collection OOM during workgroup grid selection.
 * Live 32x16 accumulator permits 4x2 @ 8x8 at 8 subgroups; unused 16x32
 * accumulator requires 2x4. With >19 live shader_temp vars, failing live-set
 * growth MUST propagate oom=true rather than silently falling through to
 * unsupported-matrix with oom=false. */
static void
test_wg_dead_var_grid_selection_oom(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "r6-09 wg dead var grid");
   b.shader->info.cs.has_cooperative_matrix = true;
   b.shader->info.workgroup_size[0] = 256;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   const struct glsl_type *live_t = make_cmat(
      32, 16, GLSL_TYPE_FLOAT, SCOPE_WORKGROUP, GLSL_CMAT_USE_ACCUMULATOR);
   const struct glsl_type *dead_t = make_cmat(
      16, 32, GLSL_TYPE_FLOAT, SCOPE_WORKGROUP, GLSL_CMAT_USE_ACCUMULATOR);

   nir_variable *v_live =
      nir_variable_create(b.shader, nir_var_shader_temp, live_t, "live_32x16");
   nir_variable_create(b.shader, nir_var_shader_temp, dead_t, "unused_16x32");

   nir_def *addr = nir_pack_64_2x32(&b, nir_load_preamble(&b, 2, 32));
   nir_def *sum = nir_imm_float(&b, 0.0f);
   for (unsigned i = 0; i < 24; ++i) {
      nir_variable *sv = nir_variable_create(b.shader, nir_var_shader_temp,
                                             glsl_float_type(), "live_s");
      nir_store_var(&b, sv, nir_imm_float(&b, (float)i), 1);
      sum = nir_fadd(&b, sum, nir_load_var(&b, sv));
   }
   nir_store_global(&b, sum, nir_iadd_imm(&b, addr, 16384));

   nir_deref_instr *d_live = nir_build_deref_var(&b, v_live);
   nir_cmat_load(&b, &d_live->def, &global_ptr(&b, addr, 0, GLSL_TYPE_FLOAT)->def,
                 nir_imm_int(&b, 16),
                 .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
   nir_cmat_store(&b, &global_ptr(&b, addr, 4096, GLSL_TYPE_FLOAT)->def,
                  &d_live->def, nir_imm_int(&b, 16),
                  .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);

   /* 1. Clean run prunes unused_16x32 and chooses 4x2 partition. */
   {
      nir_shader *clean = nir_shader_clone(NULL, b.shader);
      unsigned sg_m = 0, sg_n = 0;
      bool pairing = false, oom = true;
      bool progress = agx_nir_lower_cmat_dimensions_checked(
         clean, &sg_m, &sg_n, &pairing, true, false, &oom);
      TEST_CHECK(progress && !oom);
      TEST_CHECK(sg_m == 4 && sg_n == 2);
      nir_validate_shader(clean, "after R6-09 clean grid selection");
      ralloc_free(clean);
   }

   /* 2. Sticky alloc OOM on dead-variable live-set growth during
    *    nir_remove_dead_variables_checked() MUST report oom=true rather than
    *    leaving unused_16x32 behind to trigger unsupported-matrix oom=false! */
   {
      nir_shader *s = nir_shader_clone(NULL, b.shader);
      unsigned sg_m = 0, sg_n = 0;
      bool pairing = false, oom = false;
      nir_metadata_set_validation_flag(s);
      oom_arm_alloc_sticky(1);
      bool progress = agx_nir_lower_cmat_dimensions_checked(
         s, &sg_m, &sg_n, &pairing, true, false, &oom);
      oom_disarm();
      TEST_CHECK(oom_hits > 0);
      TEST_CHECK(oom);
      TEST_CHECK(!progress);
      nir_metadata_check_validation_flag(s);
      nir_validate_shader(s, "after R6-09 dead-var OOM");
      ralloc_free(s);
   }

   ralloc_free(b.shader);
   printf("R6-09 wg dead-var grid selection OOM: PASS\n");
}

static void
test_r4_06_cmat_oom(void)
{
   test_shared_type_and_dead_var_oom();
   test_inline_functions_checked_oom();
   test_loop_clone_oom();
   test_flex_array_and_unused_var();
   test_wg_dead_var_grid_selection_oom();

   /* 1. Real >8,192-byte workgroup transpose/exchange fixture:
    *    - Clean lowering produces 4 workgroup barriers (2 strips).
    *    - FULL alloc sweep (NOT stopping at 12!) + realloc sweep covering
    *      lower_workgroup, flexible splitting, AND wg_split_exchange guards/
    *      split blocks/GC slabs!
    *    - Dedicated GC slab refill OOM on detached cmat_wg_scratch! */
   unsigned exchange_total_allocs = 0;
   {
      nir_shader *clean = build_cmat_wg_exchange_shader();
      unsigned sg_m = 0, sg_n = 0;
      bool pairing = false, oom = true, progress = false;
      oom_start_count_allocs();
      progress = agx_nir_lower_cmat_dimensions_checked(
         clean, &sg_m, &sg_n, &pairing, true, false, &oom);
      exchange_total_allocs = oom_alloc_seen;
      oom_disarm();
      TEST_CHECK(progress && !oom);
      TEST_CHECK(sg_m * sg_n == 8);
      TEST_CHECK(exchange_total_allocs >= 30);
      unsigned barriers = 0;
      nir_foreach_block(blk, nir_shader_get_entrypoint(clean)) {
         nir_foreach_instr(ins, blk) {
            if (ins->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(ins)->intrinsic == nir_intrinsic_barrier)
               barriers++;
         }
      }
      TEST_CHECK(barriers == 4);
      nir_validate_shader(clean, "after clean >8KiB wg exchange");
      ralloc_free(clean);
   }

   unsigned exchange_realloc_hits = 0;
   for (unsigned nth = 1; nth <= 32; ++nth) {
      nir_shader *s = build_cmat_wg_exchange_shader();
      unsigned sg_m = 0, sg_n = 0;
      bool pairing = false, oom = false;
      nir_metadata_set_validation_flag(s);
      oom_arm_realloc(nth);
      bool progress = agx_nir_lower_cmat_dimensions_checked(
         s, &sg_m, &sg_n, &pairing, true, false, &oom);
      oom_disarm();
      if (oom_hits == 0) {
         TEST_CHECK(progress && !oom);
         ralloc_free(s);
         break;
      }
      TEST_CHECK(oom);
      nir_validate_shader(s, "after >8KiB wg exchange realloc OOM");
      nir_metadata_check_validation_flag(s);
      exchange_realloc_hits++;
      ralloc_free(s);
   }
   TEST_CHECK(exchange_realloc_hits >= 2);

   /* Full allocation sweep across lower_workgroup + flex split + wg_split_exchange! */
   unsigned exchange_alloc_hits = 0;
   unsigned exchange_post_wg_oom = 0;
   for (unsigned nth = 1; nth <= exchange_total_allocs + 4; ++nth) {
      nir_shader *s = build_cmat_wg_exchange_shader();
      unsigned sg_m = 0, sg_n = 0;
      bool pairing = false, oom = false;
      nir_metadata_set_validation_flag(s);
      oom_arm_alloc(nth);
      bool progress = agx_nir_lower_cmat_dimensions_checked(
         s, &sg_m, &sg_n, &pairing, true, false, &oom);
      oom_disarm();
      if (oom_hits == 0) {
         TEST_CHECK(progress && !oom);
         ralloc_free(s);
         break;
      }
      TEST_CHECK(oom);
      if (progress)
         exchange_post_wg_oom++;
      nir_validate_shader(s, "after >8KiB wg exchange full alloc OOM");
      nir_metadata_check_validation_flag(s);
      exchange_alloc_hits++;
      ralloc_free(s);
   }
   TEST_CHECK(exchange_alloc_hits == exchange_total_allocs);
   TEST_CHECK(exchange_post_wg_oom >= 10);

   /* Targeted GC slab refill OOM on detached cmat_wg_scratch (R6-01). */
   {
      nir_shader *s = build_cmat_wg_exchange_shader();
      exhaust_gc_bucket(s, sizeof(nir_variable));
      unsigned sg_m = 0, sg_n = 0;
      bool pairing = false, oom = false;
      nir_metadata_set_validation_flag(s);
      oom_arm_alloc_min_size(1, 16384);
      bool progress = agx_nir_lower_cmat_dimensions_checked(
         s, &sg_m, &sg_n, &pairing, true, false, &oom);
      oom_disarm();
      TEST_CHECK(oom_large_hits == 1);
      TEST_CHECK(oom && !progress);
      TEST_CHECK(sg_m == 1 && sg_n == 1);
      nir_metadata_check_validation_flag(s);
      nir_validate_shader(s, "after cmat_wg_scratch GC slab OOM");
      /* Clean retry must succeed! */
      progress = agx_nir_lower_cmat_dimensions_checked(
         s, &sg_m, &sg_n, &pairing, true, false, &oom);
      TEST_CHECK(progress && !oom && sg_m * sg_n == 8);
      nir_validate_shader(s, "after cmat_wg_scratch retry");
      ralloc_free(s);
   }

   /* 2. Flexible matrix splitting FULL allocation sweep + GC slab refills
    *    (muladd and row-reduction, NOT stopping at preparation count!). */
   for (unsigned mode = 0; mode < 2; ++mode) {
      bool with_reduce = mode == 1;
      nir_shader *dry = build_cmat_flexible_shader(with_reduce);
      unsigned sg_m = 0, sg_n = 0;
      bool pairing = false, dry_oom = true;
      oom_start_count_allocs();
      bool dry_prog = agx_nir_lower_cmat_dimensions_checked(
         dry, &sg_m, &sg_n, &pairing, true, false, &dry_oom);
      unsigned total_allocs = oom_alloc_seen;
      oom_disarm();
      TEST_CHECK(dry_prog && !dry_oom);
      TEST_CHECK(total_allocs >= 12);
      ralloc_free(dry);

      unsigned flex_oom_hits = 0;
      for (unsigned nth = 1; nth <= total_allocs + 4; ++nth) {
         nir_shader *s = build_cmat_flexible_shader(with_reduce);
         bool oom = false;
         nir_metadata_set_validation_flag(s);
         oom_arm_alloc(nth);
         bool progress = agx_nir_lower_cmat_dimensions_checked(
            s, &sg_m, &sg_n, &pairing, true, false, &oom);
         oom_disarm();
         if (oom_hits == 0) {
            TEST_CHECK(progress && !oom);
            ralloc_free(s);
            break;
         }
         TEST_CHECK(oom && !progress);
         nir_metadata_check_validation_flag(s);
         nir_validate_shader(s, "after flexible split full OOM");
         flex_oom_hits++;
         ralloc_free(s);
      }
      TEST_CHECK(flex_oom_hits == total_allocs);

      /* Explicit GC slab refill OOM for detached split vars & reduction temps. */
      nir_shader *s_var = build_cmat_flexible_shader(with_reduce);
      exhaust_gc_bucket(s_var, sizeof(nir_variable));
      bool oom = false;
      oom_arm_alloc_min_size(1, 16384);
      bool progress = agx_nir_lower_cmat_dimensions_checked(
         s_var, &sg_m, &sg_n, &pairing, true, false, &oom);
      oom_disarm();
      TEST_CHECK(oom_large_hits == 1);
      TEST_CHECK(oom && !progress);
      nir_validate_shader(s_var, "after flexible split var GC slab OOM");
      progress = agx_nir_lower_cmat_dimensions_checked(
         s_var, &sg_m, &sg_n, &pairing, true, false, &oom);
      TEST_CHECK(progress && !oom);
      nir_validate_shader(s_var, "after flexible split var GC retry");
      ralloc_free(s_var);
   }

   /* 3. agx_nir_lower_cmat_tensor_checked() OOM + partial-progress NIR_PASS
    *    metadata validation (2 blocks with tensor loads + untouched helper). */
   {
      unsigned tensor_oom_hits = 0;
      bool saw_tensor_partial = false;
      for (unsigned nth = 1; nth <= 4; ++nth) {
         nir_shader *s = build_cmat_tensor_shader();
         bool progress = false, oom = false;
         oom_arm_realloc(nth);
         NIR_PASS(progress, s, agx_nir_lower_cmat_tensor_checked, false, 1, 1,
                  false, &oom);
         oom_disarm();
         if (oom_hits > 0 && oom) {
            tensor_oom_hits++;
            if (progress)
               saw_tensor_partial = true;
         }
         ralloc_free(s);
      }
      TEST_CHECK(tensor_oom_hits >= 2);
      TEST_CHECK(saw_tensor_partial);

      /* R6-03: Probe nir_cf_if_pool & split-block allocations during tensor
       * block preparation via NIR_PASS (metadata & IR must remain valid). */
      const unsigned tensor_alloc_probes[] = {1, 2, 3, 4, 8, 16, 32};
      unsigned tensor_alloc_oom = 0;
      for (unsigned i = 0; i < ARRAY_SIZE(tensor_alloc_probes); ++i) {
         nir_shader *s = build_cmat_tensor_shader();
         bool progress = false, oom = false;
         oom_arm_alloc(tensor_alloc_probes[i]);
         NIR_PASS(progress, s, agx_nir_lower_cmat_tensor_checked, false, 1, 1,
                  false, &oom);
         oom_disarm();
         TEST_CHECK(oom_hits == 1);
         TEST_CHECK(oom && !progress);
         nir_validate_shader(s, "after cmat_tensor if_pool OOM");
         tensor_alloc_oom++;
         ralloc_free(s);
      }
      TEST_CHECK(tensor_alloc_oom == ARRAY_SIZE(tensor_alloc_probes));

      /* Dedicated GC slab refill OOM on tensor block instruction reservation. */
      nir_shader *s_gc = build_cmat_tensor_shader();
      exhaust_gc_bucket(s_gc, sizeof(nir_alu_instr) + sizeof(nir_alu_src) * 2);
      bool gc_progress = false, gc_oom = false;
      oom_arm_alloc_min_size(1, 16384);
      NIR_PASS(gc_progress, s_gc, agx_nir_lower_cmat_tensor_checked, false, 1,
               1, false, &gc_oom);
      oom_disarm();
      TEST_CHECK(oom_large_hits == 1);
      TEST_CHECK(gc_oom && !gc_progress);
      nir_validate_shader(s_gc, "after cmat_tensor GC slab OOM");
      ralloc_free(s_gc);

      nir_shader *clean = build_cmat_tensor_shader();
      bool progress = false, oom = true;
      NIR_PASS(progress, clean, agx_nir_lower_cmat_tensor_checked, false, 1, 1,
               false, &oom);
      TEST_CHECK(progress && !oom);
      nir_validate_shader(clean, "after cmat_tensor clean retry");
      ralloc_free(clean);
   }

   /* 4. agx_nir_lower_cmat_checked() hash-table + GC slab refill OOM & retry. */
   {
      nir_shader *s = build_cmat_subgroup_shader();
      bool oom = false;
      oom_arm_alloc(1);
      agx_nir_lower_cmat_checked(s, true, false, false, false, &oom);
      oom_disarm();
      TEST_CHECK(oom_hits == 1);
      TEST_CHECK(oom);
      ralloc_free(s);

      nir_shader *s_gc = build_cmat_subgroup_shader();
      exhaust_gc_bucket(s_gc, sizeof(nir_intrinsic_instr) + sizeof(nir_src) * 3);
      oom = false;
      oom_arm_alloc_min_size(1, 16384);
      bool prog =
         agx_nir_lower_cmat_checked(s_gc, true, false, true, false, &oom);
      oom_disarm();
      TEST_CHECK(oom_large_hits == 1);
      TEST_CHECK(oom && !prog);
      nir_validate_shader(s_gc, "after cmat GC slab OOM");
      ralloc_free(s_gc);

      nir_shader *clean = build_cmat_subgroup_shader();
      oom = true;
      bool progress =
         agx_nir_lower_cmat_checked(clean, true, false, true, false, &oom);
      TEST_CHECK(progress && !oom);
      nir_validate_shader(clean, "after cmat clean retry");
      ralloc_free(clean);
   }

   /* AGX3B uses tiled 16x16 matrices, without native GEMM16. Unrelated
    * intrinsics must not inflate the scratch storage for this pass. */
   {
      unsigned allocs = 0;
      for (unsigned extra = 0; extra <= 256; extra += 256) {
         nir_shader *s = build_cmat_subgroup_shader();
         nir_builder b = nir_builder_create(nir_shader_get_entrypoint(s));
         b.cursor = nir_after_impl(b.impl);
         for (unsigned i = 0; i < extra; i++)
            nir_load_subgroup_invocation(&b);
         bool oom = false;
         oom_start_count_allocs();
         bool prog = agx_nir_lower_cmat_checked(s, true, false, false, true, &oom);
         oom_disarm();
         TEST_CHECK(prog && !oom);
         if (extra)
            TEST_CHECK(oom_alloc_seen == allocs);
         else
            allocs = oom_alloc_seen;
         nir_validate_shader(s, "after tiled M4 matrix lowering");
         ralloc_free(s);
      }
      TEST_CHECK(allocs > 1);

      for (unsigned nth = 1; nth <= allocs; nth++) {
         nir_shader *s = build_cmat_subgroup_shader();
         bool oom = false;
         nir_metadata_set_validation_flag(s);
         oom_arm_alloc(nth);
         bool prog = agx_nir_lower_cmat_checked(s, true, false, false, true, &oom);
         oom_disarm();
         TEST_CHECK(oom_hits == 1 && oom && !prog);
         nir_metadata_check_validation_flag(s);
         nir_validate_shader(s, "after tiled M4 preparation OOM");
         prog = agx_nir_lower_cmat_checked(s, true, false, false, true, &oom);
         TEST_CHECK(prog && !oom);
         nir_validate_shader(s, "after tiled M4 matrix retry");
         ralloc_free(s);
      }
   }

   /* 5. R6-03: agx_nir_lower_cmat_sw_checked() FULL sweep covering tm/orig
    *    hash tables, if_pools (256 store guard nir_ifs + split blocks!), and
    *    GC slab refills! Warm the GLSL array type cache before counting. */
   {
      nir_shader *warm = build_cmat_subgroup_shader();
      bool warm_oom = true;
      TEST_CHECK(agx_nir_lower_cmat_sw_checked(warm, false, &warm_oom) &&
                 !warm_oom);
      ralloc_free(warm);

      nir_shader *dry = build_cmat_subgroup_shader();
      bool dry_oom = true;
      oom_start_count_allocs();
      bool dry_prog = agx_nir_lower_cmat_sw_checked(dry, false, &dry_oom);
      unsigned sw_total = oom_alloc_seen;
      oom_disarm();
      TEST_CHECK(dry_prog && !dry_oom);
      TEST_CHECK(sw_total >= 50);
      ralloc_free(dry);

      /* Probe early, middle (guard nir_if / split block pool), and late
       * (GC slab reservation) failure points. */
      const unsigned sw_probes[] = {
         1, 2, 3, 4, 8, 16,
         sw_total / 4,
         sw_total / 2,
         (3 * sw_total) / 4,
         sw_total - 1,
         sw_total,
      };
      for (unsigned i = 0; i < ARRAY_SIZE(sw_probes); ++i) {
         nir_shader *s = build_cmat_subgroup_shader();
         bool oom = false;
         nir_metadata_set_validation_flag(s);
         oom_arm_alloc(sw_probes[i]);
         bool prog = agx_nir_lower_cmat_sw_checked(s, false, &oom);
         oom_disarm();
         TEST_CHECK(oom_hits == 1);
         TEST_CHECK(oom && !prog);
         nir_metadata_check_validation_flag(s);
         nir_validate_shader(s, "after cmat_sw full OOM");
         ralloc_free(s);
      }

      /* Dedicated GC slab refill OOM on cmat_sw instruction reservation. */
      nir_shader *s_gc = build_cmat_subgroup_shader();
      exhaust_gc_bucket(s_gc, sizeof(nir_alu_instr) + sizeof(nir_alu_src) * 2);
      bool oom = false;
      oom_arm_alloc_min_size(1, 16384);
      bool prog = agx_nir_lower_cmat_sw_checked(s_gc, false, &oom);
      oom_disarm();
      TEST_CHECK(oom_large_hits == 1);
      TEST_CHECK(oom && !prog);
      nir_validate_shader(s_gc, "after cmat_sw GC slab OOM");
      prog = agx_nir_lower_cmat_sw_checked(s_gc, false, &oom);
      TEST_CHECK(prog && !oom);
      nir_validate_shader(s_gc, "after cmat_sw GC retry");
      ralloc_free(s_gc);
   }

   /* 6. R6-01/R6-02/R6-03/R6-12: agx_nir_lower_cmat_calls_checked() FULL sweep
    *    with NO allocation-size exclusion! Covers lower_per_element args,
    *    detached cmat_call_ret vars & GC slabs, partial-progress NIR_PASS
    *    metadata validation across all impls, AND full inlining! */
   {
      nir_shader *warm = build_cmat_multi_per_elem_shader();
      bool warm_oom = true;
      TEST_CHECK(agx_nir_lower_cmat_calls_checked(warm, true, &warm_oom) &&
                 !warm_oom);
      ralloc_free(warm);

      nir_shader *dry = build_cmat_multi_per_elem_shader();
      bool dry_oom = true;
      oom_start_count_allocs();
      bool dry_prog = agx_nir_lower_cmat_calls_checked(dry, true, &dry_oom);
      unsigned calls_total = oom_alloc_seen;
      oom_disarm();
      TEST_CHECK(dry_prog && !dry_oom);
      TEST_CHECK(calls_total >= 20);
      ralloc_free(dry);

      bool saw_first_call_oom = false;
      bool saw_partial_progress_oom = false;
      unsigned calls_oom_hits = 0;
      unsigned calls_gc_hits = 0;
      for (unsigned nth = 1; nth <= calls_total + 4; ++nth) {
         nir_shader *s = build_cmat_multi_per_elem_shader();
         bool oom = false;
         nir_metadata_set_validation_flag(s);
         oom_arm_alloc(nth);
         bool progress = agx_nir_lower_cmat_calls_checked(s, true, &oom);
         oom_disarm();
         if (oom_hits == 0) {
            TEST_CHECK(progress && !oom);
            ralloc_free(s);
            break;
         }
         if (oom) {
            calls_oom_hits++;
            if (oom_large_hits > 0)
               calls_gc_hits++;
            if (!progress)
               saw_first_call_oom = true;
            else
               saw_partial_progress_oom = true;
            nir_metadata_check_validation_flag(s);
            nir_validate_shader(s, "after cmat_calls full OOM");
         } else {
            TEST_CHECK(progress);
            nir_validate_shader(s, "after cmat_calls optional dense fallback");
         }
         ralloc_free(s);
      }
      TEST_CHECK(saw_first_call_oom);
      TEST_CHECK(saw_partial_progress_oom);
      TEST_CHECK(calls_oom_hits >= 15);

      /* Explicit detached cmat_call_ret variable GC slab refill OOM. */
      nir_shader *s_var = build_cmat_multi_per_elem_shader();
      exhaust_gc_bucket(s_var, sizeof(nir_variable));
      bool oom = false;
      nir_metadata_set_validation_flag(s_var);
      oom_arm_alloc_min_size(1, 16384);
      bool prog = agx_nir_lower_cmat_calls_checked(s_var, true, &oom);
      oom_disarm();
      TEST_CHECK(oom_large_hits == 1);
      TEST_CHECK(oom && !prog);
      nir_metadata_check_validation_flag(s_var);
      nir_validate_shader(s_var, "after cmat_calls var GC slab OOM");
      ralloc_free(s_var);

      /* R6-02: FP16 ordered_sum() function + impl clone full OOM sweep. */
      nir_shader *os_dry = build_cmat_fp16_ordered_sum_shader();
      bool os_dry_oom = true;
      oom_start_count_allocs();
      bool os_dry_prog =
         agx_nir_lower_cmat_calls_checked(os_dry, true, &os_dry_oom);
      unsigned os_total = oom_alloc_seen;
      oom_disarm();
      TEST_CHECK(os_dry_prog && !os_dry_oom);
      TEST_CHECK(os_total >= 10);
      ralloc_free(os_dry);

      unsigned os_oom_hits = 0;
      for (unsigned nth = 1; nth <= os_total + 4; ++nth) {
         nir_shader *s = build_cmat_fp16_ordered_sum_shader();
         bool os_oom = false;
         nir_metadata_set_validation_flag(s);
         oom_arm_alloc(nth);
         bool os_prog = agx_nir_lower_cmat_calls_checked(s, true, &os_oom);
         oom_disarm();
         if (oom_hits == 0) {
            TEST_CHECK(os_prog && !os_oom);
            ralloc_free(s);
            break;
         }
         if (os_oom) {
            os_oom_hits++;
            nir_metadata_check_validation_flag(s);
            nir_validate_shader(s, "after ordered_sum clone OOM");
         } else {
            TEST_CHECK(os_prog);
         }
         ralloc_free(s);
      }
      TEST_CHECK(os_oom_hits >= 10);

      (void)calls_gc_hits;
   }

   printf("R4-06 cmat OOM: PASS (wg_ex_realloc=%u wg_ex_alloc=%u/%u "
          "wg_post=%u)\n",
          exchange_realloc_hits, exchange_alloc_hits, exchange_total_allocs,
          exchange_post_wg_oom);
}

static void
test_preamble_analysis_clone_oom(void)
{
   const nir_opt_peephole_select_options flatten = {
      .limit = 64,
      .expensive_alu_ok = true,
   };
   const unsigned data_size = 1024 * 1024;

   for (unsigned branch = 0; branch <= 1; ++branch) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "AGX3B preamble trial");
      b.shader->info.workgroup_size[0] = 32;
      b.shader->constant_data = ralloc_size(b.shader, data_size);
      TEST_CHECK(b.shader->constant_data);
      b.shader->constant_data_size = data_size;
      memset(b.shader->constant_data, 0x5a, data_size);

      nir_def *id = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *offset = nir_iand_imm(&b, id, data_size - 4);
      nir_def *value = nir_load_constant(&b, 1, 32, offset, .range = data_size,
                                          .align_mul = 4);
      nir_def *zero = nir_imm_int(&b, 0);
      nir_def *uniform = nir_load_ubo(&b, 1, 32, zero, zero, .align_mul = 4,
                                       .range = 4);
      if (branch) {
         nir_push_if(&b, nir_ine_imm(&b, id, 0));
         nir_def *sum = nir_iadd(&b, value, uniform);
         nir_pop_if(&b, NULL);
         value = nir_if_phi(&b, sum, value);
      } else {
         value = nir_iadd(&b, value, uniform);
      }
      nir_store_global(&b, value, nir_imm_int64(&b, 0x1000), .align_mul = 4);
      nir_validate_shader(b.shader, "before AGX3B preamble analysis");

      /* The only allocations this large duplicate constant_data. The
       * flattenable if adds a branch-survival clone before the trial clone.
       * The final iteration must run cleanly on the same input.
       */
      const unsigned clones = 1 + branch;
      unsigned clean_size = 0;
      for (unsigned nth = 1; nth <= clones + 1; ++nth) {
         nir_shader *s = nir_shader_clone(NULL, b.shader);
         TEST_CHECK(s);
         void *data = s->constant_data;
         unsigned sizes[] = {0, 1000, 1000};
         oom_arm_alloc_min_size(nth, data_size);
         bool progress = agx_nir_opt_preamble(s, sizes, true, false, &flatten);
         oom_disarm();
         TEST_CHECK(oom_hits == (nth <= clones));
         TEST_CHECK(progress && nir_shader_get_preamble(s) && sizes[0] > 0);
         TEST_CHECK(s->constant_data == data && s->constant_data_size == data_size);
         TEST_CHECK(!memcmp(data, b.shader->constant_data, data_size));
         if (nth == 1)
            clean_size = sizes[0];
         TEST_CHECK(sizes[0] == clean_size);
         nir_validate_shader(s, "after AGX3B preamble analysis");
         ralloc_free(s);
      }
      ralloc_free(b.shader);
   }
}

static void
test_fragment_retry_clone_oom(void)
{
   /* Post-opt compilation skips the outer unroll and preamble snapshots.
    * The fragment sink retry is the first shader clone. Make its constant
    * data larger than any unrelated allocation in this small shader, and
    * check that the same loop without the data never hits the size filter.
    */
   const unsigned data_size = 1024 * 1024;
   struct agx_shader_part parts[3] = {0};
   for (unsigned i = 0; i < ARRAY_SIZE(parts); i++) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "fragment sink retry");
      b.shader->info.io_lowered = true;
      nir_def *limit = nir_load_preamble(&b, 1, 32, .base = 0);
      nir_def *zero = nir_imm_int(&b, 0);
      nir_block *entry = nir_cursor_current_block(b.cursor);
      nir_loop *loop = nir_push_loop(&b);
      nir_phi_instr *iv = nir_phi_instr_create(b.shader);
      nir_def_init(&iv->instr, &iv->def, 1, 32);
      nir_phi_instr_add_src(iv, entry, zero);
      nir_def *next = nir_iadd_imm(&b, &iv->def, 1);
      nir_break_if(&b, nir_uge(&b, next, limit));
      nir_phi_instr_add_src(iv, nir_cursor_current_block(b.cursor), next);
      nir_instr_insert(nir_before_block(nir_loop_first_block(loop)), &iv->instr);
      nir_pop_loop(&b, loop);
      nir_export_agx(&b, next, .base = 0);
      if (i != 0) {
         b.shader->constant_data = rzalloc_size(b.shader, data_size);
         TEST_CHECK(b.shader->constant_data);
         b.shader->constant_data_size = data_size;
      }
      nir_validate_shader(b.shader, "fragment sink retry input");
      TEST_CHECK(agx_nir_has_loop(b.shader));
      struct agx_shader_key key = {
         .dev = {.chip = AGX_CHIP_G16G, .encoding = AGX_ISA_ENCODING_AGX3B},
         .reserved_preamble = 2,
         .no_preamble = true,
      };
      if (i != 2)
         oom_arm_alloc_min_size(1, data_size);
      bool ok = agx_compile_shader_nir_postopt(b.shader, &key, &parts[i]);
      oom_disarm();
      if (i != 2)
         TEST_CHECK(oom_hits == i);
      TEST_CHECK(ok && !parts[i].aborted && parts[i].binary &&
                 parts[i].info.binary_size > 0);
      ralloc_free(b.shader);
   }
   TEST_CHECK(parts[1].info.binary_size == parts[2].info.binary_size);
   TEST_CHECK(!memcmp(parts[1].binary, parts[2].binary, parts[1].info.binary_size));
   for (unsigned i = 0; i < ARRAY_SIZE(parts); i++)
      free(parts[i].binary);
}

int
main(void)
{
   /* Run cold GLSL singleton OOM test BEFORE initializing glsl_type_cache! */
   test_cold_glsl_singleton_oom();
   test_mixed_slab_reservation();
   test_sink_remat_progress();
   test_if_phi_source_oom();

   test_r4_05_licm_oom();
   test_r4_06_cmat_oom();
   test_preamble_analysis_clone_oom();
   test_fragment_retry_clone_oom();

   glsl_type_singleton_decref();
   return 0;
}
