/*
 * Copyright © 2015 Intel Corporation
 *
 * Permission is hereby granted, free of charge, to any person obtaining a
 * copy of this software and associated documentation files (the "Software"),
 * to deal in the Software without restriction, including without limitation
 * the rights to use, copy, modify, merge, publish, distribute, sublicense,
 * and/or sell copies of the Software, and to permit persons to whom the
 * Software is furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice (including the next
 * paragraph) shall be included in all copies or substantial portions of the
 * Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL
 * THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
 * IN THE SOFTWARE.
 */

#include "util/u_printf.h"
#include "util/stack_array.h"
#include "nir.h"
#include "nir_builder.h"
#include "nir_control_flow.h"

/*
 * TODO: write a proper inliner for GPUs.
 * This heuristic just inlines small functions,
 * and tail calls get inlined as well.
 */
static bool
nir_function_can_inline(nir_function *function)
{
   bool can_inline = true;
   if (!function->should_inline) {
      if (function->impl) {
         nir_foreach_block(block, function->impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic == nir_intrinsic_barrier)
                  return true;
            }
         }

         if (function->impl->num_blocks > 2)
            can_inline = false;
         if (function->impl->ssa_alloc > 45)
            can_inline = false;
      }
   }
   return can_inline;
}

static bool
function_ends_in_jump(nir_function_impl *impl)
{
   nir_block *last_block = nir_impl_last_block(impl);
   return nir_block_ends_in_jump(last_block);
}

/* A cast is used to deref function in/out params. However the bindless
 * textures spec allows both uniforms and functions temps to be passed to a
 * function param defined the same way. To deal with this we need to update
 * this when we inline and know what variable mode we are dealing with.
 */
static void
fixup_cast_deref_mode(nir_deref_instr *deref)
{
   nir_deref_instr *parent = nir_src_as_deref(deref->parent);
   if (parent && deref->modes & nir_var_function_temp) {
      if (parent->modes & nir_var_uniform) {
         deref->modes |= nir_var_uniform;
      } else if (parent->modes & nir_var_image) {
         deref->modes |= nir_var_image;
      } else if (parent->modes & nir_var_mem_ubo) {
         deref->modes |= nir_var_mem_ubo;
      } else if (parent->modes & nir_var_mem_ssbo) {
         deref->modes |= nir_var_mem_ssbo;
      } else
         return;

      deref->modes ^= nir_var_function_temp;

      nir_foreach_use(use, &deref->def) {
         if (nir_src_use_instr(use)->type != nir_instr_type_deref)
            continue;

         /* Recurse into children */
         fixup_cast_deref_mode(nir_instr_as_deref(nir_src_use_instr(use)));
      }
   }
}

static bool
renumber_inlined_def(nir_def *def, void *impl)
{
   def->index = ((nir_function_impl *)impl)->ssa_alloc++;
   return true;
}

struct inline_prep {
   nir_function_impl *copy;
   nir_cf_block_pool copy_pool;
   nir_cf_block_pool dst_pool;
   nir_if *cf;
   nir_load_const_instr *cond_lc;
   nir_intrinsic_instr *nop;
   bool nest_if;
};

static void
inline_prep_cleanup(nir_shader *shader, struct inline_prep *prep)
{
   nir_if_destroy_detached(prep->cf);
   if (prep->cond_lc)
      nir_instr_destroy_detached(&prep->cond_lc->instr);
   if (prep->nop)
      nir_instr_destroy_detached(&prep->nop->instr);
   nir_cf_block_pool_fini(&prep->dst_pool);
   nir_cf_block_pool_fini(&prep->copy_pool);
   nir_function_impl_destroy_detached(shader, prep->copy);
   memset(prep, 0, sizeof(*prep));
}

static bool
inline_prep_reserve_blocks(struct nir_builder *b, nir_block *call_block,
                           struct inline_prep *prep)
{
   unsigned num_halts = 0;
   nir_foreach_block(block, prep->copy) {
      nir_instr *last = nir_block_last_instr(block);
      if (last && last->type == nir_instr_type_jump &&
          nir_instr_as_jump(last)->type == nir_jump_halt)
         num_halts++;
   }

   unsigned dst_end_preds = (unsigned)nir_block_num_preds(b->impl->end_block);
   if (num_halts > 0) {
      if (num_halts > UINT_MAX - dst_end_preds ||
          dst_end_preds + num_halts > UINT_MAX / sizeof(nir_block *) ||
          !util_dynarray_ensure_cap(
             &b->impl->end_block->predecessors,
             (dst_end_preds + num_halts) * (unsigned)sizeof(nir_block *)))
         return false;
   }

   unsigned copy_end_preds = (unsigned)nir_block_num_preds(prep->copy->end_block);
   if (copy_end_preds >= UINT_MAX / sizeof(nir_block *) ||
       !util_dynarray_ensure_cap(
          &prep->copy->end_block->predecessors,
          (copy_end_preds + 1) * (unsigned)sizeof(nir_block *)))
      return false;

   unsigned dst_pred_cap = call_block ? (unsigned)nir_block_num_preds(call_block) : 0;
   return nir_cf_block_pool_init(&prep->copy_pool, prep->copy, 2, 0) &&
          nir_cf_block_pool_init(&prep->dst_pool, b->impl,
                                 prep->nest_if ? 2 : 1, dst_pred_cap);
}

static bool
inline_prep_init(struct nir_builder *b, const nir_function_impl *callee_impl,
                 nir_block *call_block, bool reserve_blocks,
                 struct inline_prep *prep)
{
   memset(prep, 0, sizeof(*prep));

   prep->copy = nir_function_impl_clone_checked(b->shader, callee_impl);
   if (!prep->copy)
      return false;

   prep->nest_if = function_ends_in_jump(prep->copy);

   /* Only checked callers need to reserve every split before editing IR.
    * Keep the original on-demand splits for callers without an OOM channel.
    */
   if (reserve_blocks && !inline_prep_reserve_blocks(b, call_block, prep)) {
      inline_prep_cleanup(b->shader, prep);
      return false;
   }

   if (prep->nest_if) {
      prep->cf = nir_if_create(b->impl);
      prep->cond_lc = nir_load_const_instr_create(b->shader, 1, 1);
      if (!prep->cf || !prep->cond_lc) {
         inline_prep_cleanup(b->shader, prep);
         return false;
      }
      prep->cond_lc->value[0].b = true;
   } else {
      prep->nop = nir_intrinsic_instr_create(b->shader, nir_intrinsic_nop);
      if (!prep->nop) {
         inline_prep_cleanup(b->shader, prep);
         return false;
      }
   }

   return true;
}

/* Remap globals while the copy is still detached. Function temporaries
 * already belong to the copy. All successful map entries remain valid
 * even if a later variable cannot be cloned.
 */
static bool
inline_remap_globals(nir_shader *shader, nir_function_impl *copy,
                     struct hash_table *remap)
{
   nir_foreach_block(block, copy) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_deref)
            continue;
         nir_deref_instr *deref = nir_instr_as_deref(instr);
         if (deref->deref_type != nir_deref_type_var ||
             deref->var->data.mode == nir_var_function_temp)
            continue;

         struct hash_entry *entry = _mesa_hash_table_search(remap, deref->var);
         if (!entry) {
            nir_variable *var = nir_variable_clone(deref->var, shader);
            if (!var)
               return false;
            entry = _mesa_hash_table_insert(remap, deref->var, var);
            if (!entry)
               return false;
            nir_shader_add_variable(shader, var);
         }
         deref->var = entry->data;
      }
   }
   return true;
}

static nir_def *
inline_function_impl_prepared(struct nir_builder *b,
                              const nir_function_impl *impl,
                              nir_def **params,
                              struct inline_prep *prep)
{
   nir_function_impl *copy = prep->copy;

   exec_list_append(&b->impl->locals, &copy->locals);

   /* Normally, NIR function returns are deref based, but for bindgen, we use a
    * sideband here to let us lower derefs ahead-of-time.
    */
   nir_def *ret_val = NULL;

   nir_foreach_block(block, copy) {
      nir_foreach_instr_safe(instr, block) {
         switch (instr->type) {
         case nir_instr_type_deref: {
            nir_deref_instr *deref = nir_instr_as_deref(instr);

            /* Note: This shouldn't change the mode of anything but the
             * replaced nir_intrinsic_load_param intrinsics handled later in
             * this switch table. Any incorrect modes should have already been
             * detected by previous nir_vaidate calls.
             */
            if (deref->deref_type == nir_deref_type_cast)
               fixup_cast_deref_mode(deref);
            break;
         }

         case nir_instr_type_intrinsic: {
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_bindgen_return) {
               assert(ret_val == NULL && "expected exactly one return write");
               ret_val = intr->src[0].ssa;
               nir_instr_remove(&intr->instr);
            } else if (intr->intrinsic == nir_intrinsic_load_param) {
               unsigned param_idx = nir_intrinsic_param_idx(intr);
               assert(param_idx < impl->function->num_params);
               nir_def_replace(&intr->def, params[param_idx]);
            }
            break;
         }

         case nir_instr_type_jump:
            /* Returns have to be lowered for this to work */
            assert(nir_instr_as_jump(instr)->type != nir_jump_return);
            break;

         default:
            break;
         }
      }
   }

   /* The copy numbered its defs on its own: number them after the caller's,
    * so they stay unique without renumbering the whole caller.
    */
   nir_foreach_block(block, copy) {
      nir_foreach_instr(instr, block)
         nir_foreach_def(instr, renumber_inlined_def, b->impl);
   }

   /* A NULL pool makes the ordinary control-flow helpers allocate on demand. */
   nir_cf_block_pool *copy_pool = prep->copy_pool.blocks ? &prep->copy_pool : NULL;
   nir_cf_block_pool *dst_pool = prep->dst_pool.blocks ? &prep->dst_pool : NULL;
   nir_cf_list body;
   nir_cf_extract_with_pool(&body, nir_before_cf_list(&copy->body),
                            nir_after_cf_list(&copy->body), copy_pool);

   if (prep->nest_if) {
      nir_builder_instr_insert(b, &prep->cond_lc->instr);
      nir_if *cf = nir_push_if_with_pool(b, &prep->cond_lc->def, prep->cf,
                                         dst_pool);
      nir_cf_reinsert_with_pool(&body, nir_after_cf_list(&cf->then_list),
                                dst_pool);
      nir_pop_if(b, cf);
   } else {
      /* Insert a pre-created nop at the cursor so we can keep track of where
       * things are as we add/remove stuff from the CFG.
       */
      nir_builder_instr_insert(b, &prep->nop->instr);
      nir_cf_reinsert_with_pool(&body, nir_before_instr(&prep->nop->instr),
                                dst_pool);
      b->cursor = nir_instr_remove(&prep->nop->instr);
   }

   /* Do not free prep->copy itself: spliced blocks remain ralloc children of
    * copy (which is a child of b->shader). Only release unused pool entries.
    */
   nir_cf_block_pool_fini(&prep->dst_pool);
   nir_cf_block_pool_fini(&prep->copy_pool);
   return ret_val;
}

/* A void function has no return definition, so signal preparation failure
 * independently of the optional bindgen result.
 */
static bool
inline_function_impl_common(struct nir_builder *b,
                            const nir_function_impl *impl,
                            nir_def **params,
                            struct hash_table *shader_var_remap,
                            bool reserve_blocks, nir_def **result)
{
   struct inline_prep prep;
   nir_block *cur_block = nir_cursor_current_block(b->cursor);
   if (unlikely(!inline_prep_init(b, impl, cur_block, reserve_blocks, &prep)))
      return false;

   if (shader_var_remap &&
       !inline_remap_globals(b->shader, prep.copy, shader_var_remap)) {
      inline_prep_cleanup(b->shader, &prep);
      return false;
   }

   nir_def *ret = inline_function_impl_prepared(b, impl, params, &prep);
   if (result)
      *result = ret;
   return true;
}

bool
nir_inline_function_impl_checked(struct nir_builder *b,
                                 const nir_function_impl *impl,
                                 nir_def **params,
                                 struct hash_table *shader_var_remap,
                                 nir_def **result)
{
   return inline_function_impl_common(b, impl, params, shader_var_remap,
                                      true, result);
}

nir_def *
nir_inline_function_impl(struct nir_builder *b,
                         const nir_function_impl *impl,
                         nir_def **params,
                         struct hash_table *shader_var_remap)
{
   nir_def *result;
   if (unlikely(!inline_function_impl_common(b, impl, params, shader_var_remap,
                                             false, &result)))
      abort();
   return result;
}

struct inline_functions_state {
   struct set *inlined;
   bool reserve_blocks;
   bool any_progress;
   bool oom;
};

static bool inline_function_impl(nir_function_impl *impl,
                                 struct inline_functions_state *state);

static bool
inline_functions_pass(nir_builder *b,
                      nir_instr *instr,
                      void *cb_data)
{
   struct inline_functions_state *state = cb_data;
   if (state->oom)
      return false;
   if (instr->type != nir_instr_type_call)
      return false;

   nir_call_instr *call = nir_instr_as_call(instr);
   if (!call->callee->impl)
      return false;

   assert(!call->indirect_callee.ssa);

   if (b->shader->options->driver_functions &&
       b->shader->info.stage == MESA_SHADER_KERNEL) {
      bool last_instr = (instr == nir_block_last_instr(instr->block));
      if (!nir_function_can_inline(call->callee) && !last_instr) {
         return false;
      }
   }

   /* Make sure that the function we're calling is already inlined */
   inline_function_impl(call->callee->impl, state);
   if (state->oom)
      return false;

   /* Prepare the call before removing it. The checked pass also reserves
    * split blocks and predecessor capacity so it can fail with the call intact.
    */
   const unsigned num_params = call->num_params;
   nir_def *stack_params[STACK_ARRAY_SIZE];
   nir_def **params =
      num_params <= ARRAY_SIZE(stack_params)
         ? stack_params
         : malloc(num_params * sizeof(*params));
   if (!params) {
      state->oom = true;
      return false;
   }

   struct inline_prep prep;
   if (!inline_prep_init(b, call->callee->impl, call->instr.block,
                         state->reserve_blocks, &prep)) {
      if (params != stack_params)
         free(params);
      state->oom = true;
      return false;
   }

   b->cursor = nir_instr_remove(&call->instr);

   /* Rewrite all of the uses of the callee's parameters to use the call
    * instructions sources.  In order to ensure that the "load" happens
    * here and not later (for register sources), we make sure to convert it
    * to an SSA value first.
    */
   for (unsigned i = 0; i < num_params; i++) {
      params[i] = call->params[i].ssa;
   }

   inline_function_impl_prepared(b, call->callee->impl, params, &prep);
   if (params != stack_params)
      free(params);
   return true;
}

static bool
inline_function_impl(nir_function_impl *impl,
                     struct inline_functions_state *state)
{
   if (state->oom)
      return false;
   if (_mesa_set_search(state->inlined, impl))
      return false; /* Already inlined */

   bool progress;
   progress = nir_function_instructions_pass(impl, inline_functions_pass,
                                             nir_metadata_none, state);
   if (progress) {
      state->any_progress = true;
      /* Indices are completely messed up now */
      nir_index_ssa_defs(impl);
   }

   if (!state->oom && !_mesa_set_add(state->inlined, impl))
      state->oom = true;

   return progress;
}

/** A pass to inline all functions in a shader into their callers
 *
 * For most use-cases, function inlining is a multi-step process.  The general
 * pattern employed by SPIR-V consumers and others is as follows:
 *
 *  1. nir_lower_variable_initializers(shader, nir_var_function_temp)
 *
 *     This is needed because local variables from the callee are simply added
 *     to the locals list for the caller and the information about where the
 *     constant initializer logically happens is lost.  If the callee is
 *     called in a loop, this can cause the variable to go from being
 *     initialized once per loop iteration to being initialized once at the
 *     top of the caller and values to persist from one invocation of the
 *     callee to the next.  The simple solution to this problem is to get rid
 *     of constant initializers before function inlining.
 *
 *  2. nir_lower_returns(shader)
 *
 *     nir_inline_functions assumes that all functions end "naturally" by
 *     execution reaching the end of the function without any return
 *     instructions causing instant jumps to the end.  Thanks to NIR being
 *     structured, we can't represent arbitrary jumps to various points in the
 *     program which is what an early return in the callee would have to turn
 *     into when we inline it into the caller.  Instead, we require returns to
 *     be lowered which lets us just copy+paste the callee directly into the
 *     caller.
 *
 *  3. nir_inline_functions(shader)
 *
 *     This does the actual function inlining and the resulting shader will
 *     contain no call instructions.
 *
 *  4. nir_opt_deref(shader)
 *
 *     Most functions contain pointer parameters where the result of a deref
 *     instruction is passed in as a parameter, loaded via a load_param
 *     intrinsic, and then turned back into a deref via a cast.  Function
 *     inlining will get rid of the load_param but we are still left with a
 *     cast.  Running nir_opt_deref gets rid of the intermediate cast and
 *     results in a whole deref chain again.  This is currently required by a
 *     number of optimizations and lowering passes at least for certain
 *     variable modes.
 *
 *  5. Loop over the functions and delete all but the main entrypoint.
 *
 *     In the Intel Vulkan driver this looks like this:
 *
 *        nir_remove_non_entrypoints(nir);
 *
 *    While nir_inline_functions does get rid of all call instructions, it
 *    doesn't get rid of any functions because it doesn't know what the "root
 *    function" is.  Instead, it's up to the individual driver to know how to
 *    decide on a root function and delete the rest.  With SPIR-V,
 *    spirv_to_nir returns the root function and so we can just use == whereas
 *    with GL, you may have to look for a function named "main".
 *
 *  6. nir_lower_variable_initializers(shader, ~nir_var_function_temp)
 *
 *     Lowering constant initializers on inputs, outputs, global variables,
 *     etc. requires that we know the main entrypoint so that we know where to
 *     initialize them.  Otherwise, we would have to assume that anything
 *     could be a main entrypoint and initialize them at the start of every
 *     function but that would clearly be wrong if any of those functions were
 *     ever called within another function.  Simply requiring a single-
 *     entrypoint function shader is the best way to make it well-defined.
 */
static bool
inline_functions_common(nir_shader *shader, bool reserve_blocks, bool *oom)
{
   if (oom)
      *oom = false;

   struct set *inlined = _mesa_pointer_set_create(NULL);
   if (!inlined) {
      if (oom)
         *oom = true;
      nir_shader_preserve_all_metadata(shader);
      return false;
   }

   struct inline_functions_state state = {
      .inlined = inlined,
      .reserve_blocks = reserve_blocks,
      .any_progress = false,
      .oom = false,
   };

   nir_foreach_function_impl(impl, shader) {
      if (state.oom) {
         nir_no_progress(impl);
         continue;
      }
      inline_function_impl(impl, &state);
   }

   _mesa_set_destroy(inlined, NULL);

   if (state.oom && oom)
      *oom = true;

   return state.any_progress;
}

bool
nir_inline_functions_checked(nir_shader *shader, bool *oom)
{
   return inline_functions_common(shader, true, oom);
}

bool
nir_inline_functions(nir_shader *shader)
{
   bool oom = false;
   bool progress = inline_functions_common(shader, false, &oom);
   if (unlikely(oom))
      abort();
   return progress;
}

struct lower_link_state {
   struct hash_table *shader_var_remap;
   const nir_shader *link_shader;
   unsigned printf_index_offset;
};

static bool
lower_calls_vars_instr(struct nir_builder *b,
                       nir_instr *instr,
                       void *cb_data)
{
   struct lower_link_state *state = cb_data;

   switch (instr->type) {
   case nir_instr_type_deref: {
      nir_deref_instr *deref = nir_instr_as_deref(instr);
      if (deref->deref_type != nir_deref_type_var)
         return false;
      if (deref->var->data.mode == nir_var_function_temp)
         return false;

      assert(state->shader_var_remap);
      struct hash_entry *entry =
         _mesa_hash_table_search(state->shader_var_remap, deref->var);
      if (entry == NULL) {
         nir_variable *nvar = nir_variable_clone(deref->var, b->shader);
         nir_shader_add_variable(b->shader, nvar);
         entry = _mesa_hash_table_insert(state->shader_var_remap,
                                         deref->var, nvar);
      }
      deref->var = entry->data;
      break;
   }
   case nir_instr_type_call: {
      nir_call_instr *ncall = nir_instr_as_call(instr);
      if (!ncall->callee->name)
         return false;

      nir_function *func = nir_shader_get_function_for_name(b->shader, ncall->callee->name);
      if (func) {
         ncall->callee = func;
         break;
      }

      nir_function *new_func;
      new_func = nir_shader_get_function_for_name(state->link_shader, ncall->callee->name);
      if (new_func)
         ncall->callee = nir_function_clone(b->shader, new_func);
      break;
   }
   case nir_instr_type_intrinsic: {
      /* Reindex the offset of the printf intrinsic by the number of already
       * present printfs in the shader where functions are linked into.
       */
      if (state->printf_index_offset == 0)
         return false;

      nir_intrinsic_instr *intrin = nir_instr_as_intrinsic(instr);
      if (intrin->intrinsic != nir_intrinsic_printf)
         return false;

      nir_intrinsic_set_fmt_idx(intrin, nir_intrinsic_fmt_idx(intrin) + state->printf_index_offset);
      break;
   }
   default:
      break;
   }
   return true;
}

static bool
lower_call_function_impl(struct nir_builder *b,
                         nir_function *callee,
                         const nir_function_impl *impl,
                         struct lower_link_state *state)
{
   nir_function_impl *copy = nir_function_impl_clone(b->shader, impl);
   copy->function = callee;
   callee->impl = copy;

   return nir_function_instructions_pass(copy,
                                         lower_calls_vars_instr,
                                         nir_metadata_none,
                                         state);
}

static bool
function_link_pass(struct nir_builder *b,
                   nir_instr *instr,
                   void *cb_data)
{
   struct lower_link_state *state = cb_data;

   if (instr->type != nir_instr_type_call)
      return false;

   nir_call_instr *call = nir_instr_as_call(instr);
   nir_function *func = NULL;

   if (!call->callee->name)
      return false;

   if (call->callee->impl)
      return false;

   func = nir_shader_get_function_for_name(state->link_shader, call->callee->name);
   if (!func || !func->impl) {
      return false;
   }
   return lower_call_function_impl(b, call->callee,
                                   func->impl,
                                   state);
}

bool
nir_link_shader_functions(nir_shader *shader,
                          const nir_shader *link_shader)
{
   void *ra_ctx = ralloc_context(NULL);
   struct hash_table *copy_vars = _mesa_pointer_hash_table_create(ra_ctx);
   bool progress = false, overall_progress = false;

   struct lower_link_state state = {
      .shader_var_remap = copy_vars,
      .link_shader = link_shader,
      .printf_index_offset = shader->printf_info_count,
   };
   /* do progress passes inside the pass */
   do {
      progress = false;
      nir_foreach_function_impl(impl, shader) {
         bool this_progress = nir_function_instructions_pass(impl,
                                                             function_link_pass,
                                                             nir_metadata_none,
                                                             &state);
         if (this_progress)
            nir_index_ssa_defs(impl);
         progress |= this_progress;
      }
      overall_progress |= progress;
   } while (progress);

   if (overall_progress && link_shader->printf_info_count > 0) {
      shader->printf_info = reralloc(shader, shader->printf_info,
                                     u_printf_info,
                                     shader->printf_info_count +
                                        link_shader->printf_info_count);

      for (unsigned i = 0; i < link_shader->printf_info_count; i++) {
         const u_printf_info *src_info = &link_shader->printf_info[i];
         u_printf_info *dst_info = &shader->printf_info[shader->printf_info_count++];

         dst_info->num_args = src_info->num_args;
         dst_info->arg_sizes = ralloc_array(shader, unsigned, dst_info->num_args);
         memcpy(dst_info->arg_sizes, src_info->arg_sizes,
                sizeof(dst_info->arg_sizes[0]) * dst_info->num_args);

         dst_info->string_size = src_info->string_size;
         dst_info->strings = ralloc_memdup(shader, src_info->strings,
                                           dst_info->string_size);
      }
   }

   ralloc_free(ra_ctx);

   return overall_progress;
}

static void
nir_mark_used_functions(struct nir_function *func, struct set *used_funcs);

static bool
mark_used_pass_cb(struct nir_builder *b,
                  nir_instr *instr, void *data)
{
   struct set *used_funcs = data;
   if (instr->type != nir_instr_type_call)
      return false;
   nir_call_instr *call = nir_instr_as_call(instr);

   _mesa_set_add(used_funcs, call->callee);

   nir_mark_used_functions(call->callee, used_funcs);
   return true;
}

static void
nir_mark_used_functions(struct nir_function *func, struct set *used_funcs)
{
   if (func->impl) {
      nir_function_instructions_pass(func->impl,
                                     mark_used_pass_cb,
                                     nir_metadata_none,
                                     used_funcs);
   }
}

void
nir_cleanup_functions(nir_shader *nir)
{
   if (!nir->options->driver_functions) {
      nir_remove_non_entrypoints(nir);
      return;
   }

   struct set *used_funcs = _mesa_set_create(NULL, _mesa_hash_pointer,
                                             _mesa_key_pointer_equal);
   nir_foreach_entrypoint(func, nir) {
      _mesa_set_add(used_funcs, func);
      nir_mark_used_functions(func, used_funcs);
   }
   nir_foreach_function_safe(func, nir) {
      if (!_mesa_set_search(used_funcs, func))
         exec_node_remove(&func->node);
   }
   _mesa_set_destroy(used_funcs, NULL);
}

bool
nir_shader_fully_linked(const nir_shader *nir)
{
   bool res = true;
   struct set *used_funcs = _mesa_set_create(NULL, _mesa_hash_pointer,
                                             _mesa_key_pointer_equal);
   nir_foreach_entrypoint(func, nir) {
      _mesa_set_add(used_funcs, func);
      nir_mark_used_functions(func, used_funcs);
   }
   set_foreach(used_funcs, entry) {
      nir_function *func = (nir_function *)entry->key;
      if (!func->impl) {
         res = false;
         break;
      }
   }
   _mesa_set_destroy(used_funcs, NULL);
   return res;
}
