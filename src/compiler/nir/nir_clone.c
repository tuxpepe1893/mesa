/*
 * Copyright © 2015 Red Hat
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
#include "nir.h"
#include "nir_control_flow.h"
#include "nir_phi_builder.h"
#include "nir_xfb_info.h"

/* Secret Decoder Ring:
 *   clone_foo():
 *        Allocate and clone a foo.
 *   __clone_foo():
 *        Clone body of foo (ie. parent class, embedded struct, etc)
 */

typedef struct {
   /* True if we are cloning an entire shader. */
   bool global_clone;

   /* If true allows the clone operation to fall back to the original pointer
    * if no clone pointer is found in the remap table.  This allows us to
    * clone a loop body without having to add srcs from outside the loop to
    * the remap table. This is useful for loop unrolling.
    */
   bool allow_remap_fallback;

   /* maps orig ptr -> cloned ptr: */
   struct hash_table *remap_table;
   bool dense_def_remap;
   nir_def **defs;
   unsigned num_defs;

   /* List of phi sources. */
   struct list_head phi_srcs;

   /* new shader object, used as memctx for just about everything else: */
   nir_shader *ns;
   nir_function_impl *impl;

   bool oom;
} clone_state;

static bool
init_clone_state_checked(clone_state *state, struct hash_table *remap_table,
                         bool global, bool allow_remap_fallback)
{
   state->global_clone = global;
   state->allow_remap_fallback = allow_remap_fallback;
   state->dense_def_remap = !remap_table && !allow_remap_fallback;
   state->defs = NULL;
   state->num_defs = 0;
   state->oom = false;

   if (remap_table) {
      state->remap_table = remap_table;
   } else {
      state->remap_table = _mesa_pointer_hash_table_create(NULL);
      if (!state->remap_table) {
         state->oom = true;
         return false;
      }
   }

   list_inithead(&state->phi_srcs);
   return true;
}

static void
init_clone_state(clone_state *state, struct hash_table *remap_table,
                 bool global, bool allow_remap_fallback)
{
   if (unlikely(!init_clone_state_checked(state, remap_table, global,
                                          allow_remap_fallback)))
      abort();
}

static void
free_clone_state(clone_state *state)
{
   if (state->remap_table)
      _mesa_hash_table_destroy(state->remap_table, NULL);
   state->remap_table = NULL;
}

static inline void *
_lookup_ptr(clone_state *state, const void *ptr, bool global)
{
   struct hash_entry *entry;

   if (!ptr)
      return NULL;

   if (!state->global_clone && global)
      return (void *)ptr;

   if (unlikely(!state->remap_table)) {
      assert(state->allow_remap_fallback);
      return (void *)ptr;
   }

   entry = _mesa_hash_table_search(state->remap_table, ptr);
   if (!entry) {
      assert(state->allow_remap_fallback);
      return (void *)ptr;
   }

   return entry->data;
}

static void
add_remap(clone_state *state, void *nptr, const void *ptr)
{
   if (!_mesa_hash_table_insert(state->remap_table, ptr, nptr))
      state->oom = true;
}

static void *
remap_local(clone_state *state, const void *ptr)
{
   return _lookup_ptr(state, ptr, false);
}

static nir_def *
remap_def(clone_state *state, const nir_def *def)
{
   if (state->defs && def && def->index < state->num_defs) {
      nir_def *n = state->defs[def->index];
      if (n)
         return n;
   }
   return remap_local(state, def);
}

static void
add_def_remap(clone_state *state, nir_def *ndef, const nir_def *def)
{
   if (state->defs && def->index < state->num_defs) {
      assert(!state->defs[def->index]);
      state->defs[def->index] = ndef;
   } else if (likely(state->remap_table)) {
      add_remap(state, ndef, def);
   }
}

static void *
remap_global(clone_state *state, const void *ptr)
{
   return _lookup_ptr(state, ptr, true);
}

static nir_variable *
remap_var(clone_state *state, const nir_variable *var)
{
   return _lookup_ptr(state, var, nir_variable_is_global(var));
}

nir_constant *
nir_constant_clone(const nir_constant *c, void *mem_ctx)
{
   nir_constant *nc = ralloc(mem_ctx, nir_constant);
   if (!nc)
      return NULL;

   memcpy(nc->values, c->values, sizeof(nc->values));
   nc->is_null_constant = c->is_null_constant;
   nc->num_elements = c->num_elements;

   if (c->num_elements) {
      nc->elements = ralloc_array(nc, nir_constant *, c->num_elements);
      if (!nc->elements) {
         ralloc_free(nc);
         return NULL;
      }
      for (unsigned i = 0; i < c->num_elements; i++) {
         nc->elements[i] = nir_constant_clone(c->elements[i], nc);
         if (!nc->elements[i]) {
            ralloc_free(nc);
            return NULL;
         }
      }
   } else {
      nc->elements = NULL;
   }

   return nc;
}

/* NOTE: for cloning nir_variables, bypass nir_variable_create to avoid
 * having to deal with locals and globals separately:
 */
nir_variable *
nir_variable_clone(const nir_variable *var, nir_shader *shader)
{
   nir_variable *nvar = nir_variable_create_zeroed(shader);
   if (!nvar)
      return NULL;

   nvar->type = var->type;
   if (!nir_variable_set_name_checked(shader, nvar, var->name)) {
      nir_variable_destroy_detached(shader, nvar);
      return NULL;
   }
   nvar->data = var->data;
   nvar->num_state_slots = var->num_state_slots;
   if (var->num_state_slots) {
      nvar->state_slots = ralloc_array(shader, nir_state_slot, var->num_state_slots);
      if (!nvar->state_slots) {
         nir_variable_destroy_detached(shader, nvar);
         return NULL;
      }
      memcpy(nvar->state_slots, var->state_slots,
             var->num_state_slots * sizeof(nir_state_slot));
   }
   if (var->constant_initializer) {
      nvar->constant_initializer =
         nir_constant_clone(var->constant_initializer, shader);
      if (!nvar->constant_initializer) {
         nir_variable_destroy_detached(shader, nvar);
         return NULL;
      }
   }
   nvar->interface_type = var->interface_type;

   if (var->max_ifc_array_access) {
      nvar->max_ifc_array_access =
         rzalloc_array(shader, int, var->interface_type->length);
      if (!nvar->max_ifc_array_access) {
         nir_variable_destroy_detached(shader, nvar);
         return NULL;
      }
      memcpy(nvar->max_ifc_array_access, var->max_ifc_array_access,
             var->interface_type->length * sizeof(unsigned));
   }

   nvar->num_members = var->num_members;
   if (var->num_members) {
      nvar->members = ralloc_array(shader, struct nir_variable_data,
                                   var->num_members);
      if (!nvar->members) {
         nir_variable_destroy_detached(shader, nvar);
         return NULL;
      }
      memcpy(nvar->members, var->members,
             var->num_members * sizeof(*var->members));
   }

   return nvar;
}

static nir_variable *
clone_variable(clone_state *state, const nir_variable *var)
{
   nir_variable *nvar = nir_variable_clone(var, state->ns);
   if (!nvar) {
      state->oom = true;
      return NULL;
   }
   add_remap(state, nvar, var);
   if (state->oom) {
      nir_variable_destroy_detached(state->ns, nvar);
      return NULL;
   }

   return nvar;
}

/* clone list of nir_variable: */
static void
clone_var_list(clone_state *state, struct exec_list *dst,
               const struct exec_list *list)
{
   exec_list_make_empty(dst);
   foreach_list_typed(nir_variable, var, node, list) {
      nir_variable *nvar = clone_variable(state, var);
      if (!nvar || state->oom)
         return;
      exec_list_push_tail(dst, &nvar->node);
   }
}

static void
__clone_src(clone_state *state, void *ninstr_or_if,
            nir_src *nsrc, const nir_src *src)
{
   nsrc->ssa = remap_def(state, src->ssa);
}

static void
__clone_def(clone_state *state, nir_instr *ninstr,
            nir_def *ndef, const nir_def *def)
{
   nir_def_init(ninstr, ndef, def->num_components, def->bit_size);
   add_def_remap(state, ndef, def);
}

/* Returns a copy of the argument string that is owned by the new shader.
 * Uses remap_table avoid allocating multiple copies of the same string.
 */
static char *
clone_string(clone_state *state, const char *string)
{
   if (!string)
      return NULL;

   if (!state->remap_table) {
      char *cloned = ralloc_strdup(state->ns, string);
      if (!cloned)
         state->oom = true;
      return cloned;
   }

   struct hash_entry *entry = _mesa_hash_table_search(state->remap_table, string);
   if (entry)
      return entry->data;

   char *cloned = ralloc_strdup(state->ns, string);
   if (!cloned) {
      state->oom = true;
      return NULL;
   }
   if (!_mesa_hash_table_insert(state->remap_table, string, cloned)) {
      ralloc_free(cloned);
      state->oom = true;
      return NULL;
   }
   return cloned;
}

static void
clone_debug_info(clone_state *state, nir_instr *ninstr, const nir_instr *instr)
{
   if (likely(!state->ns->has_debug_info || !instr->has_debug_info))
      return;

   nir_instr_debug_info *ndebug_info = nir_instr_get_debug_info(ninstr);
   const nir_instr_debug_info *debug_info = nir_instr_get_debug_info((void *)instr);

   ndebug_info->filename = clone_string(state, debug_info->filename);
   if (state->oom)
      return;
   ndebug_info->variable_name = clone_string(state, debug_info->variable_name);
   if (state->oom)
      return;

   ndebug_info->line = debug_info->line;
   ndebug_info->column = debug_info->column;
   ndebug_info->spirv_offset = debug_info->spirv_offset;
   ndebug_info->nir_line = debug_info->nir_line;
}

static nir_alu_instr *
clone_alu(clone_state *state, const nir_alu_instr *alu)
{
   nir_alu_instr *nalu = nir_alu_instr_create(state->ns, alu->op);
   if (!nalu) {
      state->oom = true;
      return NULL;
   }
   clone_debug_info(state, &nalu->instr, &alu->instr);
   if (state->oom) {
      nir_instr_destroy_detached(&nalu->instr);
      return NULL;
   }
   nalu->fp_math_ctrl = alu->fp_math_ctrl;
   nalu->no_signed_wrap = alu->no_signed_wrap;
   nalu->no_unsigned_wrap = alu->no_unsigned_wrap;

   __clone_def(state, &nalu->instr, &nalu->def, &alu->def);
   if (state->oom) {
      nir_instr_destroy_detached(&nalu->instr);
      return NULL;
   }

   for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; i++) {
      __clone_src(state, &nalu->instr, &nalu->src[i].src, &alu->src[i].src);
      memcpy(nalu->src[i].swizzle, alu->src[i].swizzle,
             sizeof(nalu->src[i].swizzle));
   }

   return nalu;
}

nir_alu_instr *
nir_alu_instr_clone(nir_shader *shader, const nir_alu_instr *orig)
{
   clone_state state = {
      .allow_remap_fallback = true,
      .ns = shader,
   };
   return clone_alu(&state, orig);
}

static nir_deref_instr *
clone_deref_instr(clone_state *state, const nir_deref_instr *deref)
{
   nir_deref_instr *nderef =
      nir_deref_instr_create(state->ns, deref->deref_type);
   if (!nderef) {
      state->oom = true;
      return NULL;
   }
   clone_debug_info(state, &nderef->instr, &deref->instr);
   if (state->oom) {
      nir_instr_destroy_detached(&nderef->instr);
      return NULL;
   }

   __clone_def(state, &nderef->instr, &nderef->def, &deref->def);
   if (state->oom) {
      nir_instr_destroy_detached(&nderef->instr);
      return NULL;
   }

   nderef->modes = deref->modes;
   nderef->type = deref->type;

   if (deref->deref_type == nir_deref_type_var) {
      nderef->var = remap_var(state, deref->var);
      return nderef;
   }

   __clone_src(state, &nderef->instr, &nderef->parent, &deref->parent);

   switch (deref->deref_type) {
   case nir_deref_type_struct:
      nderef->strct.index = deref->strct.index;
      break;

   case nir_deref_type_array:
   case nir_deref_type_ptr_as_array:
      __clone_src(state, &nderef->instr,
                  &nderef->arr.index, &deref->arr.index);
      nderef->arr.in_bounds = deref->arr.in_bounds;
      break;

   case nir_deref_type_array_wildcard:
      /* Nothing to do */
      break;

   case nir_deref_type_cast:
      nderef->cast.ptr_stride = deref->cast.ptr_stride;
      nderef->cast.align_mul = deref->cast.align_mul;
      nderef->cast.align_offset = deref->cast.align_offset;
      break;

   default:
      UNREACHABLE("Invalid instruction deref type");
   }

   return nderef;
}

static nir_intrinsic_instr *
clone_intrinsic(clone_state *state, const nir_intrinsic_instr *itr)
{
   nir_intrinsic_instr *nitr =
      nir_intrinsic_instr_create(state->ns, itr->intrinsic);
   if (!nitr) {
      state->oom = true;
      return NULL;
   }
   clone_debug_info(state, &nitr->instr, &itr->instr);
   if (state->oom) {
      nir_instr_destroy_detached(&nitr->instr);
      return NULL;
   }

   unsigned num_srcs = nir_intrinsic_infos[itr->intrinsic].num_srcs;

   if (nir_intrinsic_infos[itr->intrinsic].has_dest) {
      __clone_def(state, &nitr->instr, &nitr->def, &itr->def);
      if (state->oom) {
         nir_instr_destroy_detached(&nitr->instr);
         return NULL;
      }
   }

   nitr->num_components = itr->num_components;
   memcpy(nitr->const_index, itr->const_index, sizeof(nitr->const_index));
   if (itr->name) {
      nitr->name = ralloc_strdup(state->ns, itr->name);
      if (!nitr->name) {
         nir_instr_destroy_detached(&nitr->instr);
         state->oom = true;
         return NULL;
      }
   }

   for (unsigned i = 0; i < num_srcs; i++)
      __clone_src(state, &nitr->instr, &nitr->src[i], &itr->src[i]);

   return nitr;
}

static nir_load_const_instr *
clone_load_const(clone_state *state, const nir_load_const_instr *lc)
{
   nir_load_const_instr *nlc =
      nir_load_const_instr_create(state->ns, lc->def.num_components,
                                  lc->def.bit_size);
   if (!nlc) {
      state->oom = true;
      return NULL;
   }
   clone_debug_info(state, &nlc->instr, &lc->instr);
   if (state->oom) {
      nir_instr_destroy_detached(&nlc->instr);
      return NULL;
   }

   memcpy(&nlc->value, &lc->value, sizeof(*nlc->value) * lc->def.num_components);

   add_def_remap(state, &nlc->def, &lc->def);
   if (state->oom) {
      nir_instr_destroy_detached(&nlc->instr);
      return NULL;
   }

   return nlc;
}

static nir_undef_instr *
clone_ssa_undef(clone_state *state, const nir_undef_instr *sa)
{
   nir_undef_instr *nsa =
      nir_undef_instr_create(state->ns, sa->def.num_components,
                             sa->def.bit_size);
   if (!nsa) {
      state->oom = true;
      return NULL;
   }
   clone_debug_info(state, &nsa->instr, &sa->instr);
   if (state->oom) {
      nir_instr_destroy_detached(&nsa->instr);
      return NULL;
   }

   add_def_remap(state, &nsa->def, &sa->def);
   if (state->oom) {
      nir_instr_destroy_detached(&nsa->instr);
      return NULL;
   }

   return nsa;
}

static nir_tex_instr *
clone_tex(clone_state *state, const nir_tex_instr *tex)
{
   nir_tex_instr *ntex = nir_tex_instr_create(state->ns, tex->num_srcs);
   if (!ntex) {
      state->oom = true;
      return NULL;
   }
   clone_debug_info(state, &ntex->instr, &tex->instr);
   if (state->oom) {
      nir_instr_destroy_detached(&ntex->instr);
      return NULL;
   }

   ntex->sampler_dim = tex->sampler_dim;
   ntex->dest_type = tex->dest_type;
   ntex->op = tex->op;
   __clone_def(state, &ntex->instr, &ntex->def, &tex->def);
   if (state->oom) {
      nir_instr_destroy_detached(&ntex->instr);
      return NULL;
   }
   for (unsigned i = 0; i < ntex->num_srcs; i++) {
      ntex->src[i].src_type = tex->src[i].src_type;
      __clone_src(state, &ntex->instr, &ntex->src[i].src, &tex->src[i].src);
   }
   ntex->coord_components = tex->coord_components;
   ntex->is_array = tex->is_array;
   ntex->array_is_lowered_cube = tex->array_is_lowered_cube;
   ntex->is_shadow = tex->is_shadow;
   ntex->is_new_style_shadow = tex->is_new_style_shadow;
   ntex->is_sparse = tex->is_sparse;
   ntex->component = tex->component;
   memcpy(ntex->tg4_offsets, tex->tg4_offsets, sizeof(ntex->tg4_offsets));

   ntex->texture_index = tex->texture_index;
   ntex->sampler_index = tex->sampler_index;
   ntex->can_speculate = tex->can_speculate;

   ntex->texture_array_size = tex->texture_array_size;
   ntex->input_attachment_index = tex->input_attachment_index;
   ntex->input_attachment_depth = tex->input_attachment_depth;
   ntex->input_attachment_stencil = tex->input_attachment_stencil;

   ntex->texture_non_uniform = tex->texture_non_uniform;
   ntex->sampler_non_uniform = tex->sampler_non_uniform;
   ntex->embedded_sampler = tex->embedded_sampler;

   ntex->backend_flags = tex->backend_flags;

   return ntex;
}

static nir_phi_instr *
clone_phi(clone_state *state, const nir_phi_instr *phi, nir_block *nblk)
{
   nir_phi_instr *nphi = nir_phi_instr_create(state->ns);
   if (!nphi) {
      state->oom = true;
      return NULL;
   }
   clone_debug_info(state, &nphi->instr, &phi->instr);
   if (state->oom) {
      nir_instr_destroy_detached(&nphi->instr);
      return NULL;
   }

   __clone_def(state, &nphi->instr, &nphi->def, &phi->def);
   if (state->oom) {
      nir_instr_destroy_detached(&nphi->instr);
      return NULL;
   }

   /* Cloning a phi node is a bit different from other instructions.  The
    * sources of phi instructions are the only time where we can use an SSA
    * def before it is defined.  In order to handle this, we just copy over
    * the sources from the old phi instruction directly and then fix them up
    * in a second pass once all the instrutions in the function have been
    * properly cloned.
    *
    * In order to ensure that the copied sources (which are the same as the
    * old phi instruction's sources for now) don't get inserted into the old
    * shader's use-def lists, we have to add the phi instruction *before* we
    * set up its sources.
    */
   nir_instr_insert_after_block(nblk, &nphi->instr);

   nir_foreach_phi_src(src, phi) {
      nir_phi_src *nsrc =
         nir_phi_instr_add_src_checked(nphi, src->pred, src->src.ssa);
      if (!nsrc) {
         state->oom = true;
         return NULL;
      }

      /* Stash it in the list of phi sources.  We'll walk this list and fix up
       * sources at the very end of clone_function_impl.
       */
      list_add(&nsrc->src.use_link, &state->phi_srcs);
   }

   return nphi;
}

static nir_jump_instr *
clone_jump(clone_state *state, const nir_jump_instr *jmp)
{
   /* These aren't handled because they require special block linking */
   assert(jmp->type != nir_jump_goto && jmp->type != nir_jump_goto_if);

   nir_jump_instr *njmp = nir_jump_instr_create(state->ns, jmp->type);
   if (!njmp) {
      state->oom = true;
      return NULL;
   }
   clone_debug_info(state, &njmp->instr, &jmp->instr);
   if (state->oom) {
      nir_instr_destroy_detached(&njmp->instr);
      return NULL;
   }

   return njmp;
}

static nir_call_instr *
clone_call(clone_state *state, const nir_call_instr *call)
{
   nir_function *ncallee = remap_global(state, call->callee);
   nir_call_instr *ncall = nir_call_instr_create(state->ns, ncallee);
   if (!ncall) {
      state->oom = true;
      return NULL;
   }
   clone_debug_info(state, &ncall->instr, &call->instr);
   if (state->oom) {
      nir_instr_destroy_detached(&ncall->instr);
      return NULL;
   }

   for (unsigned i = 0; i < ncall->num_params; i++)
      __clone_src(state, ncall, &ncall->params[i], &call->params[i]);
   if (call->indirect_callee.ssa)
      __clone_src(state, ncall, &ncall->indirect_callee, &call->indirect_callee);

   return ncall;
}

static nir_cmat_call_instr *
clone_cmat_call(clone_state *state, const nir_cmat_call_instr *call)
{
   nir_function *ncallee = remap_global(state, call->callee);
   nir_function *decode_vec = remap_global(state, call->decode_vec_fn);
   nir_cmat_call_instr *ncall = nir_cmat_call_instr_create(state->ns, call->op,
                                                           ncallee, decode_vec);
   if (!ncall) {
      state->oom = true;
      return NULL;
   }
   clone_debug_info(state, &ncall->instr, &call->instr);
   if (state->oom) {
      nir_instr_destroy_detached(&ncall->instr);
      return NULL;
   }

   for (unsigned i = 0; i < ncall->num_params; i++)
      __clone_src(state, ncall, &ncall->params[i], &call->params[i]);
   memcpy(ncall->const_index, call->const_index, sizeof(ncall->const_index));
   return ncall;
}

static nir_instr *
clone_instr(clone_state *state, const nir_instr *instr)
{
   switch (instr->type) {
   case nir_instr_type_alu: {
      nir_alu_instr *n = clone_alu(state, nir_instr_as_alu(instr));
      return n ? &n->instr : NULL;
   }
   case nir_instr_type_deref: {
      nir_deref_instr *n = clone_deref_instr(state, nir_instr_as_deref(instr));
      return n ? &n->instr : NULL;
   }
   case nir_instr_type_intrinsic: {
      nir_intrinsic_instr *n = clone_intrinsic(state, nir_instr_as_intrinsic(instr));
      return n ? &n->instr : NULL;
   }
   case nir_instr_type_load_const: {
      nir_load_const_instr *n = clone_load_const(state, nir_instr_as_load_const(instr));
      return n ? &n->instr : NULL;
   }
   case nir_instr_type_undef: {
      nir_undef_instr *n = clone_ssa_undef(state, nir_instr_as_undef(instr));
      return n ? &n->instr : NULL;
   }
   case nir_instr_type_tex: {
      nir_tex_instr *n = clone_tex(state, nir_instr_as_tex(instr));
      return n ? &n->instr : NULL;
   }
   case nir_instr_type_phi:
      UNREACHABLE("Cannot clone phis with clone_instr");
   case nir_instr_type_jump: {
      nir_jump_instr *n = clone_jump(state, nir_instr_as_jump(instr));
      return n ? &n->instr : NULL;
   }
   case nir_instr_type_call: {
      nir_call_instr *n = clone_call(state, nir_instr_as_call(instr));
      return n ? &n->instr : NULL;
   }
   case nir_instr_type_cmat_call: {
      nir_cmat_call_instr *n = clone_cmat_call(state, nir_instr_as_cmat_call(instr));
      return n ? &n->instr : NULL;
   }
   default:
      UNREACHABLE("bad instr type");
      return NULL;
   }
}

nir_instr *
nir_instr_clone(nir_shader *shader, const nir_instr *orig)
{
   clone_state state = {
      .allow_remap_fallback = true,
      .ns = shader,
   };
   nir_instr *ret = clone_instr(&state, orig);
   if (state.oom) {
      nir_instr_destroy_detached(ret);
      return NULL;
   }
   return ret;
}

nir_instr *
nir_instr_clone_deep(nir_shader *shader, const nir_instr *orig,
                     struct hash_table *remap_table)
{
   clone_state state = {
      .allow_remap_fallback = true,
      .ns = shader,
      .remap_table = remap_table,
   };
   nir_instr *ret = clone_instr(&state, orig);
   if (state.oom) {
      nir_instr_destroy_detached(ret);
      return NULL;
   }
   return ret;
}

static nir_block *
clone_block(clone_state *state, struct exec_list *cf_list, const nir_block *blk)
{
   /* Don't actually create a new block.  Just use the one from the tail of
    * the list.  NIR guarantees that the tail of the list is a block and that
    * no two blocks are side-by-side in the IR;  It should be empty.
    */
   nir_block *nblk =
      exec_node_data(nir_block, exec_list_get_tail(cf_list), cf_node.node);
   assert(nblk->cf_node.type == nir_cf_node_block);
   assert(exec_list_is_empty(&nblk->instr_list));

   assert(nblk->impl == state->impl);
   /* We need this for phi sources */
   add_remap(state, nblk, blk);
   if (state->oom)
      return NULL;

   nir_foreach_instr(instr, blk) {
      if (instr->type == nir_instr_type_phi) {
         /* Phi instructions are a bit of a special case when cloning because
          * we don't want inserting the instruction to automatically handle
          * use/defs for us.  Instead, we need to wait until all the
          * blocks/instructions are in so that we can set their sources up.
          */
         if (!clone_phi(state, nir_instr_as_phi(instr), nblk) || state->oom)
            return NULL;
      } else {
         nir_instr *ninstr = clone_instr(state, instr);
         if (!ninstr || state->oom) {
            nir_instr_destroy_detached(ninstr);
            return NULL;
         }
         nir_instr_insert_after_block(nblk, ninstr);
      }
   }

   return nblk;
}

static void
clone_cf_list(clone_state *state, struct exec_list *dst,
              const struct exec_list *list);

/* A clone always inserts at the end of its current block. Each inserted
 * node needs one split block, whose final predecessor count is known from
 * the original CFG. Avoid reserving the maximum fan-in for every block. */
static bool
reserve_predecessors(nir_block *block, unsigned count)
{
   return count <= UINT_MAX / sizeof(nir_block *) &&
          util_dynarray_ensure_cap(&block->predecessors,
                                   count * (unsigned)sizeof(nir_block *));
}

static nir_block *
prepare_clone_block(clone_state *state, const nir_block *source)
{
   nir_block *block = nir_block_create(state->impl);
   if (!block || !reserve_predecessors(block, nir_block_num_preds(source))) {
      ralloc_free(block);
      state->oom = true;
      return NULL;
   }
   return block;
}

static nir_if *
clone_if(clone_state *state, struct exec_list *cf_list, const nir_if *i)
{
   nir_if *ni = nir_if_create(state->impl);
   if (!ni) {
      state->oom = true;
      return NULL;
   }
   ni->control = i->control;

   __clone_src(state, ni, &ni->condition, &i->condition);

   nir_block *after = prepare_clone_block(
      state, nir_cf_node_as_block(nir_cf_node_next((nir_cf_node *)&i->cf_node)));
   if (!after) {
      nir_if_destroy_detached(ni);
      return NULL;
   }
   nir_cf_block_pool pool = {.blocks = &after, .count = 1};
   nir_cf_node_insert_end_with_pool(cf_list, &ni->cf_node, &pool);

   clone_cf_list(state, &ni->then_list, &i->then_list);
   if (state->oom)
      return NULL;
   clone_cf_list(state, &ni->else_list, &i->else_list);
   if (state->oom)
      return NULL;

   return ni;
}

static nir_loop *
clone_loop(clone_state *state, struct exec_list *cf_list, const nir_loop *loop)
{
   nir_loop *nloop = nir_loop_create(state->impl);
   if (!nloop) {
      state->oom = true;
      return NULL;
   }
   unsigned header_preds =
      nir_block_num_preds(nir_loop_first_block((nir_loop *)loop));
   if (nir_loop_has_continue_construct(loop)) {
      /* Continue edges target the header until the continue construct is
       * attached. Keep one additional slot for the preheader. */
      unsigned cont_preds =
         nir_block_num_preds(nir_loop_first_continue_block((nir_loop *)loop));
      header_preds = MAX2(header_preds, cont_preds + 1);
   }
   nir_block *after = prepare_clone_block(
      state, nir_cf_node_as_block(nir_cf_node_next((nir_cf_node *)&loop->cf_node)));
   if (!after || !reserve_predecessors(nir_loop_first_block(nloop), header_preds)) {
      ralloc_free(after);
      nir_loop_destroy_detached(nloop);
      state->oom = true;
      return NULL;
   }
   nloop->control = loop->control;
   nloop->partially_unrolled = loop->partially_unrolled;
   nloop->do_while = loop->do_while;

   nir_cf_block_pool pool = {.blocks = &after, .count = 1};
   nir_cf_node_insert_end_with_pool(cf_list, &nloop->cf_node, &pool);

   clone_cf_list(state, &nloop->body, &loop->body);
   if (state->oom)
      return NULL;
   if (nir_loop_has_continue_construct(loop)) {
      nir_block *cont = prepare_clone_block(
         state, nir_loop_first_continue_block((nir_loop *)loop));
      if (!cont)
         return NULL;
      nir_cf_block_pool cont_pool = {.blocks = &cont, .count = 1};
      nir_loop_add_continue_construct_with_pool(nloop, &cont_pool);
      clone_cf_list(state, &nloop->continue_list, &loop->continue_list);
      if (state->oom)
         return NULL;
   }

   return nloop;
}

/* clone list of nir_cf_node: */
static void
clone_cf_list(clone_state *state, struct exec_list *dst,
              const struct exec_list *list)
{
   foreach_list_typed(nir_cf_node, cf, node, list) {
      if (state->oom)
         return;
      switch (cf->type) {
      case nir_cf_node_block:
         clone_block(state, dst, nir_cf_node_as_block(cf));
         break;
      case nir_cf_node_if:
         clone_if(state, dst, nir_cf_node_as_if(cf));
         break;
      case nir_cf_node_loop:
         clone_loop(state, dst, nir_cf_node_as_loop(cf));
         break;
      default:
         UNREACHABLE("bad cf type");
      }
   }
}

/* After we've cloned almost everything, we have to walk the list of phi
 * sources and fix them up.  Thanks to loops, the block and SSA value for a
 * phi source may not be defined when we first encounter it.  Instead, we
 * add it to the phi_srcs list and we fix it up here.
 */
static void
fixup_phi_srcs(clone_state *state)
{
   list_for_each_entry_safe(nir_phi_src, src, &state->phi_srcs, src.use_link) {
      src->pred = remap_local(state, src->pred);

      /* Remove from this list */
      list_del(&src->src.use_link);

      src->src.ssa = remap_def(state, src->src.ssa);
      list_addtail(&src->src.use_link, &src->src.ssa->uses);
   }
   assert(list_is_empty(&state->phi_srcs));
}

static bool
discard_clone_src(nir_src *src, void *data)
{
   if (src->ssa)
      list_del(&src->use_link);
   return true;
}

/* Unlike nir_cf_delete(), this must never synthesize undefs. No definition
 * of an unpublished clone can have users outside the clone. Remove uses of
 * external defs and any jump edges before abandoning the partial tree to
 * the shader's next sweep. Pending phi sources are linked to state.phi_srcs.
 */
static void
discard_clone_list(struct exec_list *list)
{
   foreach_list_typed(nir_cf_node, node, node, list) {
      switch (node->type) {
      case nir_cf_node_block: {
         nir_block *block = nir_cf_node_as_block(node);
         nir_foreach_instr(instr, block)
            nir_foreach_src(instr, discard_clone_src, NULL);
         for (unsigned i = 0; i < ARRAY_SIZE(block->successors); i++) {
            if (block->successors[i])
               nir_block_remove_pred(block->successors[i], block);
         }
         break;
      }
      case nir_cf_node_if: {
         nir_if *nif = nir_cf_node_as_if(node);
         discard_clone_src(&nif->condition, NULL);
         discard_clone_list(&nif->then_list);
         discard_clone_list(&nif->else_list);
         break;
      }
      case nir_cf_node_loop: {
         nir_loop *loop = nir_cf_node_as_loop(node);
         discard_clone_list(&loop->body);
         discard_clone_list(&loop->continue_list);
         break;
      }
      default:
         UNREACHABLE("Invalid cloned control flow");
      }
   }
   exec_list_make_empty(list);
}

bool
nir_cf_list_clone_checked(nir_cf_list *dst, nir_cf_list *src,
                          nir_cf_node *parent, struct hash_table *remap_table)
{
   exec_list_make_empty(&dst->list);
   dst->impl = src->impl;

   if (exec_list_is_empty(&src->list))
      return true;

   clone_state state;
   if (!init_clone_state_checked(&state, remap_table, false, true))
      return false;

   state.ns = src->impl->function->shader;
   state.impl = dst->impl;
   unsigned ssa_alloc = dst->impl->ssa_alloc;

   /* Control-flow lists always start and end with a block. */
   nir_block *nblk = nir_block_create(dst->impl);
   if (nblk) {
      nblk->cf_node.parent = parent;
      exec_list_push_tail(&dst->list, &nblk->cf_node.node);
      clone_cf_list(&state, &dst->list, &src->list);
      if (state.oom) {
         discard_clone_list(&dst->list);
         dst->impl->ssa_alloc = ssa_alloc;
      } else {
         fixup_phi_srcs(&state);
      }
   }

   if (!remap_table)
      free_clone_state(&state);
   return nblk && !state.oom;
}

void
nir_cf_list_clone(nir_cf_list *dst, nir_cf_list *src, nir_cf_node *parent,
                  struct hash_table *remap_table)
{
   /* Existing callers have no error channel and can delete the original
    * immediately after reinsertion. Never publish an incomplete copy. */
   if (unlikely(!nir_cf_list_clone_checked(dst, src, parent, remap_table)))
      abort();
}

static bool
count_clone_def(nir_def *def, void *data)
{
   ++*(uint64_t *)data;
   return true;
}

static nir_function_impl *
clone_function_impl(clone_state *state, const nir_function_impl *fi)
{
   nir_function_impl *nfi = nir_function_impl_create_bare(state->ns);
   if (!nfi) {
      state->oom = true;
      return NULL;
   }

   if (!reserve_predecessors(nfi->end_block, nir_block_num_preds(fi->end_block))) {
      ralloc_free(nfi);
      state->oom = true;
      return NULL;
   }

   state->impl = nfi;
   assert(!state->defs);
   if (state->dense_def_remap && fi->ssa_alloc) {
      uint64_t num_defs = 0, num_blocks = 0;
      nir_foreach_block_unstructured(block, (nir_function_impl *)fi) {
         num_blocks++;
         nir_foreach_instr(instr, block)
            nir_foreach_def(instr, count_clone_def, &num_defs);
      }
      uint64_t capacity_bytes = _mesa_hash_table_entry_capacity_bytes(
         num_defs + num_blocks + exec_list_length(&fi->locals));
      if (num_defs && capacity_bytes &&
          (uint64_t)fi->ssa_alloc * sizeof(*state->defs) <= capacity_bytes) {
         state->num_defs = fi->ssa_alloc;
         state->defs = calloc(fi->ssa_alloc, sizeof(*state->defs));
         if (!state->defs)
            state->num_defs = 0;
      }
   }
   if (fi->preamble)
      nfi->preamble = remap_global(state, fi->preamble);

   clone_var_list(state, &nfi->locals, &fi->locals);

   assert(list_is_empty(&state->phi_srcs));

   if (!state->oom)
      clone_cf_list(state, &nfi->body, &fi->body);

   if (state->oom) {
      list_inithead(&state->phi_srcs);
      free(state->defs);
      state->defs = NULL;
      state->num_defs = 0;
      nir_function_impl_destroy_detached(state->ns, nfi);
      return NULL;
   }

   fixup_phi_srcs(state);
   free(state->defs);
   state->defs = NULL;
   state->num_defs = 0;

   /* All metadata is invalidated in the cloning process */
   nfi->valid_metadata = 0;

   return nfi;
}

nir_function_impl *
nir_function_impl_clone_checked(nir_shader *shader,
                                const nir_function_impl *fi)
{
   clone_state state;
   if (!init_clone_state_checked(&state, NULL, false, false))
      return NULL;

   state.ns = shader;

   nir_function_impl *nfi = clone_function_impl(&state, fi);
   free_clone_state(&state);
   return nfi;
}

nir_function_impl *
nir_function_impl_clone_remap_globals(nir_shader *shader,
                                      const nir_function_impl *fi,
                                      struct hash_table *remap_table)
{
   clone_state state;
   init_clone_state(&state, remap_table, !!remap_table, false);

   state.ns = shader;

   nir_function_impl *nfi = clone_function_impl(&state, fi);

   if (!remap_table)
      free_clone_state(&state);

   if (unlikely(!nfi))
      abort();

   return nfi;
}

nir_function_impl *
nir_function_impl_clone(nir_shader *shader, const nir_function_impl *fi)
{
   return nir_function_impl_clone_remap_globals(shader, fi, NULL);
}

nir_function *
nir_function_clone_checked(nir_shader *ns, const nir_function *fxn)
{
   nir_function *nfxn = nir_function_create(ns, fxn->name);
   if (!nfxn)
      return NULL;

   nfxn->num_params = fxn->num_params;
   if (fxn->num_params) {
      nfxn->params = ralloc_array(ns, nir_parameter, fxn->num_params);
      if (!nfxn->params) {
         exec_node_remove(&nfxn->node);
         ralloc_free(nfxn);
         return NULL;
      }
      memcpy(nfxn->params, fxn->params, sizeof(nir_parameter) * fxn->num_params);

      for (unsigned i = 0; i < fxn->num_params; ++i) {
         if (fxn->params[i].name) {
            nfxn->params[i].name = ralloc_strdup(ns, fxn->params[i].name);
            if (!nfxn->params[i].name) {
               for (unsigned j = 0; j < i; ++j)
                  ralloc_free((void *)nfxn->params[j].name);
               ralloc_free(nfxn->params);
               exec_node_remove(&nfxn->node);
               ralloc_free(nfxn);
               return NULL;
            }
         }
      }
   }
   nfxn->is_entrypoint = fxn->is_entrypoint;
   nfxn->cmat_call = fxn->cmat_call;
   nfxn->cmat_decode_stride = fxn->cmat_decode_stride;
   nfxn->is_preamble = fxn->is_preamble;
   nfxn->should_inline = fxn->should_inline;
   nfxn->dont_inline = fxn->dont_inline;
   nfxn->is_subroutine = fxn->is_subroutine;
   nfxn->driver_attributes = fxn->driver_attributes;
   nfxn->is_tmp_globals_wrapper = fxn->is_tmp_globals_wrapper;
   nfxn->num_subroutine_types = fxn->num_subroutine_types;
   nfxn->subroutine_index = fxn->subroutine_index;
   nfxn->workgroup_size[0] = fxn->workgroup_size[0];
   nfxn->workgroup_size[1] = fxn->workgroup_size[1];
   nfxn->workgroup_size[2] = fxn->workgroup_size[2];
   if (fxn->num_subroutine_types) {
      nfxn->subroutine_types = ralloc_array(ns, const struct glsl_type *,
                                            fxn->num_subroutine_types);
      if (!nfxn->subroutine_types) {
         for (unsigned j = 0; j < fxn->num_params; ++j)
            ralloc_free((void *)nfxn->params[j].name);
         ralloc_free(nfxn->params);
         exec_node_remove(&nfxn->node);
         ralloc_free(nfxn);
         return NULL;
      }
      for (unsigned i = 0; i < fxn->num_subroutine_types; i++) {
         nfxn->subroutine_types[i] = fxn->subroutine_types[i];
      }
   }

   /* At first glance, it looks like we should clone the function_impl here.
    * However, call instructions need to be able to reference at least the
    * function and those will get processed as we clone the function_impls.
    * We stop here and do function_impls as a second pass.
    */
   return nfxn;
}

nir_function *
nir_function_clone(nir_shader *ns, const nir_function *fxn)
{
   nir_function *nfxn = nir_function_clone_checked(ns, fxn);
   if (unlikely(!nfxn))
      abort();
   return nfxn;
}

static nir_function *
clone_function(clone_state *state, const nir_function *fxn, nir_shader *ns)
{
   assert(ns == state->ns);

   nir_function *nfxn = nir_function_clone_checked(ns, fxn);
   if (!nfxn) {
      state->oom = true;
      return NULL;
   }
   /* Needed for call instructions */
   add_remap(state, nfxn, fxn);
   return nfxn;
}

static u_printf_info *
clone_printf_info(void *mem_ctx, const nir_shader *s)
{
   u_printf_info *infos = ralloc_array(mem_ctx, u_printf_info, s->printf_info_count);
   if (!infos)
      return NULL;

   for (unsigned i = 0; i < s->printf_info_count; i++) {
      const u_printf_info *src_info = &s->printf_info[i];

      infos[i].num_args = src_info->num_args;
      infos[i].arg_sizes = ralloc_memdup(mem_ctx, src_info->arg_sizes,
                                         sizeof(infos[i].arg_sizes[0]) * src_info->num_args);

      infos[i].string_size = src_info->string_size;
      infos[i].strings = ralloc_memdup(mem_ctx, src_info->strings,
                                       src_info->string_size);
      if (!infos[i].arg_sizes || !infos[i].strings)
         return NULL;
   }

   return infos;
}

nir_shader *
nir_shader_clone(void *mem_ctx, const nir_shader *s)
{
   clone_state state;
   if (!init_clone_state_checked(&state, NULL, true, false))
      return NULL;

   nir_shader *ns = nir_shader_create(mem_ctx, s->info.stage, s->options);
   state.ns = ns;
   if (!ns)
      goto fail;

   ns->has_debug_info = s->has_debug_info;

   clone_var_list(&state, &ns->variables, &s->variables);
   if (state.oom)
      goto fail;

   /* Go through and clone functions */
   foreach_list_typed(nir_function, fxn, node, &s->functions) {
      if (!clone_function(&state, fxn, ns) || state.oom)
         goto fail;
   }

   /* Only after all functions are cloned can we clone the actual function
    * implementations.  This is because nir_call_instrs and preambles need to
    * reference the functions of other functions and we don't know what order
    * the functions will have in the list.
    */
   nir_foreach_function_with_impl(fxn, impl, s) {
      nir_function *nfxn = remap_global(&state, fxn);
      nir_function_impl *copy = clone_function_impl(&state, impl);
      if (!copy)
         goto fail;
      nir_function_set_impl(nfxn, copy);
   }

   ns->info = s->info;
   ns->info.name = ralloc_strdup(ns, ns->info.name);
   if (ns->info.label)
      ns->info.label = ralloc_strdup(ns, ns->info.label);
   ns->info.spec = ralloc_strdup(ns, ns->info.spec);
   if ((s->info.name && !ns->info.name) ||
       (s->info.label && !ns->info.label) ||
       (s->info.spec && !ns->info.spec))
      goto fail;

   ns->num_inputs = s->num_inputs;
   ns->num_uniforms = s->num_uniforms;
   ns->num_outputs = s->num_outputs;
   ns->scratch_size = s->scratch_size;

   ns->constant_data_size = s->constant_data_size;
   if (s->constant_data_size > 0) {
      ns->constant_data = ralloc_memdup(ns, s->constant_data,
                                        s->constant_data_size);
      if (!ns->constant_data)
         goto fail;
   }

   if (s->xfb_info) {
      size_t size = nir_xfb_info_size(s->xfb_info->output_count);
      ns->xfb_info = ralloc_memdup(ns, s->xfb_info, size);
      if (!ns->xfb_info)
         goto fail;
   }

   if (s->printf_info_count > 0) {
      ns->printf_info = clone_printf_info(ns, s);
      if (!ns->printf_info)
         goto fail;
      ns->printf_info_count = s->printf_info_count;
   }

   free_clone_state(&state);

   return ns;

fail:
   free_clone_state(&state);
   ralloc_free(ns);
   return NULL;
}

/** Overwrites dst and replaces its contents with src
 *
 * Everything ralloc parented to dst and src itself (but not its children)
 * will be freed.
 *
 * This should only be used by test code which needs to swap out shaders with
 * a cloned or deserialized version.
 */
void
nir_shader_replace(nir_shader *dst, nir_shader *src)
{
   /* Delete all of dest's ralloc children */
   void *dead_ctx = ralloc_context(NULL);
   ralloc_adopt(dead_ctx, dst);
   ralloc_free(dead_ctx);

   /* Re-parent all of src's ralloc children to dst */
   ralloc_adopt(dst, src);

   memcpy(dst, src, sizeof(*dst));

   /* We have to move all the linked lists over separately because we need the
    * pointers in the list elements to point to the lists in dst and not src.
    */
   exec_list_move_nodes_to(&src->variables, &dst->variables);

   /* Now move the functions over.  This takes a tiny bit more work */
   exec_list_move_nodes_to(&src->functions, &dst->functions);
   nir_foreach_function(function, dst)
      function->shader = dst;

   ralloc_free(src);
}
