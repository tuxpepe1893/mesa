/*
 * Copyright © 2025 Red Hat Inc.
 * SPDX-License-Identifier: MIT
 */

#include "nir.h"
#include "nir_deref.h"
#include "nir_builder.h"

/*
 * Lower flexible size cooperative matrix operations down to operations at the supported granularity.
 */
struct split_box {
   unsigned outer_rows;
   unsigned outer_cols;
};

struct split_mat {
   struct split_box box;
   const struct glsl_type *new_type;
   nir_variable **split_vars;
   bool used;
};

struct split_info {
   struct hash_table *split_mats;
   nir_deref_instr **reduce_temp_derefs;
   nir_deref_instr **deref_scratch;
   struct util_dynarray split_temp_vars;
   unsigned split_temp_idx;
   struct util_dynarray per_elem_calls;
   unsigned per_elem_call_idx;
   nir_cf_if_pool robust_if_pool;
   unsigned max_splits;
   unsigned max_deref_depth;
   unsigned m_gran;
   unsigned n_gran;
   unsigned k_gran;
   bool robust_ssbo;
};

static unsigned get_num_splits_box(const struct split_box *box)
{
   return box->outer_rows * box->outer_cols;
}

static unsigned get_num_splits(struct split_mat *split)
{
   return get_num_splits_box(&split->box);
}

static bool split_alloc_vars(struct split_mat *split, unsigned *num_split_out)
{
   unsigned num_split = get_num_splits_box(&split->box);
   split->split_vars = rzalloc_array(split, struct nir_variable *, num_split);
   if (num_split && !split->split_vars)
      return false;
   if (num_split_out)
      *num_split_out = num_split;
   return true;
}

static struct split_mat *find_split(struct hash_table *split_mats,
                                    nir_intrinsic_instr *intr, int idx)
{
   nir_variable *var = nir_intrinsic_get_var(intr, idx);
   struct hash_entry *entry = _mesa_hash_table_search(split_mats, var);
   return entry ? entry->data : NULL;
}

static struct split_mat *find_call_split(struct hash_table *split_mats,
                                         nir_cmat_call_instr *call, int idx)
{
   nir_deref_instr *deref = nir_src_as_deref(call->params[idx]);
   if (!deref)
      return NULL;
   nir_variable *var = nir_deref_instr_get_variable(deref);
   struct hash_entry *entry = _mesa_hash_table_search(split_mats, var);
   return entry ? entry->data : NULL;
}

static unsigned
deref_path_depth(nir_deref_instr *deref)
{
   unsigned count = 0;
   for (nir_deref_instr *d = deref; d; d = nir_deref_instr_parent(d)) {
      if (d->deref_type == nir_deref_type_cast && nir_deref_cast_is_trivial(d))
         continue;
      count++;
   }
   return count;
}

static struct nir_deref_instr *recreate_derefs(nir_builder *b, nir_src *src,
                                                nir_variable *var,
                                                struct split_info *info)
{
   nir_deref_instr *deref = nir_src_as_deref(*src);
   unsigned count = deref_path_depth(deref);
   assert(count > 0 && count <= info->max_deref_depth);

   nir_deref_instr **path = info->deref_scratch;
   unsigned idx = count;
   path[idx] = NULL;
   for (nir_deref_instr *d = deref; d; d = nir_deref_instr_parent(d)) {
      if (d->deref_type == nir_deref_type_cast && nir_deref_cast_is_trivial(d))
         continue;
      path[--idx] = d;
   }

   nir_deref_instr *old_head = path[0];
   b->cursor = nir_after_instr(&old_head->instr);
   nir_deref_instr *head = nir_build_deref_var(b, var);
   for (unsigned i = 1; i < count; i++) {
      nir_deref_instr *old = path[i];
      b->cursor = nir_after_instr(&old->instr);
      head = nir_build_deref_follower(b, head, old);
   }

   return head;
}

static void
get_rowcol_gran(struct glsl_cmat_description desc, unsigned m_gran,
                unsigned n_gran, unsigned k_gran,
                unsigned *row_gran, unsigned *col_gran)
{
   switch (desc.use) {
   case GLSL_CMAT_USE_A:
   default:
      *row_gran = m_gran;
      *col_gran = k_gran;
      break;
   case GLSL_CMAT_USE_B:
      *row_gran = k_gran;
      *col_gran = n_gran;
      break;
   case GLSL_CMAT_USE_ACCUMULATOR:
      *row_gran = m_gran;
      *col_gran = n_gran;
      break;
   }
}

static void
get_lower_sizes(struct glsl_cmat_description desc, unsigned m_gran,
                unsigned n_gran, unsigned k_gran,
                unsigned *split_rows_out, unsigned *split_cols_out)
{
   unsigned split_rows = 0, split_cols = 0;

   unsigned row_gran, col_gran;

   get_rowcol_gran(desc, m_gran, n_gran, k_gran, &row_gran, &col_gran);

   /* A zero granularity leaves that dimension alone. */
   if (row_gran && desc.rows > row_gran) {
      split_rows = row_gran;
      assert(desc.rows % split_rows == 0);
   }
   if (col_gran && desc.cols > col_gran) {
      split_cols = col_gran;
      assert(desc.cols % split_cols == 0);
   }

   *split_rows_out = split_rows;
   *split_cols_out = split_cols;
}

static bool
split_desc(struct glsl_cmat_description *desc, struct split_info *info,
           struct split_box *box)
{
   unsigned split_rows = 0, split_cols = 0;
   box->outer_cols = 1;
   box->outer_rows = 1;

   get_lower_sizes(*desc, info->m_gran, info->n_gran, info->k_gran, &split_rows, &split_cols);

   if (split_rows) {
      box->outer_rows = desc->rows / split_rows;
      desc->rows = split_rows;
   }
   if (split_cols) {
      box->outer_cols = desc->cols / split_cols;
      desc->cols = split_cols;
   }

   if (box->outer_rows == 1 && box->outer_cols == 1)
      return false;
   return true;
}

static bool
split_cmat_construct(nir_builder *b,
                     nir_intrinsic_instr *intr,
                     struct split_info *info)
{
   nir_instr *instr = &intr->instr;
   struct split_mat *dst_split = find_split(info->split_mats, intr, 0);
   if (!dst_split)
      return false;

   unsigned splits = get_num_splits(dst_split);
   if (splits <= 1)
      return false;

   for (unsigned i = 0; i < splits; i++) {
      nir_deref_instr *dst_deref = recreate_derefs(b, &intr->src[0], dst_split->split_vars[i], info);
      b->cursor = nir_before_instr(instr);
      nir_cmat_construct(b, &dst_deref->def, intr->src[1].ssa);
   }
   nir_instr_remove(instr);
   return true;
}

static bool
split_cmat_copy(nir_builder *b,
                nir_intrinsic_instr *intr,
                struct split_info *info)
{
   nir_instr *instr = &intr->instr;
   struct split_mat *dst_split = find_split(info->split_mats, intr, 0);
   struct split_mat *src_split = find_split(info->split_mats, intr, 1);

   if (!dst_split)
      return false;

   unsigned splits = get_num_splits(dst_split);
   if (splits <= 1)
      return false;

   assert(src_split);

   for (unsigned i = 0; i < splits; i++) {
      nir_deref_instr *dst_deref = recreate_derefs(b, &intr->src[0], dst_split->split_vars[i], info);
      nir_deref_instr *src_deref = recreate_derefs(b, &intr->src[1], src_split->split_vars[i], info);
      b->cursor = nir_before_instr(instr);
      nir_cmat_copy(b, &dst_deref->def, &src_deref->def);
   }
   nir_instr_remove(instr);
   return true;
}

static bool
split_cmat_length(nir_builder *b,
                  nir_intrinsic_instr *intr,
                  struct split_info *info)
{
   nir_instr *instr = &intr->instr;
   struct glsl_cmat_description desc = nir_intrinsic_cmat_desc(intr);
   unsigned row_gran, col_gran;
   unsigned split_rows = 0, split_cols = 0;
   unsigned splits = 1;

   get_rowcol_gran(desc, info->m_gran, info->n_gran, info->k_gran, &row_gran, &col_gran);

   if (desc.rows == row_gran &&
       desc.cols == col_gran)
      return false;

   get_lower_sizes(desc, info->m_gran, info->n_gran, info->k_gran, &split_rows, &split_cols);

   if (split_rows) {
      splits = desc.rows / split_rows;
      desc.rows = split_rows;
   }

   if (split_cols) {
      splits *= desc.cols / split_cols;
      desc.cols = split_cols;
   }

   if (splits <= 1)
      return false;

   b->cursor = nir_before_instr(instr);
   nir_def *def = nir_cmat_length(b, .cmat_desc = desc);
   def = nir_imul_imm(b, def, splits);
   nir_def_replace(&intr->def, def);
   return true;
}

static bool
split_cmat_insert(nir_builder *b,
                  nir_intrinsic_instr *intr,
                  struct split_info *info)
{
   nir_instr *instr = &intr->instr;
   struct split_mat *dst_split = find_split(info->split_mats, intr, 0);
   struct split_mat *src_split = find_split(info->split_mats, intr, 2);

   if (!dst_split)
      return false;

   unsigned splits = get_num_splits(dst_split);
   if (splits <= 1)
      return false;

   assert(src_split);
   b->cursor = nir_before_instr(instr);

   nir_def *len = nir_cmat_length(
      b, .cmat_desc = *glsl_get_cmat_description(
            glsl_without_array(src_split->split_vars[0]->type)));
   nir_def *arr_idx = nir_udiv(b, intr->src[3].ssa, len);
   nir_def *base_idx = nir_umod(b, intr->src[3].ssa, len);
   for (unsigned i = 0; i < splits; i++) {
      nir_deref_instr *dst_deref = recreate_derefs(b, &intr->src[0], dst_split->split_vars[i], info);
      nir_deref_instr *src_deref = recreate_derefs(b, &intr->src[2], src_split->split_vars[i], info);
      b->cursor = nir_before_instr(instr);

      nir_def *new_def = nir_cmat_extract(b, nir_src_bit_size(intr->src[1]), &src_deref->def, base_idx);
      nir_def *cond = nir_ieq_imm(b, arr_idx, i);

      new_def = nir_bcsel(b, cond, intr->src[1].ssa, new_def);
      nir_cmat_insert(b, &dst_deref->def, new_def, &src_deref->def, base_idx);
   }
   nir_instr_remove(instr);
   return true;
}

static bool
split_cmat_extract(nir_builder *b,
                  nir_intrinsic_instr *intr,
                  struct split_info *info)
{
   nir_instr *instr = &intr->instr;
   struct split_mat *src_split = find_split(info->split_mats, intr, 0);

   if (!src_split)
      return false;

   unsigned splits = get_num_splits(src_split);
   if (splits <= 1)
      return false;

   b->cursor = nir_before_instr(instr);

   nir_def *len = nir_cmat_length(
      b, .cmat_desc = *glsl_get_cmat_description(
            glsl_without_array(src_split->split_vars[0]->type)));
   nir_def *arr_idx = nir_udiv(b, intr->src[1].ssa, len);
   nir_def *base_idx = nir_umod(b, intr->src[1].ssa, len);
   nir_def *last_def = nir_undef(b, 1, intr->def.bit_size);
   for (unsigned i = 0; i < splits; i++) {
      nir_deref_instr *src_deref = recreate_derefs(b, &intr->src[0], src_split->split_vars[i], info);
      b->cursor = nir_before_instr(instr);
      nir_def *cond = nir_ieq_imm(b, arr_idx, i);
      nir_def *new_def = nir_cmat_extract(b, intr->def.bit_size, &src_deref->def, base_idx);

      last_def = nir_bcsel(b, cond, new_def, last_def);
   }
   nir_def_replace(&intr->def, last_def);
   return true;
}

static bool
split_cmat_convert(nir_builder *b,
                   nir_intrinsic_instr *intr,
                   struct split_info *info)
{
   nir_instr *instr = &intr->instr;
   struct split_mat *dst_split = find_split(info->split_mats, intr, 0);
   struct split_mat *src_split = find_split(info->split_mats, intr, 1);

   if (!dst_split && !src_split)
      return false;

   assert(dst_split && src_split);

   unsigned splits = get_num_splits(src_split);
   for (unsigned i = 0; i < splits; i++) {
      nir_deref_instr *dst_deref = recreate_derefs(b, &intr->src[0], dst_split->split_vars[i], info);
      nir_deref_instr *src_deref = recreate_derefs(b, &intr->src[1], src_split->split_vars[i], info);
      b->cursor = nir_before_instr(instr);
      nir_cmat_convert(b, &dst_deref->def, &src_deref->def, .saturate = nir_intrinsic_saturate(intr),
                       .cmat_signed_mask = nir_intrinsic_cmat_signed_mask(intr),
                       .fp_math_ctrl = nir_intrinsic_fp_math_ctrl(intr));
   }
   nir_instr_remove(instr);
   return true;
}


static bool
split_cmat_transpose(nir_builder *b,
                     nir_intrinsic_instr *intr,
                     struct split_info *info)
{
   nir_instr *instr = &intr->instr;
   struct split_mat *dst_split = find_split(info->split_mats, intr, 0);
   struct split_mat *src_split = find_split(info->split_mats, intr, 1);

   if (!dst_split && !src_split)
      return false;

   assert(dst_split && src_split);

   unsigned dst_splits = get_num_splits(dst_split);

   for (unsigned i = 0; i < dst_splits; i++) {
      int r = i / dst_split->box.outer_rows;
      int c = i % dst_split->box.outer_rows;
      int out_idx = c * dst_split->box.outer_cols + r;
      nir_deref_instr *dst_deref = recreate_derefs(b, &intr->src[0], dst_split->split_vars[out_idx], info);
      nir_deref_instr *src_deref = recreate_derefs(b, &intr->src[1], src_split->split_vars[i], info);
      b->cursor = nir_before_instr(instr);
      nir_cmat_transpose(b, &dst_deref->def, &src_deref->def, .saturate = nir_intrinsic_saturate(intr),
                         .cmat_signed_mask = nir_intrinsic_cmat_signed_mask(intr),
                         .fp_math_ctrl = nir_intrinsic_fp_math_ctrl(intr));
   }
   nir_instr_remove(instr);
   return true;
}

static bool
split_cmat_bitcast(nir_builder *b,
                   nir_intrinsic_instr *intr,
                   struct split_info *info)
{
   nir_instr *instr = &intr->instr;
   struct split_mat *dst_split = find_split(info->split_mats, intr, 0);
   struct split_mat *src_split = find_split(info->split_mats, intr, 1);

   if (!dst_split)
      return false;

   unsigned splits = get_num_splits(dst_split);
   if (splits <= 1)
      return false;

   assert(src_split);

   for (unsigned i = 0; i < splits; i++) {
      nir_deref_instr *dst_deref = recreate_derefs(b, &intr->src[0], dst_split->split_vars[i], info);
      nir_deref_instr *src_deref = recreate_derefs(b, &intr->src[1], src_split->split_vars[i], info);
      b->cursor = nir_before_instr(instr);
      nir_cmat_bitcast(b, &dst_deref->def, &src_deref->def);
   }
   nir_instr_remove(instr);
   return true;
}

static bool
split_cmat_binary_op(nir_builder *b,
                     nir_intrinsic_instr *intr,
                     struct split_info *info)
{
   nir_instr *instr = &intr->instr;
   struct split_mat *dst_split = find_split(info->split_mats, intr, 0);
   struct split_mat *src0_split = find_split(info->split_mats, intr, 1);
   struct split_mat *src1_split = find_split(info->split_mats, intr, 2);

   if (!dst_split)
      return false;

   unsigned splits = get_num_splits(dst_split);
   if (splits <= 1)
      return false;

   assert(src0_split);
   assert(src1_split);

   for (unsigned i = 0; i < splits; i++) {
      nir_deref_instr *dst_deref = recreate_derefs(b, &intr->src[0], dst_split->split_vars[i], info);
      nir_deref_instr *src0_deref = recreate_derefs(b, &intr->src[1], src0_split->split_vars[i], info);
      nir_deref_instr *src1_deref = recreate_derefs(b, &intr->src[2], src1_split->split_vars[i], info);
      b->cursor = nir_before_instr(instr);
      nir_cmat_binary_op(b, &dst_deref->def, &src0_deref->def, &src1_deref->def,
                         .alu_op = nir_intrinsic_alu_op(intr),
                         .fp_math_ctrl = nir_intrinsic_fp_math_ctrl(intr));
   }
   nir_instr_remove(instr);
   return true;
}

static bool
split_cmat_unary_op(nir_builder *b,
                    nir_intrinsic_instr *intr,
                    struct split_info *info)
{
   nir_instr *instr = &intr->instr;
   struct split_mat *dst_split = find_split(info->split_mats, intr, 0);
   struct split_mat *src_split = find_split(info->split_mats, intr, 1);

   if (!dst_split)
      return false;

   unsigned splits = get_num_splits(dst_split);
   if (splits <= 1)
      return false;

   assert(src_split);

   for (unsigned i = 0; i < splits; i++) {
      nir_deref_instr *dst_deref = recreate_derefs(b, &intr->src[0], dst_split->split_vars[i], info);
      nir_deref_instr *src_deref = recreate_derefs(b, &intr->src[1], src_split->split_vars[i], info);
      b->cursor = nir_before_instr(instr);
      nir_cmat_unary_op(b, &dst_deref->def, &src_deref->def, .alu_op = nir_intrinsic_alu_op(intr),
                        .fp_math_ctrl = nir_intrinsic_fp_math_ctrl(intr));
   }
   nir_instr_remove(instr);
   return true;
}

static bool
split_cmat_scalar_op(nir_builder *b,
                     nir_intrinsic_instr *intr,
                     struct split_info *info)
{
   nir_instr *instr = &intr->instr;
   struct split_mat *dst_split = find_split(info->split_mats, intr, 0);
   struct split_mat *src_split = find_split(info->split_mats, intr, 1);

   if (!dst_split)
      return false;

   unsigned splits = get_num_splits(dst_split);
   if (splits <= 1)
      return false;

   assert(src_split);

   for (unsigned i = 0; i < splits; i++) {
      nir_deref_instr *dst_deref = recreate_derefs(b, &intr->src[0], dst_split->split_vars[i], info);
      nir_deref_instr *src_deref = recreate_derefs(b, &intr->src[1], src_split->split_vars[i], info);
      b->cursor = nir_before_instr(instr);
      nir_cmat_scalar_op(b, &dst_deref->def, &src_deref->def, intr->src[2].ssa,
                         .alu_op = nir_intrinsic_alu_op(intr),
                         .fp_math_ctrl = nir_intrinsic_fp_math_ctrl(intr));
   }
   nir_instr_remove(instr);
   return true;
}

static nir_deref_instr *
attach_split_temp(nir_builder *b, nir_function_impl *impl,
                  struct split_info *info, const struct glsl_type *type)
{
   assert(info->split_temp_idx <
          util_dynarray_num_elements(&info->split_temp_vars, nir_variable *));
   nir_variable *var = *util_dynarray_element(
      &info->split_temp_vars, nir_variable *, info->split_temp_idx++);
   assert(var->type == type);
   nir_function_impl_add_variable(impl, var);
   return nir_build_deref_var(b, var);
}

static bool
split_cmat_muladd(nir_builder *b,
                  nir_function_impl *impl,
                  nir_intrinsic_instr *intr,
                  struct split_info *info)
{
   nir_instr *instr = &intr->instr;
   struct split_mat *result_split = find_split(info->split_mats, intr, 0);
   struct split_mat *a_split = find_split(info->split_mats, intr, 1);
   struct split_mat *b_split = find_split(info->split_mats, intr, 2);
   struct split_mat *c_split = find_split(info->split_mats, intr, 3);

   unsigned m_splits = 1;
   unsigned n_splits = 1;
   unsigned k_splits = 1;

   if (!result_split && !a_split && !b_split && !c_split)
      return false;

   if (result_split) {
      assert(c_split);
      m_splits = result_split->box.outer_rows;
      n_splits = result_split->box.outer_cols;

      assert(c_split->box.outer_rows == m_splits);
      assert(c_split->box.outer_cols == n_splits);
      if (a_split)
         assert(a_split->box.outer_rows == m_splits);

      if (b_split)
         assert(b_split->box.outer_cols == n_splits);
   }

   if (a_split && a_split->box.outer_cols > 1) {
      assert(b_split);
      assert(b_split->box.outer_rows == a_split->box.outer_cols);
      k_splits = a_split->box.outer_cols;
   }

   for (unsigned m = 0; m < m_splits; m++) {
      for (unsigned n = 0; n < n_splits; n++) {
         unsigned idx = m * n_splits + n;
         nir_deref_instr *dst_deref = result_split ? recreate_derefs(b, &intr->src[0], result_split->split_vars[idx], info) : nir_src_as_deref(intr->src[0]);
         nir_deref_instr *c_deref = c_split ? recreate_derefs(b, &intr->src[3], c_split->split_vars[idx], info) : nir_src_as_deref(intr->src[3]);

         /* Intermediate products must not overwrite the input accumulator.
          * C may remain live after this operation, even when K is split. */
         nir_deref_instr *partial = NULL;
         if (k_splits > 1) {
            b->cursor = nir_before_instr(instr);
            partial = attach_split_temp(b, impl, info, c_deref->type);
         }

         for (unsigned k = 0; k < k_splits; k++) {
            unsigned a_idx = m * k_splits + k;
            unsigned b_idx = k * n_splits + n;
            nir_deref_instr *a_deref = a_split ? recreate_derefs(b, &intr->src[1], a_split->split_vars[a_idx], info) : nir_src_as_deref(intr->src[1]);
            nir_deref_instr *b_deref = b_split ? recreate_derefs(b, &intr->src[2], b_split->split_vars[b_idx], info) : nir_src_as_deref(intr->src[2]);
            nir_deref_instr *k_dst_deref = k == k_splits - 1 ? dst_deref : partial;
            nir_deref_instr *k_c_deref = k == 0 ? c_deref : partial;
            b->cursor = nir_before_instr(instr);

            nir_cmat_muladd(b, &k_dst_deref->def, &a_deref->def, &b_deref->def, &k_c_deref->def,
                            .saturate = nir_intrinsic_saturate(intr),
                            .cmat_signed_mask = nir_intrinsic_cmat_signed_mask(intr));
         }
      }
   }

   nir_instr_remove(instr);
   return true;
}

static bool
split_cmat_get_coordinate(nir_builder *b,
                          nir_intrinsic_instr *intr,
                          struct split_info *info)
{
   struct glsl_cmat_description desc = nir_intrinsic_cmat_desc(intr);
   struct split_box box;

   if (!split_desc(&desc, info, &box))
      return false;

   nir_def *length = nir_cmat_length(b, .cmat_desc = desc);
   nir_def *rem_def = nir_umod(b, intr->src[0].ssa, length);
   nir_def *split_idx = nir_udiv(b, intr->src[0].ssa, length);

   nir_def *adds[2];
   adds[0] = nir_udiv_imm(b, split_idx, box.outer_cols);
   adds[1] = nir_umod_imm(b, split_idx, box.outer_cols);
   nir_def *def = nir_cmat_get_coordinate(b, rem_def, .cmat_desc = desc);

   adds[0] = nir_imul_imm(b, adds[0], desc.rows);
   adds[1] = nir_imul_imm(b, adds[1], desc.cols);
   nir_def *add_vec = nir_vec(b, adds, 2);
   def = nir_iadd(b, def, add_vec);
   nir_def_replace(&intr->def, def);
   return true;
}

static void
call_reduce(nir_builder *b,
            nir_cmat_call_instr *call,
            nir_cmat_reduce reduce,
            nir_def *dst, nir_def *src0)
{
   nir_cmat_call_instr *ncall = nir_cmat_call_instr_create(b->shader, nir_cmat_call_op_reduce, call->callee, NULL);
   ncall->params[0] = nir_src_for_ssa(dst);
   ncall->params[1] = nir_src_for_ssa(src0);
   ncall->const_index[0] = reduce;
   nir_builder_instr_insert(b, &ncall->instr);
}

static void
call_reduce_finish(nir_builder *b,
                   nir_cmat_call_instr *call,
                   nir_cmat_reduce reduce,
                   nir_def *dst, nir_def *src0, nir_def *src1)
{
   nir_cmat_call_instr *ncall = nir_cmat_call_instr_create(b->shader, nir_cmat_call_op_reduce_finish, call->callee, NULL);
   ncall->params[0] = nir_src_for_ssa(dst);
   ncall->params[1] = nir_src_for_ssa(src0);
   ncall->params[2] = nir_src_for_ssa(src1);
   ncall->const_index[0] = reduce;
   nir_builder_instr_insert(b, &ncall->instr);
}

static void
call_reduce_2x2(nir_builder *b,
                nir_cmat_call_instr *call,
                nir_def *dst,
                nir_def *src0, nir_def *src1,
                nir_def *src2, nir_def *src3)
{
   nir_cmat_call_instr *ncall = nir_cmat_call_instr_create(b->shader, nir_cmat_call_op_reduce_2x2, call->callee, NULL);
   ncall->params[0] = nir_src_for_ssa(dst);
   ncall->params[1] = nir_src_for_ssa(src0);
   ncall->params[2] = nir_src_for_ssa(src1);
   ncall->params[3] = nir_src_for_ssa(src2);
   ncall->params[4] = nir_src_for_ssa(src3);
   nir_builder_instr_insert(b, &ncall->instr);
}

static void
split_cmat_reduce_row_col(nir_builder *b,
                          nir_cmat_call_instr *call,
                          struct split_mat *src_split,
                          struct split_mat *dst_split,
                          nir_deref_instr **temp_derefs,
                          struct split_info *info)
{
   nir_instr *instr = &call->instr;
   nir_cmat_reduce reduce = nir_cmat_call_reduce_flags(call);
   int src_splits = 1;
   if (src_split)
      src_splits = get_num_splits(src_split);
   if (src_splits > 1) {
      if ((reduce & (NIR_CMAT_REDUCE_ROW | NIR_CMAT_REDUCE_COLUMN)) == (NIR_CMAT_REDUCE_ROW | NIR_CMAT_REDUCE_COLUMN)) {
         for (unsigned i = 1; i < src_splits; i++) {
            nir_deref_instr *second_deref = temp_derefs[i];
            b->cursor = nir_before_instr(instr);
            call_reduce_finish(b, call, reduce, &temp_derefs[0]->def, &temp_derefs[0]->def, &second_deref->def);
         }
      } else if (reduce & NIR_CMAT_REDUCE_ROW) {
         /* each row of splits into its first split */
         for (unsigned r = 0; r < src_split->box.outer_rows; r++) {
            nir_deref_instr *first_deref = temp_derefs[r * src_split->box.outer_cols];
            for (unsigned i = 1; i < src_split->box.outer_cols; i++) {
               nir_deref_instr *second_deref = temp_derefs[r * src_split->box.outer_cols + i];
               b->cursor = nir_before_instr(instr);
               call_reduce_finish(b, call, reduce, &first_deref->def, &first_deref->def, &second_deref->def);
            }
         }
      } else if (reduce & NIR_CMAT_REDUCE_COLUMN) {
         /* each column of splits into its first split */
         for (unsigned c = 0; c < src_split->box.outer_cols; c++) {
            nir_deref_instr *first_deref = temp_derefs[c];
            for (unsigned i = 1; i < src_split->box.outer_rows; i++) {
               nir_deref_instr *second_deref = temp_derefs[i * src_split->box.outer_cols + c];
               b->cursor = nir_before_instr(instr);
               call_reduce_finish(b, call, reduce, &first_deref->def, &first_deref->def, &second_deref->def);
            }
         }
      }
   }

   /* at this point temp_derefs should contain all the split reduced src matrices
      now to store them */
   if (dst_split) {
      for (unsigned r = 0; r < dst_split->box.outer_rows; r++) {
         for (unsigned c = 0; c < dst_split->box.outer_cols; c++) {
            int didx = r * dst_split->box.outer_cols + c;
            int idx;
            if ((reduce & (NIR_CMAT_REDUCE_ROW | NIR_CMAT_REDUCE_COLUMN)) == (NIR_CMAT_REDUCE_ROW | NIR_CMAT_REDUCE_COLUMN))
               idx = 0;
            else if (reduce & NIR_CMAT_REDUCE_ROW)
               idx = src_split ? (r % src_split->box.outer_rows) * src_split->box.outer_cols : 0;
            else if (reduce & NIR_CMAT_REDUCE_COLUMN)
               idx = c % (src_split ? src_split->box.outer_cols : 1);
            else
               UNREACHABLE("Unknown NIR_CMAT_REDUCE_*");

            nir_deref_instr *deref = recreate_derefs(b, &call->params[0], dst_split->split_vars[didx], info);
            b->cursor = nir_before_instr(instr);
            nir_cmat_copy(b, &deref->def, &temp_derefs[idx]->def);
         }
      }
   } else {
      nir_cmat_copy(b, call->params[0].ssa, &temp_derefs[0]->def);
   }
}

static void
split_cmat_reduce_2x2(nir_builder *b,
                      nir_cmat_call_instr *call,
                      struct split_mat *src_split,
                      struct split_mat *dst_split,
                      struct split_info *info)
{
   nir_instr *instr = &call->instr;
   int rows = 1, cols = 1;
   if (dst_split) {
      rows = dst_split->box.outer_rows;
      cols = dst_split->box.outer_cols;
   }

   for (unsigned r = 0; r < rows; r++) {
      for (unsigned c = 0; c < cols; c++) {
         int d_idx = c + r * cols;
         int src_top_left_col = c * 2;
         int src_top_left_row = r * 2;
         int src_top_idx = src_top_left_col + src_top_left_row * src_split->box.outer_cols;
         int src_bottom_idx = src_top_left_col + (src_top_left_row + 1) * src_split->box.outer_cols;
         nir_deref_instr *src0_deref = recreate_derefs(b, &call->params[1], src_split->split_vars[src_top_idx], info);
         nir_deref_instr *src1_deref = recreate_derefs(b, &call->params[1], src_split->split_vars[src_top_idx + 1], info);
         nir_deref_instr *src2_deref = recreate_derefs(b, &call->params[1], src_split->split_vars[src_bottom_idx], info);
         nir_deref_instr *src3_deref = recreate_derefs(b, &call->params[1], src_split->split_vars[src_bottom_idx + 1], info);
         nir_deref_instr *dst_deref = dst_split ? recreate_derefs(b, &call->params[0], dst_split->split_vars[d_idx], info) : nir_src_as_deref(call->params[0]);
         b->cursor = nir_before_instr(instr);
         call_reduce_2x2(b, call, &dst_deref->def, &src0_deref->def, &src1_deref->def, &src2_deref->def, &src3_deref->def);
      }
   }
}

static bool
split_cmat_call_reduce(nir_builder *b,
                       nir_function_impl *impl,
                       nir_cmat_call_instr *call,
                       struct split_info *info)
{
   nir_instr *instr = &call->instr;
   nir_cmat_reduce reduce = nir_cmat_call_reduce_flags(call);
   struct split_mat *dst_split = find_call_split(info->split_mats, call, 0);
   struct split_mat *src_split = find_call_split(info->split_mats, call, 1);

   if (!dst_split && !src_split)
      return false;

   if (reduce & (NIR_CMAT_REDUCE_ROW | NIR_CMAT_REDUCE_COLUMN)) {
      assert(!(reduce & ~(NIR_CMAT_REDUCE_ROW | NIR_CMAT_REDUCE_COLUMN)));

      /* for each source split - reduce it by itself. */
      unsigned src_splits = 1;
      if (src_split)
         src_splits = get_num_splits(src_split);
      assert(src_splits <= info->max_splits);
      nir_deref_instr **temp_derefs = info->reduce_temp_derefs;

      /* The partial results have the type of the destination's pieces,
       * which need not be that of the source's: a reduction may change the
       * matrix's dimensions.
       */
      const struct glsl_type *temp_type = nir_src_as_deref(call->params[0])->type;
      if (dst_split)
         temp_type = glsl_without_array(dst_split->split_vars[0]->type);
      for (unsigned i = 0; i < src_splits; i++) {
         temp_derefs[i] = attach_split_temp(b, impl, info, temp_type);
      }

      /* reduce each individual src matrix */
      for (unsigned i = 0; i < src_splits; i++) {
         nir_deref_instr *src_deref = src_split ?
            recreate_derefs(b, &call->params[1], src_split->split_vars[i], info) :
            nir_src_as_deref(call->params[1]);
         b->cursor = nir_before_instr(instr);
         call_reduce(b, call, reduce, &temp_derefs[i]->def, &src_deref->def);
      }

      split_cmat_reduce_row_col(b, call, src_split, dst_split, temp_derefs, info);
   } else if (reduce & NIR_CMAT_REDUCE_2X2) {
      assert(reduce == NIR_CMAT_REDUCE_2X2);

      /* dst can have target dimensions, but src but be at least twice as large */
      assert (src_split);

      split_cmat_reduce_2x2(b, call, src_split, dst_split, info);
   }

   nir_instr_remove(instr);
   return true;
}

static bool
split_cmat_load_store(nir_builder *b,
                      nir_intrinsic_instr *intr,
                      struct split_info *info)
{
   nir_instr *instr = &intr->instr;
   const bool is_load = intr->intrinsic == nir_intrinsic_cmat_load;
   enum glsl_matrix_layout layout = nir_intrinsic_matrix_layout(intr);
   nir_variable *var = nir_intrinsic_get_var(intr, !is_load);
   struct hash_entry *entry = _mesa_hash_table_search(info->split_mats, var);
   if (!entry)
      return false;

   struct split_mat *split = entry->data;
   unsigned splits = get_num_splits(split);
   nir_deref_instr *addr_deref = nir_src_as_deref(intr->src[is_load]);
   nir_def *orig_stride = intr->src[2].ssa;
   const struct glsl_type *scalar_type =
      glsl_get_scalar_type(glsl_get_cmat_element(glsl_without_array(var->type)));
   unsigned elem_size = glsl_get_explicit_size(scalar_type, false);
   unsigned deref_bytes_size = glsl_get_explicit_size(addr_deref->type, false);
   if (!deref_bytes_size) {
      if (glsl_type_is_vector_or_scalar(addr_deref->type))
         deref_bytes_size = glsl_get_vector_elements(addr_deref->type) *
                            (glsl_get_bit_size(addr_deref->type) / 8);
      else
         deref_bytes_size = elem_size;
   }

   const bool robust_ssbo = info->robust_ssbo && splits > 1 &&
                            addr_deref->def.bit_size == 32 &&
                            nir_deref_mode_is(addr_deref, nir_var_mem_ssbo);
   nir_def *base64 = NULL;
   nir_def *stride64 = NULL;
   nir_def *robust_tile_stride = NULL;
   if (robust_ssbo) {
      b->cursor = nir_before_instr(instr);
      base64 = nir_u2u64(b, nir_deref_buffer_offset(b, 32, &addr_deref->def));
      stride64 = nir_u2u64(b, orig_stride);
      nir_def *stride_elems64;
      if (deref_bytes_size == elem_size) {
         stride_elems64 = stride64;
      } else if (deref_bytes_size % elem_size == 0) {
         stride_elems64 = nir_imul_imm(b, stride64, deref_bytes_size / elem_size);
      } else if (elem_size % deref_bytes_size == 0) {
         stride_elems64 = nir_udiv_imm(b, stride64, elem_size / deref_bytes_size);
      } else {
         stride_elems64 =
            nir_udiv_imm(b, nir_imul_imm(b, stride64, deref_bytes_size), elem_size);
      }
      if (orig_stride->bit_size > 32) {
         stride_elems64 =
            nir_bcsel(b, nir_ule_imm(b, stride64, UINT32_MAX), stride_elems64,
                      nir_imm_int64(b, (uint64_t)UINT32_MAX + 1));
      }
      robust_tile_stride =
         (orig_stride->bit_size > 32 || deref_bytes_size > elem_size)
            ? stride_elems64
            : nir_u2u32(b, stride_elems64);
   }

   for (unsigned i = 0; i < splits; i++) {
      nir_deref_instr *new_deref = recreate_derefs(b, &intr->src[!is_load], split->split_vars[i], info);
      nir_deref_instr *ptr_deref;
      nir_def *stride = orig_stride;
      nir_def *ptr = &addr_deref->def;

      b->cursor = nir_before_instr(instr);
      if (i > 0) {
         unsigned dst_bit_size = addr_deref->def.bit_size;
         struct glsl_cmat_description desc =
            *glsl_get_cmat_description(glsl_without_array(split->split_vars[i]->type));
         unsigned row_offset, col_offset;

         row_offset = (i % split->box.outer_cols) * desc.cols;
         col_offset = (i / split->box.outer_cols) * desc.rows;

         if (layout == GLSL_MATRIX_LAYOUT_ROW_MAJOR)
            SWAP(row_offset, col_offset);

         if (robust_ssbo) {
            nir_def *stride_ok =
               (row_offset && orig_stride->bit_size > 32)
                  ? nir_ule_imm(b, stride64, UINT32_MAX)
                  : nir_imm_true(b);
            nir_def *major_bytes =
               row_offset
                  ? nir_imul_imm(b, stride64,
                                 (uint64_t)row_offset * deref_bytes_size)
                  : nir_imm_int64(b, 0);
            nir_def *delta64 =
               nir_iadd_imm(b, major_bytes, (uint64_t)col_offset * elem_size);
            nir_def *total64 = nir_iadd(b, base64, delta64);
            const uint32_t oob_off = UINT32_MAX - (elem_size - 1);
            nir_def *in_u32 =
               nir_iand(b, stride_ok, nir_ule_imm(b, total64, oob_off));
            nir_if *bounds_guard =
               nir_push_if_from_pool(b, in_u32, &info->robust_if_pool);
            ptr_deref = nir_build_deref_cast(
               b, &addr_deref->def, addr_deref->modes, glsl_uint8_t_type(), 1);
            ptr_deref = nir_build_deref_ptr_as_array(
               b, ptr_deref, nir_u2u32(b, delta64));
            ptr_deref = nir_build_deref_cast_with_alignment(
               b, &ptr_deref->def, addr_deref->modes, scalar_type, elem_size,
               elem_size, 0);
            if (is_load) {
               nir_cmat_load(b, &new_deref->def, &ptr_deref->def,
                             robust_tile_stride,
                             .matrix_layout = layout,
                             .access = nir_intrinsic_access(intr));
               nir_push_else(b, bounds_guard);
               nir_cmat_construct(b, &new_deref->def,
                                  nir_imm_zero(b, 1, elem_size * 8));
            } else {
               nir_cmat_store(b, &ptr_deref->def, &new_deref->def,
                              robust_tile_stride,
                              .matrix_layout = layout,
                              .access = nir_intrinsic_access(intr));
            }
            nir_pop_if(b, bounds_guard);
            continue;
         }

         nir_def *this_index = nir_imm_zero(b, 1, dst_bit_size);
         ptr_deref = nir_build_deref_cast(b, &addr_deref->def, addr_deref->modes, scalar_type, elem_size);
         stride = nir_udiv_imm(b, nir_imul_imm(b, stride, deref_bytes_size), elem_size);

         if (col_offset)
            this_index = nir_imm_intN_t(b, col_offset, dst_bit_size);
         if (row_offset)
            this_index = nir_iadd(b, this_index, nir_u2uN(b, nir_imul_imm(b, stride, row_offset), dst_bit_size));
         ptr_deref = nir_build_deref_ptr_as_array(b, ptr_deref, this_index);
         ptr = &ptr_deref->def;
      }
      if (is_load)
         nir_cmat_load(b, &new_deref->def, ptr, stride,
                       .matrix_layout = layout,
                       .access = nir_intrinsic_access(intr));
      else
         nir_cmat_store(b, ptr, &new_deref->def, stride,
                        .matrix_layout = layout,
                        .access = nir_intrinsic_access(intr));
   }
   nir_instr_remove(instr);
   return true;
}


static bool
split_cmat_call_reduce_finish(nir_builder *b,
                              nir_cmat_call_instr *call,
                              struct split_info *info)
{
   nir_instr *instr = &call->instr;
   struct split_mat *dst_split = find_call_split(info->split_mats, call, 0);
   struct split_mat *x_split = find_call_split(info->split_mats, call, 1);
   struct split_mat *y_split = find_call_split(info->split_mats, call, 2);
   if (!dst_split)
      return false;

   assert(x_split && y_split);
   unsigned splits = get_num_splits(dst_split);
   if (splits <= 1)
      return false;

   for (unsigned i = 0; i < splits; i++) {
      nir_deref_instr *dst_deref = recreate_derefs(b, &call->params[0], dst_split->split_vars[i], info);
      nir_deref_instr *x_deref = recreate_derefs(b, &call->params[1], x_split->split_vars[i], info);
      nir_deref_instr *y_deref = recreate_derefs(b, &call->params[2], y_split->split_vars[i], info);
      b->cursor = nir_before_instr(instr);
      call_reduce_finish(b, call, nir_cmat_call_reduce_flags(call),
                         &dst_deref->def, &x_deref->def, &y_deref->def);
   }
   nir_instr_remove(instr);
   return true;
}

static bool
split_cmat_call_per_element_op(nir_builder *b,
                               nir_cmat_call_instr *call,
                               struct split_info *info)
{
   nir_instr *instr = &call->instr;
   struct split_mat *dst_split = find_call_split(info->split_mats, call, 0);
   struct split_mat *src_split = find_call_split(info->split_mats, call, 3);
   if (!dst_split)
      return false;

   assert(src_split);
   int splits = get_num_splits(dst_split);
   if (splits <= 1)
      return false;

   for (unsigned i = 0; i < splits; i++) {
      int r = i / dst_split->box.outer_cols;
      int c = i % dst_split->box.outer_cols;
      nir_deref_instr *dst_deref = recreate_derefs(b, &call->params[0], dst_split->split_vars[i], info);
      nir_deref_instr *src_deref = recreate_derefs(b, &call->params[3], src_split->split_vars[i], info);
      struct glsl_cmat_description cmat_desc =
         *glsl_get_cmat_description(glsl_without_array(src_split->split_vars[0]->type));
      b->cursor = nir_before_instr(instr);
      nir_def *row_off = nir_iadd_imm(b, call->params[1].ssa, cmat_desc.rows * r);
      nir_def *col_off = nir_iadd_imm(b, call->params[2].ssa, cmat_desc.cols * c);
      assert(info->per_elem_call_idx <
             util_dynarray_num_elements(&info->per_elem_calls,
                                        nir_cmat_call_instr *));
      nir_cmat_call_instr *new_call = *util_dynarray_element(
         &info->per_elem_calls, nir_cmat_call_instr *, info->per_elem_call_idx++);
      new_call->params[0] = nir_src_for_ssa(&dst_deref->def);
      new_call->params[1] = nir_src_for_ssa(row_off);
      new_call->params[2] = nir_src_for_ssa(col_off);
      new_call->params[3] = nir_src_for_ssa(&src_deref->def);

      for (unsigned j = 4; j < call->num_params; j++) {
         if (nir_src_as_deref(call->params[j])) {
            struct split_mat *src1_split = find_call_split(info->split_mats, call, j);
            nir_deref_instr *src1_deref = src1_split ? recreate_derefs(b, &call->params[j], src1_split->split_vars[i], info) : nir_src_as_deref(call->params[j]);
            new_call->params[j] = src1_deref ? nir_src_for_ssa(&src1_deref->def) : call->params[j];
         } else
            new_call->params[j] = call->params[j];
      }
      b->cursor = nir_before_instr(instr);
      nir_builder_instr_insert(b, &new_call->instr);
   }
   nir_instr_remove(instr);
   return true;
}

static bool
split_cmat_call_tensor_load_store(nir_builder *b,
                                  nir_cmat_call_instr *call,
                                  struct split_info *info)
{
   bool is_load = call->op != nir_cmat_call_op_tensor_store;
   nir_instr *instr = &call->instr;
   struct split_mat *split = find_call_split(info->split_mats, call, !is_load);
   if (!split)
      return false;

   struct split_mat *clip_split = NULL;
   if (is_load) {
      clip_split = find_call_split(info->split_mats, call, 4);
   }
   unsigned splits = get_num_splits(split);
   if (splits <= 1)
      return false;

   struct nir_cmat_tensor_load tensor_load = nir_cmat_call_tensor_load_info(call);
   for (unsigned i = 0; i < splits; i++) {
      nir_deref_instr *dst_deref = recreate_derefs(b, &call->params[!is_load], split->split_vars[i], info);
      nir_deref_instr *clip_deref = NULL;

      if (clip_split)
         clip_deref = recreate_derefs(b, &call->params[4], clip_split->split_vars[i], info);
      b->cursor = nir_before_instr(instr);
      struct nir_cmat_tensor_load split_tensor_load = { 0 };

      split_tensor_load.tensor_view = tensor_load.tensor_view;
      split_tensor_load.view_has_dims = tensor_load.view_has_dims;
      split_tensor_load.layout_clamp_mode = tensor_load.layout_clamp_mode;
      split_tensor_load.access = tensor_load.access;
      for (unsigned p = 0; p < NIR_TENSOR_VIEW_MAX_PERMUTATIONS; p++)
         split_tensor_load.view_permutations[p] = tensor_load.view_permutations[p];

      if (i > 0) {
         split_tensor_load.split_row_index = i / split->box.outer_cols;
         split_tensor_load.split_col_index = i % split->box.outer_cols;
      }

      nir_cmat_call_instr *splitcall = nir_cmat_call_instr_create(b->shader, call->op, call->callee, call->decode_vec_fn);
      splitcall->params[!is_load] = nir_src_for_ssa(&dst_deref->def);
      splitcall->params[is_load] = call->params[is_load];
      splitcall->params[2] = call->params[2];
      splitcall->params[3] = call->params[3];
      if (is_load)
         splitcall->params[4] = nir_src_for_ssa(&clip_deref->def);
      nir_cmat_call_set_tensor_load_info(splitcall, split_tensor_load);
      nir_cmat_call_dup_cmat_desc(splitcall, call);
      nir_builder_instr_insert(b, &splitcall->instr);
   }

   nir_instr_remove(instr);
   return true;
}

static bool
split_matrix_impl(nir_function_impl *impl, struct split_info *info)
{
   bool progress = false;
   nir_builder b = nir_builder_create(impl);
   nir_foreach_block_reverse_safe (block, impl) {
      nir_foreach_instr_reverse_safe (instr, block) {
         b.cursor = nir_before_instr(instr);
         switch (instr->type) {
         case nir_instr_type_intrinsic: {
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            switch (intr->intrinsic) {
            case nir_intrinsic_cmat_construct:
               progress |= split_cmat_construct(&b, intr, info);
               break;
            case nir_intrinsic_cmat_copy:
               progress |= split_cmat_copy(&b, intr, info);
               break;
            case nir_intrinsic_cmat_length:
               progress |= split_cmat_length(&b, intr, info);
               break;
            case nir_intrinsic_cmat_insert:
               progress |= split_cmat_insert(&b, intr, info);
               break;
            case nir_intrinsic_cmat_extract:
               progress |= split_cmat_extract(&b, intr, info);
               break;
            case nir_intrinsic_cmat_convert:
               progress |= split_cmat_convert(&b, intr, info);
               break;
            case nir_intrinsic_cmat_transpose:
               progress |= split_cmat_transpose(&b, intr, info);
               break;
            case nir_intrinsic_cmat_bitcast:
               progress |= split_cmat_bitcast(&b, intr, info);
               break;
            case nir_intrinsic_cmat_binary_op:
               progress |= split_cmat_binary_op(&b, intr, info);
               break;
            case nir_intrinsic_cmat_unary_op:
               progress |= split_cmat_unary_op(&b, intr, info);
               break;
            case nir_intrinsic_cmat_scalar_op:
               progress |= split_cmat_scalar_op(&b, intr, info);
               break;
            case nir_intrinsic_cmat_muladd:
               progress |= split_cmat_muladd(&b, impl, intr, info);
               break;
            case nir_intrinsic_cmat_load:
            case nir_intrinsic_cmat_store:
               progress |= split_cmat_load_store(&b, intr, info);
               break;
            case nir_intrinsic_cmat_get_coordinate:
               progress |= split_cmat_get_coordinate(&b, intr, info);
               break;
            default:
               break;
            }
            break;
         }
         case nir_instr_type_cmat_call: {
            nir_cmat_call_instr *cmat_call = nir_instr_as_cmat_call(instr);
            switch (cmat_call->op) {
            case nir_cmat_call_op_reduce:
               progress |= split_cmat_call_reduce(&b, impl, cmat_call, info);
               break;
            case nir_cmat_call_op_reduce_finish:
               progress |= split_cmat_call_reduce_finish(&b, cmat_call, info);
               break;
            case nir_cmat_call_op_per_element_op:
               progress |= split_cmat_call_per_element_op(&b, cmat_call, info);
               break;
            case nir_cmat_call_op_tensor_load:
            case nir_cmat_call_op_tensor_store:
               progress |= split_cmat_call_tensor_load_store(&b, cmat_call, info);
               break;
            default:
               break;
            }
            break;
         }
         default:
            break;
         }
      }
   }
   return progress;
}

static bool
prepare_split_var(struct split_info *info, nir_variable *var)
{
   if (!glsl_type_is_cmat(glsl_without_array(var->type)))
      return true;

   if (var->data.how_declared == nir_var_hidden)
      return true;

   const struct glsl_type *type = var->type;
   if (glsl_type_is_array(type)) {
      type = glsl_without_array(var->type);
   }

   struct glsl_cmat_description desc = *glsl_get_cmat_description(type);

   struct split_box box;
   if (!split_desc(&desc, info, &box))
      return true;

   const struct glsl_type *cmat_t = glsl_cmat_type(&desc);
   if (!cmat_t)
      return false;

   const struct glsl_type *new_type = glsl_type_wrap_in_arrays(cmat_t, var->type);
   if (!new_type)
      return false;

   struct split_mat *split_mat = rzalloc(info->split_mats, struct split_mat);
   if (!split_mat)
      return false;

   split_mat->box = box;
   split_mat->new_type = new_type;
   unsigned num_split = 0;
   if (!split_alloc_vars(split_mat, &num_split))
      return false;

   if (!_mesa_hash_table_insert(info->split_mats, var, split_mat))
      return false;

   info->max_splits = MAX2(info->max_splits, num_split);
   return true;
}

static bool
add_est_instrs(uint64_t *est, uint64_t add)
{
   if (add > UINT32_MAX - *est)
      return false;
   *est += add;
   return true;
}

static bool
prepare_split_temps(nir_shader *shader, struct split_info *info,
                    const struct glsl_type *type, const char *name,
                    unsigned count)
{
   for (unsigned i = 0; i < count; i++) {
      nir_variable *var = nir_local_variable_create_detached(shader, type, name);
      if (!var)
         return false;
      nir_variable **slot =
         util_dynarray_grow(&info->split_temp_vars, nir_variable *, 1);
      if (!slot) {
         nir_variable_destroy_detached(shader, var);
         return false;
      }
      *slot = var;
   }
   return true;
}

static bool
plan_split_impl(nir_shader *shader, nir_function_impl *impl,
                struct split_info *info, unsigned *num_robust_ifs_out,
                unsigned *est_instrs_out)
{
   uint64_t est = 0;
   uint64_t num_robust_ifs = 0;
   const uint64_t depth = MAX2(info->max_deref_depth, 1u);

   /* Walk in the exact same reverse order as split_matrix_impl() so
    * pre-created split temporaries and per-element call instructions line
    * up 1:1 with consumption.
    */
   nir_foreach_block_reverse(block, impl) {
      nir_foreach_instr_reverse(instr, block) {
         if (instr->type == nir_instr_type_intrinsic) {
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            switch (intr->intrinsic) {
            case nir_intrinsic_cmat_construct: {
               struct split_mat *dst = find_split(info->split_mats, intr, 0);
               if (dst && get_num_splits(dst) > 1) {
                  dst->used = true;
                  if (!add_est_instrs(&est, (uint64_t)get_num_splits(dst) * (depth + 2)))
                     return false;
               }
               break;
            }
            case nir_intrinsic_cmat_copy:
            case nir_intrinsic_cmat_bitcast:
            case nir_intrinsic_cmat_unary_op:
            case nir_intrinsic_cmat_scalar_op: {
               struct split_mat *dst = find_split(info->split_mats, intr, 0);
               struct split_mat *src = find_split(info->split_mats, intr, 1);
               if (dst && get_num_splits(dst) > 1) {
                  dst->used = true;
                  if (src)
                     src->used = true;
                  if (!add_est_instrs(&est, (uint64_t)get_num_splits(dst) * (2 * depth + 2)))
                     return false;
               }
               break;
            }
            case nir_intrinsic_cmat_convert:
            case nir_intrinsic_cmat_transpose: {
               struct split_mat *dst = find_split(info->split_mats, intr, 0);
               struct split_mat *src = find_split(info->split_mats, intr, 1);
               if (dst || src) {
                  if (dst)
                     dst->used = true;
                  if (src)
                     src->used = true;
                  unsigned splits = dst ? get_num_splits(dst) : get_num_splits(src);
                  if (!add_est_instrs(&est, (uint64_t)splits * (2 * depth + 2)))
                     return false;
               }
               break;
            }
            case nir_intrinsic_cmat_binary_op: {
               struct split_mat *dst = find_split(info->split_mats, intr, 0);
               struct split_mat *src0 = find_split(info->split_mats, intr, 1);
               struct split_mat *src1 = find_split(info->split_mats, intr, 2);
               if (dst && get_num_splits(dst) > 1) {
                  dst->used = true;
                  if (src0)
                     src0->used = true;
                  if (src1)
                     src1->used = true;
                  if (!add_est_instrs(&est, (uint64_t)get_num_splits(dst) * (3 * depth + 2)))
                     return false;
               }
               break;
            }
            case nir_intrinsic_cmat_length: {
               struct glsl_cmat_description desc = nir_intrinsic_cmat_desc(intr);
               struct split_box box;
               if (split_desc(&desc, info, &box)) {
                  if (!add_est_instrs(&est, 4))
                     return false;
               }
               break;
            }
            case nir_intrinsic_cmat_insert: {
               struct split_mat *dst = find_split(info->split_mats, intr, 0);
               struct split_mat *src = find_split(info->split_mats, intr, 2);
               if (dst && get_num_splits(dst) > 1) {
                  dst->used = true;
                  if (src)
                     src->used = true;
                  if (!add_est_instrs(&est, 8 + (uint64_t)get_num_splits(dst) * (2 * depth + 6)))
                     return false;
               }
               break;
            }
            case nir_intrinsic_cmat_extract: {
               struct split_mat *src = find_split(info->split_mats, intr, 0);
               if (src && get_num_splits(src) > 1) {
                  src->used = true;
                  if (!add_est_instrs(&est, 8 + (uint64_t)get_num_splits(src) * (depth + 5)))
                     return false;
               }
               break;
            }
            case nir_intrinsic_cmat_muladd: {
               struct split_mat *r = find_split(info->split_mats, intr, 0);
               struct split_mat *a = find_split(info->split_mats, intr, 1);
               struct split_mat *b = find_split(info->split_mats, intr, 2);
               struct split_mat *c = find_split(info->split_mats, intr, 3);
               if (r || a || b || c) {
                  if (r) r->used = true;
                  if (a) a->used = true;
                  if (b) b->used = true;
                  if (c) c->used = true;
                  unsigned m_splits = r ? r->box.outer_rows : 1;
                  unsigned n_splits = r ? r->box.outer_cols : 1;
                  unsigned k_splits = (a && a->box.outer_cols > 1) ? a->box.outer_cols : 1;
                  uint64_t mn = (uint64_t)m_splits * n_splits;
                  if (!add_est_instrs(&est, mn * (2 * depth + (uint64_t)k_splits * (2 * depth + 2))))
                     return false;
                  /* Reserve a detached accumulator and its deref per output
                   * tile before publishing any changes to the shader. */
                  if (k_splits > 1) {
                     const struct glsl_type *type =
                        c ? glsl_without_array(c->new_type)
                          : nir_src_as_deref(intr->src[3])->type;
                     if (!add_est_instrs(&est, mn) ||
                         !prepare_split_temps(shader, info, type,
                                              "cmat_muladd_partial", (unsigned)mn))
                        return false;
                  }
               }
               break;
            }
            case nir_intrinsic_cmat_load:
            case nir_intrinsic_cmat_store: {
               bool is_load = intr->intrinsic == nir_intrinsic_cmat_load;
               struct split_mat *sp = find_split(info->split_mats, intr, !is_load);
               if (sp) {
                  sp->used = true;
                  unsigned splits = get_num_splits(sp);
                  nir_deref_instr *addr_deref = nir_src_as_deref(intr->src[is_load]);
                  bool robust = info->robust_ssbo && splits > 1 &&
                                addr_deref->def.bit_size == 32 &&
                                nir_deref_mode_is(addr_deref, nir_var_mem_ssbo);
                  if (robust) {
                     if (num_robust_ifs > UINT32_MAX - (splits - 1))
                        return false;
                     num_robust_ifs += splits - 1;
                  }
                  if (!add_est_instrs(&est, 20 + (uint64_t)splits * (depth + 24)))
                     return false;
               }
               break;
            }
            case nir_intrinsic_cmat_get_coordinate: {
               struct glsl_cmat_description desc = nir_intrinsic_cmat_desc(intr);
               struct split_box box;
               if (split_desc(&desc, info, &box)) {
                  if (!add_est_instrs(&est, 20))
                     return false;
               }
               break;
            }
            default:
               break;
            }
         } else if (instr->type == nir_instr_type_cmat_call) {
            nir_cmat_call_instr *call = nir_instr_as_cmat_call(instr);
            switch (call->op) {
            case nir_cmat_call_op_reduce: {
               struct split_mat *dst = find_call_split(info->split_mats, call, 0);
               struct split_mat *src = find_call_split(info->split_mats, call, 1);
               if (!dst && !src)
                  break;
               if (dst) dst->used = true;
               if (src) src->used = true;
               nir_cmat_reduce reduce = nir_cmat_call_reduce_flags(call);
               if (reduce & (NIR_CMAT_REDUCE_ROW | NIR_CMAT_REDUCE_COLUMN)) {
                  unsigned src_splits = src ? get_num_splits(src) : 1;
                  unsigned dst_splits = dst ? get_num_splits(dst) : 1;
                  const struct glsl_type *temp_type =
                     dst ? glsl_without_array(dst->new_type)
                         : nir_src_as_deref(call->params[0])->type;
                  if (!prepare_split_temps(shader, info, temp_type,
                                           "reduce_split_srcs", src_splits))
                     return false;
                  if (!add_est_instrs(&est, (uint64_t)src_splits * (depth + 5) +
                                            (uint64_t)dst_splits * (depth + 2)))
                     return false;
               } else if (reduce & NIR_CMAT_REDUCE_2X2) {
                  unsigned dst_splits = dst ? get_num_splits(dst) : 1;
                  if (!add_est_instrs(&est, (uint64_t)dst_splits * (5 * depth + 2)))
                     return false;
               }
               break;
            }
            case nir_cmat_call_op_reduce_finish: {
               struct split_mat *dst = find_call_split(info->split_mats, call, 0);
               struct split_mat *x = find_call_split(info->split_mats, call, 1);
               struct split_mat *y = find_call_split(info->split_mats, call, 2);
               if (dst && get_num_splits(dst) > 1) {
                  dst->used = true;
                  if (x) x->used = true;
                  if (y) y->used = true;
                  if (!add_est_instrs(&est, (uint64_t)get_num_splits(dst) * (3 * depth + 2)))
                     return false;
               }
               break;
            }
            case nir_cmat_call_op_per_element_op: {
               struct split_mat *dst = find_call_split(info->split_mats, call, 0);
               struct split_mat *src = find_call_split(info->split_mats, call, 3);
               if (dst && get_num_splits(dst) > 1) {
                  unsigned splits = get_num_splits(dst);
                  dst->used = true;
                  if (src) src->used = true;
                  for (unsigned j = 4; j < call->num_params; j++) {
                     if (nir_src_as_deref(call->params[j])) {
                        struct split_mat *s = find_call_split(info->split_mats, call, j);
                        if (s) s->used = true;
                     }
                  }
                  for (unsigned i = 0; i < splits; i++) {
                     nir_cmat_call_instr *nc = nir_cmat_call_instr_create(
                        shader, nir_cmat_call_op_per_element_op,
                        call->callee, NULL);
                     if (!nc)
                        return false;
                     nir_cmat_call_instr **slot =
                        util_dynarray_grow(&info->per_elem_calls,
                                           nir_cmat_call_instr *, 1);
                     if (!slot) {
                        nir_instr_destroy_detached(&nc->instr);
                        return false;
                     }
                     *slot = nc;
                  }
                  if (!add_est_instrs(&est, (uint64_t)splits * ((call->num_params + 2) * depth + 6)))
                     return false;
               }
               break;
            }
            case nir_cmat_call_op_tensor_load:
            case nir_cmat_call_op_tensor_store: {
               bool is_load = call->op != nir_cmat_call_op_tensor_store;
               struct split_mat *sp = find_call_split(info->split_mats, call, !is_load);
               if (sp && get_num_splits(sp) > 1) {
                  sp->used = true;
                  if (is_load) {
                     struct split_mat *clip = find_call_split(info->split_mats, call, 4);
                     if (clip) clip->used = true;
                  }
                  if (!add_est_instrs(&est, (uint64_t)get_num_splits(sp) * (2 * depth + 2)))
                     return false;
               }
               break;
            }
            default:
               break;
            }
         }
      }
   }

   *num_robust_ifs_out = (unsigned)num_robust_ifs;
   *est_instrs_out = (unsigned)est;
   return true;
}

static bool
prepare_detached_split_var(nir_shader *shader, struct split_info *info,
                           nir_variable *var)
{
   if (var->data.how_declared == nir_var_hidden)
      return true;

   struct hash_entry *entry = _mesa_hash_table_search(info->split_mats, var);
   if (!entry)
      return true;

   struct split_mat *split_mat = entry->data;
   if (!split_mat->used)
      return true;

   unsigned num_split = get_num_splits(split_mat);
   for (unsigned i = 0; i < num_split; i++) {
      nir_variable *nvar;
      if (!nir_variable_is_global(var)) {
         nvar = nir_local_variable_create_detached(shader, split_mat->new_type,
                                                   var->name);
      } else {
         nvar = nir_variable_create_detached(shader, var->data.mode,
                                             split_mat->new_type, var->name);
      }
      if (!nvar)
         return false;
      nvar->data.how_declared = nir_var_hidden;
      split_mat->split_vars[i] = nvar;
   }
   return true;
}

static void
destroy_detached_split_vars(nir_shader *shader, struct split_info *info)
{
   hash_table_foreach(info->split_mats, entry) {
      struct split_mat *split_mat = entry->data;
      if (!split_mat->split_vars)
         continue;
      unsigned num_split = get_num_splits(split_mat);
      for (unsigned i = 0; i < num_split; i++) {
         if (split_mat->split_vars[i]) {
            nir_variable_destroy_detached(shader, split_mat->split_vars[i]);
            split_mat->split_vars[i] = NULL;
         }
      }
   }
   util_dynarray_foreach(&info->split_temp_vars, nir_variable *, vp)
      nir_variable_destroy_detached(shader, *vp);
   util_dynarray_foreach(&info->per_elem_calls, nir_cmat_call_instr *, cp)
      nir_instr_destroy_detached(&(*cp)->instr);
}

static void
attach_split_var(nir_shader *shader, nir_function_impl *impl,
                 struct split_info *info, nir_variable *var)
{
   if (var->data.how_declared == nir_var_hidden)
      return;

   struct hash_entry *entry = _mesa_hash_table_search(info->split_mats, var);
   if (!entry)
      return;

   struct split_mat *split_mat = entry->data;
   if (!split_mat->used)
      return;

   unsigned num_split = get_num_splits(split_mat);
   for (unsigned i = 0; i < num_split; i++) {
      assert(split_mat->split_vars[i] != NULL);
      if (!nir_variable_is_global(var))
         nir_function_impl_add_variable(impl, split_mat->split_vars[i]);
      else
         nir_shader_add_variable(shader, split_mat->split_vars[i]);
   }
}

static bool
lower_dimensions(nir_shader *shader, nir_function_impl *impl,
                 const struct nir_lower_coopmat_args *args, bool *oom)
{
   void *mem_ctx = ralloc_context(NULL);
   if (!mem_ctx) {
      if (oom)
         *oom = true;
      return false;
   }
   struct hash_table *split_mats = _mesa_pointer_hash_table_create(mem_ctx);
   if (!split_mats) {
      ralloc_free(mem_ctx);
      if (oom)
         *oom = true;
      return false;
   }

   bool progress = false;

   struct split_info split_info = {
      .split_mats = split_mats,
      .split_temp_vars = UTIL_DYNARRAY_INIT,
      .per_elem_calls = UTIL_DYNARRAY_INIT,
      .m_gran = args->m_gran,
      .n_gran = args->n_gran,
      .k_gran = args->k_gran,
      .robust_ssbo = args->robust_ssbo,
   };

   /* Prepare all split mappings and scratch buffers before mutating IR. */
   nir_foreach_variable_in_shader(var, shader) {
      if (!prepare_split_var(&split_info, var))
         goto fail_oom;
   }
   nir_foreach_function_temp_variable (var, impl) {
      if (!prepare_split_var(&split_info, var))
         goto fail_oom;
   }

   unsigned max_depth = 0;
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_deref)
            max_depth = MAX2(max_depth,
                             deref_path_depth(nir_instr_as_deref(instr)));
      }
   }
   split_info.max_deref_depth = max_depth;

   unsigned num_robust_ifs = 0;
   unsigned est_instrs = 0;
   if (!plan_split_impl(shader, impl, &split_info, &num_robust_ifs, &est_instrs))
      goto fail_oom;

   if (split_info.max_splits > 0) {
      split_info.reduce_temp_derefs =
         ralloc_array(mem_ctx, nir_deref_instr *, split_info.max_splits);
      if (!split_info.reduce_temp_derefs)
         goto fail_oom;

      if (max_depth > 0) {
         split_info.deref_scratch =
            ralloc_array(mem_ctx, nir_deref_instr *, max_depth + 1);
         if (!split_info.deref_scratch)
            goto fail_oom;
      }

      /* Pre-create detached split variables ONLY for variables referenced by a
       * planned rewrite (avoiding dead variable mutations when no rewrite runs).
       */
      nir_foreach_variable_in_shader(var, shader) {
         if (!prepare_detached_split_var(shader, &split_info, var))
            goto fail_oom;
      }
      nir_foreach_function_temp_variable (var, impl) {
         if (!prepare_detached_split_var(shader, &split_info, var))
            goto fail_oom;
      }
   }

   if (num_robust_ifs > 0 &&
       !nir_cf_if_pool_init(&split_info.robust_if_pool, impl, num_robust_ifs,
                            nir_impl_max_block_preds(impl)))
      goto fail_oom;

   if (est_instrs > 0 && !nir_shader_reserve_gc_instrs(shader, est_instrs))
      goto fail_oom;

   /* Commit point: attach pre-created variables and rewrite IR with zero
    * fallible allocations.
    */
   if (split_info.max_splits > 0) {
      nir_foreach_variable_in_shader(var, shader)
         attach_split_var(shader, NULL, &split_info, var);
      nir_foreach_function_temp_variable (var, impl)
         attach_split_var(shader, impl, &split_info, var);
   }

   progress = split_matrix_impl(impl, &split_info);
   assert(split_info.split_temp_idx ==
          util_dynarray_num_elements(&split_info.split_temp_vars,
                                     nir_variable *));
   assert(split_info.per_elem_call_idx ==
          util_dynarray_num_elements(&split_info.per_elem_calls,
                                     nir_cmat_call_instr *));
   nir_cf_if_pool_fini(&split_info.robust_if_pool);
   util_dynarray_fini(&split_info.split_temp_vars);
   util_dynarray_fini(&split_info.per_elem_calls);
   ralloc_free(mem_ctx);
   return progress;

fail_oom:
   destroy_detached_split_vars(shader, &split_info);
   nir_cf_if_pool_fini(&split_info.robust_if_pool);
   util_dynarray_fini(&split_info.split_temp_vars);
   util_dynarray_fini(&split_info.per_elem_calls);
   ralloc_free(mem_ctx);
   if (oom)
      *oom = true;
   return false;
}

bool
nir_lower_cooperative_matrix_flexible_dimensions_checked(nir_shader *shader,
                                                         const struct nir_lower_coopmat_args *args,
                                                         bool *oom)
{
   if (oom)
      *oom = false;

   if (!shader->info.cs.has_cooperative_matrix)
      return false;

   nir_function_impl *impl = nir_shader_get_entrypoint(shader);

   bool local_oom = false;
   bool progress = lower_dimensions(shader, impl, args, &local_oom);
   if (local_oom && oom)
      *oom = true;

   nir_foreach_function_impl(fnim, shader)
      nir_progress(progress, fnim, 0);
   return progress;
}

bool
nir_lower_cooperative_matrix_flexible_dimensions(nir_shader *shader,
                                                 const struct nir_lower_coopmat_args *args)
{
   bool oom = false;
   bool progress =
      nir_lower_cooperative_matrix_flexible_dimensions_checked(shader, args,
                                                               &oom);
   if (unlikely(oom))
      abort();
   return progress;
}

/*
 * Cooperative block loads have a decode function.
 * It can take either a Buffer or PhysicalBuffer,
 * but only expects a PhysicalBuffer.
 * This helps finds the cast deref that casts the
 * result of load_param(1).
 */
static nir_deref_instr *
find_decode_deref(nir_function_impl *impl)
{
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_deref) {
            nir_deref_instr *deref = nir_instr_as_deref(instr);
            if (deref->deref_type != nir_deref_type_cast)
               continue;

            if (!nir_def_is_intrinsic(deref->parent.ssa))
               continue;

            nir_intrinsic_instr *parent_intrin = nir_def_as_intrinsic(deref->parent.ssa);
            if (parent_intrin->intrinsic != nir_intrinsic_load_param)
               continue;

            if (nir_intrinsic_param_idx(parent_intrin) != 1)
               continue;

            return deref;
         }
      }
   }
   return NULL;
}

void
nir_calc_tensor_derefs_init(nir_builder *b, struct nir_calc_tensor_info *info,
                            nir_cmat_call_instr *call)
{
   struct nir_cmat_tensor_load tensor_load = nir_cmat_call_tensor_load_info(call);
   nir_deref_instr *layout = nir_src_as_deref(call->params[2]);
   nir_tensor_clamp_mode clamp_mode = tensor_load.layout_clamp_mode;
   struct glsl_cmat_description orig_desc = nir_cmat_call_cmat_desc(call);
   bool is_store = call->op == nir_cmat_call_op_tensor_store;
   nir_deref_instr *cmat_deref = nir_src_as_deref(call->params[is_store]);
   struct glsl_cmat_description desc = *glsl_get_cmat_description(cmat_deref->type);
   bool add_clamp = false;

   info->row_imm_offset = tensor_load.split_row_index * desc.rows;
   info->col_imm_offset = tensor_load.split_col_index * desc.cols;
   info->desc = desc;
   info->view = NULL;
   if (tensor_load.tensor_view) {
      info->view = nir_src_as_deref(call->params[3]);
      for (unsigned p = 0; p < NIR_TENSOR_VIEW_MAX_PERMUTATIONS; p++)
         info->view_permutations[p] = tensor_load.view_permutations[p];
      info->view_has_dims = tensor_load.view_has_dims;
   }

   info->cols = orig_desc.cols;

   info->decode_fnptr = call->callee;
   info->decode_vec_fnptr = call->decode_vec_fn;

   if (is_store && clamp_mode != NIR_TENSOR_CLAMP_UNDEFINED)
      clamp_mode = NIR_TENSOR_CLAMP_CONSTANT;

   add_clamp = clamp_mode != NIR_TENSOR_CLAMP_UNDEFINED;
   info->clamp_mode = clamp_mode;
   if (info->clamp_mode == NIR_TENSOR_CLAMP_CONSTANT)
      info->clamp_value = nir_load_struct_field(b, layout, NIR_TENSOR_LAYOUT_CLAMP_VALUE);
   info->offsets = nir_load_struct_field(b, layout, NIR_TENSOR_LAYOUT_OFFSET);
   info->block_sizes = nir_load_struct_field(b, layout, NIR_TENSOR_LAYOUT_BLOCKSIZE);
   info->layout_dims = add_clamp ? nir_load_struct_field(b, layout, NIR_TENSOR_LAYOUT_LAYOUT_DIM) : NULL;
   info->spans = nir_load_struct_field(b, layout, NIR_TENSOR_LAYOUT_SPAN);
   info->strides = nir_load_struct_field(b, layout, NIR_TENSOR_LAYOUT_STRIDE);

   if (info->view) {
      info->clip_row_offset = nir_load_struct_field(b, info->view, NIR_TENSOR_VIEW_CLIP_ROW_OFFSET);
      info->clip_col_offset = nir_load_struct_field(b, info->view, NIR_TENSOR_VIEW_CLIP_COL_OFFSET);
      info->clip_col_span = nir_load_struct_field(b, info->view, NIR_TENSOR_VIEW_CLIP_COL_SPAN);
      info->clip_row_span = nir_load_struct_field(b, info->view, NIR_TENSOR_VIEW_CLIP_ROW_SPAN);

      if (info->view_has_dims) {
         info->view_dims = nir_load_struct_field(b, info->view, NIR_TENSOR_VIEW_DIM);
         info->view_strides = nir_load_struct_field(b, info->view, NIR_TENSOR_VIEW_STRIDE);
      } else {
         info->view_dims = info->spans;
         info->view_strides = NULL;
      }
   }
}

static nir_def *
nir_calc_tensor_view_linear(nir_builder *b,
                            struct nir_calc_tensor_info *info,
                            nir_def *row, nir_def *col)
{
   nir_def *clipped_row = nir_ior(b,
                                  nir_ult(b, row, info->clip_row_offset),
                                  nir_uge(b, row, nir_iadd(b, info->clip_row_span, info->clip_row_offset)));
   nir_def *clipped_col = nir_ior(b,
                                  nir_ult(b, col, info->clip_col_offset),
                                  nir_uge(b, col, nir_iadd(b, info->clip_col_span, info->clip_col_offset)));
   nir_def *unclipped = nir_inot(b, nir_ior(b, clipped_row, clipped_col));

   info->clipped_if = info->if_pool
      ? nir_push_if_from_pool(b, unclipped, info->if_pool)
      : nir_push_if(b, unclipped);

   row = nir_isub(b, row, info->clip_row_offset);
   col = nir_isub(b, col, info->clip_col_offset);

   /* matrixCoordToLinear */

   nir_def *width = nir_umin(b, nir_imm_int(b, info->cols), info->clip_col_span);
   nir_def *idx = nir_iadd(b, nir_imul(b, row, width), col);

   int nc = info->view_dims->num_components;
   nir_def *view_coord[5];
   for (int dim = nc - 1; dim >= 0; dim--) {
      uint32_t i = info->view_permutations[dim];
      nir_def *view_dim = nir_channel(b, info->view_dims, i);
      view_coord[i] = nir_umod(b, idx, view_dim);
      idx = nir_udiv(b, idx, view_dim);
   }

   /* viewCoordToLinear */
   nir_def *stride[5];
   if (info->view_strides) {
      for (int dim = 0; dim < nc; dim++) {
         stride[dim] = nir_channel(b, info->view_strides, dim);
      }
   } else {
      stride[nc - 1] = nir_imm_int(b, 1);
      for (int dim = nc - 2; dim >= 0; --dim) {
         stride[dim] = nir_imul(b, stride[dim + 1], nir_channel(b, info->spans, dim + 1));
      }
   }

   idx = nir_imm_int(b, 0);
   for (int dim = nc - 1; dim >= 0; --dim) {
      idx = nir_iadd(b, idx, nir_imul(b, view_coord[dim], stride[dim]));
   }
   return idx;
}

/* The byte offset of a storage buffer deref in its binding, 64 bits wide so
 * that it does not wrap: the offsets of the members and array elements it
 * names (array indices signed), which the explicit I/O lowering adds in 32
 * bits, from the pointer they start at. A descriptor's pointer is at the
 * start of its binding. Any other pointer (one selected at run time, from a
 * phi, a function parameter or a variable) is at the offset its address
 * holds, 32 bits wide, read at run time.
 */
static nir_def *
deref_binding_offset(nir_builder *b, nir_deref_instr *deref)
{
   nir_deref_instr *parent = nir_deref_instr_parent(deref);
   switch (deref->deref_type) {
   case nir_deref_type_cast: {
      if (parent)
         return deref_binding_offset(b, parent);
      nir_intrinsic_instr *desc = nir_src_as_intrinsic(deref->parent);
      if (desc && desc->intrinsic == nir_intrinsic_load_vulkan_descriptor)
         return nir_imm_int64(b, 0);
      return nir_u2u64(b, nir_deref_buffer_offset(b, 32, &deref->def));
   }
   case nir_deref_type_struct:
      return nir_iadd_imm(b, deref_binding_offset(b, parent),
                          glsl_get_struct_field_offset(parent->type,
                                                       deref->strct.index));
   case nir_deref_type_array:
   case nir_deref_type_ptr_as_array:
      return nir_iadd(b, deref_binding_offset(b, parent),
                      nir_imul_imm(b, nir_i2i64(b, deref->arr.index.ssa),
                                   nir_deref_instr_array_stride(deref)));
   default:
      return nir_imm_int64(b, 0);
   }
}

/*
 * The element index to access `count` elements of `bytes` bytes each at
 * element idx from ptr, in memory other than global. Its byte offsets are 32
 * bits wide: the explicit I/O lowering adds idx times bytes to ptr's own
 * offset in its binding (a member's or an array element's) in 32 bits, which
 * wraps into the binding where the elements' end passes 2^32 (or where ptr
 * is before the binding). Such an index is replaced by one whose elements
 * end at 2^32 after that sum, past any binding, so that with robust buffer
 * access the access is out of range (a load gives zero, a store is dropped);
 * without it, the access is past the binding, undefined as it was. Other
 * indices are left as they are.
 */
nir_def *
nir_cap_tensor_index(nir_builder *b, nir_deref_instr *ptr, nir_def *idx,
                     unsigned bytes, unsigned count)
{
   assert(util_is_power_of_two_nonzero(bytes) && idx->bit_size == 32 &&
          ptr->def.bit_size == 32);
   unsigned size = bytes * count;
   nir_def *base = nir_deref_mode_is(ptr, nir_var_mem_ssbo)
      ? deref_binding_offset(b, ptr) : nir_imm_int64(b, 0);
   /* The index whose elements end at 2^32 after the 32-bit sum, which is
    * the last one whose elements end at or below 2^32 where ptr's offset is
    * from 0 to 2^32 - size.
    */
   nir_def *last = nir_ushr_imm(b, nir_isub(b, nir_imm_int(b, -size),
                                            nir_u2u32(b, base)),
                                util_logbase2(bytes));
   nir_def *base_ok = nir_ult_imm(b, base, (1ull << 32) - size + 1);
   return nir_bcsel(b, base_ok, nir_umin(b, idx, last), last);
}

nir_def *
nir_calc_tensor_derefs(nir_builder *b, struct nir_calc_tensor_info *info,
                       nir_def *row, nir_def *col,
                       nir_deref_instr **iter_deref_p)
{
   nir_def *idx;
   nir_def *span_coord[5];

   col = nir_iadd_imm(b, col, info->col_imm_offset);
   row = nir_iadd_imm(b, row, info->row_imm_offset);

   nir_deref_instr *iter_deref = *iter_deref_p;
   iter_deref = nir_build_deref_cast(b, &iter_deref->def, iter_deref->modes,
                                     glsl_scalar_type(info->desc.element_type),
                                     glsl_base_type_bit_size(info->desc.element_type) / 8);

   if (info->view) {
      idx = nir_calc_tensor_view_linear(b, info, row, col);
   } else {
      /* matrixCoordToLinear */
      idx = nir_iadd(b, nir_imul_imm(b, row, info->cols), col);
   }

   /* linearToSpanCoord */
   int nc = info->spans->num_components;

   for (int dim = nc - 1; dim >= 0; dim--) {
      nir_def *span_dim = nir_channel(b, info->spans, dim);
      span_coord[dim] = nir_umod(b, idx, span_dim);
      idx = nir_udiv(b, idx, span_dim);
   }

   /* spanCoordToTensorCoord */
   nir_def *block_coord[5];
   nir_def *coord_in_block[5];

   info->do_clamp = nir_imm_false(b);
   nir_def *empty = nir_imm_false(b);
   for (unsigned dim = 0; dim < nc; dim++) {
      nir_def *c = nir_iadd(b, span_coord[dim], nir_channel(b, info->offsets, dim));

      /* The coordinate is signed and the dimension unsigned: a coordinate
       * that is not negative is compared with it unsigned, and the repeating
       * clamp modes divide the coordinate's magnitude (2^31 for INT32_MIN).
       */
      nir_def *negative = nir_ilt_imm(b, c, 0);
      nir_def *magnitude = nir_bcsel(b, negative, nir_ineg(b, c), c);
      nir_def *this_clamp;
      if (info->clamp_mode != NIR_TENSOR_CLAMP_UNDEFINED) {
         this_clamp = nir_ior(b, negative, nir_uge(b, c, nir_channel(b, info->layout_dims, dim)));
         info->do_clamp = nir_ior(b, info->do_clamp, this_clamp);
         empty = nir_ior(b, empty, nir_ieq_imm(b, nir_channel(b, info->layout_dims, dim), 0));
      } else
         this_clamp = nir_imm_false(b);

      nir_def *c_clamped = c;
      switch (info->clamp_mode) {
      case NIR_TENSOR_CLAMP_UNDEFINED:
      case NIR_TENSOR_CLAMP_CONSTANT:
         c_clamped = nir_imm_int(b, 0);
         break;
      case NIR_TENSOR_CLAMP_EDGE:
         c_clamped = nir_umin(b, nir_imax_imm(b, c, 0), nir_iadd_imm(b, nir_channel(b, info->layout_dims, dim), -1));
         break;
      case NIR_TENSOR_CLAMP_REPEAT: {
         /* the remainder of the floored division: dimX - rem below zero */
         nir_def *dimX = nir_channel(b, info->layout_dims, dim);
         nir_def *rem = nir_umod(b, magnitude, dimX);
         nir_def *below = nir_iand(b, negative, nir_ine_imm(b, rem, 0));
         c_clamped = nir_bcsel(b, below, nir_isub(b, dimX, rem), rem);
         break;
      }
      case NIR_TENSOR_CLAMP_REPEAT_MIRRORED: {
         /* The period, 2 * dimX - 2, may not fit in 32 bits. The reflection
          * of c is that of -c, and |c| lies in pass |c| / (dimX - 1) over
          * the dimension: forwards in the even passes, backwards in the odd
          * ones. A dimension of one repeats its only element.
          */
         nir_def *last = nir_iadd_imm(b, nir_channel(b, info->layout_dims, dim), -1);
         nir_def *length = nir_umax_imm(b, last, 1);
         nir_def *pass = nir_udiv(b, magnitude, length);
         nir_def *rem = nir_isub(b, magnitude, nir_imul(b, pass, length));
         c_clamped = nir_bcsel(b, nir_ine_imm(b, nir_iand_imm(b, pass, 1), 0),
                               nir_isub(b, last, rem), rem);
         break;
      }
      }

      if (info->clamp_mode != NIR_TENSOR_CLAMP_UNDEFINED)
         c = nir_bcsel(b, this_clamp, c_clamped, c);
      if (info->decode_fnptr)
         coord_in_block[dim] = nir_umod(b, c, nir_channel(b, info->block_sizes, dim));
      block_coord[dim] = nir_udiv(b, c, nir_channel(b, info->block_sizes, dim));
   }

   /* An element outside the tensor with a constant clamp is neither read
    * nor written (nor decoded): the clamp value replaces it, a store is
    * discarded. With clamp to edge, repeat or mirrored repeat, a tensor with
    * a dimension of zero has no element to clamp to; such an element is not
    * read either, and a load gives zero.
    */
   switch (info->clamp_mode) {
   case NIR_TENSOR_CLAMP_UNDEFINED:
      info->skip = NULL;
      info->skip_value = NULL;
      break;
   case NIR_TENSOR_CLAMP_CONSTANT:
      info->skip = info->do_clamp;
      info->skip_value = info->clamp_value;
      break;
   default:
      info->skip = empty;
      info->skip_value = nir_imm_int(b, 0);
      break;
   }

   /* tensorCoordToLinear */
   idx = nir_imm_int(b, 0);
   for (unsigned dim = 0; dim < nc; dim++) {
      idx = nir_iadd(b, idx, nir_imul(b, block_coord[dim], nir_channel(b, info->strides, dim)));
   }

   nir_function *decode_fn;
   if (info->decode_vec_fnptr && info->use_vec_decode)
      decode_fn = info->decode_vec_fnptr;
   else
      decode_fn = info->decode_fnptr;

   if (decode_fn) {
      const struct glsl_type *out_type = glsl_get_bare_type(decode_fn->params[0].type);
      nir_variable *decode_out_tmp;
      nir_call_instr *call;
      if (info->decode_pool) {
         nir_tensor_decode_pool_take(b->impl, info->decode_pool, decode_fn,
                                     &decode_out_tmp, &call);
      } else {
         decode_out_tmp = nir_local_variable_create(b->impl, out_type, "decode_vec_tmp");
         call = nir_call_instr_create(b->shader, decode_fn);
      }
      nir_deref_instr *decode_out_tmp_deref = nir_build_deref_var(b, decode_out_tmp);
      unsigned stride = decode_fn->cmat_decode_stride;
      nir_deref_instr *param_deref =
         stride ? NULL : find_decode_deref(decode_fn->impl);
      if (!stride && param_deref)
         stride = glsl_get_explicit_size(param_deref->type, true);

      /*
       * The first parameter must be a pointer type with storage class PhysicalStorageBuffer,
       * and the parameter is filled a pointer computed by multiplying the index returned by
       * matrixCoordToTensorElement(WithView) by the size of the pointee type.
       */
      nir_def *idx_def;
      if (stride) {
         const struct glsl_type *type =
            param_deref ? param_deref->type : glsl_uint8_t_type();
         nir_deref_instr *idx_deref =
            nir_build_deref_cast(b, &iter_deref->def, iter_deref->modes,
                                 type, stride);
         idx_deref = nir_build_deref_ptr_as_array(b, idx_deref, nir_u2uN(b, idx, iter_deref->def.bit_size));
         idx_def = &idx_deref->def;
      } else
         idx_def = nir_undef(b, decode_fn->params[1].num_components, decode_fn->params[1].bit_size);

      call->params[0] = nir_src_for_ssa(&decode_out_tmp_deref->def);
      call->params[1] = nir_src_for_ssa(idx_def);
      for (unsigned dim = 0; dim < nc; dim++) {
         call->params[2 + dim] = nir_src_for_ssa(block_coord[dim]);
         call->params[2 + nc + dim] = nir_src_for_ssa(coord_in_block[dim]);
      }
      nir_def *skipped = NULL;
      if (info->skip) {
         /* A vector decode returns one value per element of its vector. */
         skipped = nir_u2uN(b, info->skip_value, glsl_get_bit_size(out_type));
         if (glsl_get_vector_elements(out_type) > 1)
            skipped = nir_replicate(b, skipped, glsl_get_vector_elements(out_type));
      }
      nir_if *nif = NULL;
      if (info->skip) {
         nif = info->if_pool
            ? nir_push_if_from_pool(b, nir_inot(b, info->skip), info->if_pool)
            : nir_push_if(b, nir_inot(b, info->skip));
      }
      nir_builder_instr_insert(b, &call->instr);
      idx = nir_load_deref(b, decode_out_tmp_deref);
      if (nif) {
         nir_pop_if(b, nif);
         idx = nir_if_phi(b, idx, skipped);
      }
   } else {
      /* A byte offset in 32-bit non-global memory is 32 bits wide: an index
       * whose element's end in the binding passes 2^32 is replaced, so that
       * it does not wrap into the binding. 64-bit pointers (global memory and
       * 64-bit-indexed storage buffers) widen the offset to 64 bits and do not
       * wrap at 2^32.
       */
      nir_def *at = idx;
      if (!nir_deref_mode_may_be(iter_deref, nir_var_mem_global) &&
          iter_deref->def.bit_size == 32) {
         unsigned bytes = glsl_base_type_bit_size(info->desc.element_type) / 8;
         at = nir_cap_tensor_index(b, iter_deref, idx, bytes, 1);
      }
      *iter_deref_p = nir_build_deref_ptr_as_array(b, iter_deref, nir_u2uN(b, at, iter_deref->def.bit_size));
   }

   return idx;
}

