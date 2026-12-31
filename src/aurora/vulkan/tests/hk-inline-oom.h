/* SPDX-License-Identifier: MIT */
#pragma once

#include "compiler/nir/nir_control_flow.h"

/* Inject only the selected inliner pool's block pointer allocation. */
static unsigned fail_pool, pool_calls, fail_count;

bool __real_nir_cf_block_pool_init(nir_cf_block_pool *, nir_function_impl *,
                                   unsigned, unsigned);
bool __wrap_nir_cf_block_pool_init(nir_cf_block_pool *, nir_function_impl *,
                                   unsigned, unsigned);
void *__real_ralloc_array_size(const void *, size_t, unsigned);
void *__wrap_ralloc_array_size(const void *, size_t, unsigned);

bool
__wrap_nir_cf_block_pool_init(nir_cf_block_pool *pool, nir_function_impl *impl,
                              unsigned count, unsigned pred_cap)
{
   if (++pool_calls == fail_pool) {
      CHECK(count == 1 || count == 2);
      fail_count = count;
   }

   bool ok = __real_nir_cf_block_pool_init(pool, impl, count, pred_cap);
   CHECK(!fail_count);
   return ok;
}

void *
__wrap_ralloc_array_size(const void *ctx, size_t size, unsigned count)
{
   if (fail_count) {
      CHECK(!ctx && size == sizeof(nir_block *) && count == fail_count);
      fail_count = 0;
      fail_pool = 0;
      return NULL;
   }
   return __real_ralloc_array_size(ctx, size, count);
}
