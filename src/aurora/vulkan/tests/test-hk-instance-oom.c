/* SPDX-License-Identifier: MIT */

#include "compiler/glsl_types.h"
#include "hk_entrypoints.h"
#include "util/ralloc.h"

#include <stdlib.h>

#define CHECK(expr) do { if (!(expr)) abort(); } while (0)

static enum { NONE, ROOT, LINEAR } fail_at;

void *__real_ralloc_context(const void *ctx);
void *__wrap_ralloc_context(const void *ctx);
linear_ctx *__real_linear_context(void *ctx);
linear_ctx *__wrap_linear_context(void *ctx);

void *
__wrap_ralloc_context(const void *ctx)
{
   if (fail_at == ROOT && !ctx) {
      fail_at = NONE;
      return NULL;
   }
   return __real_ralloc_context(ctx);
}

linear_ctx *
__wrap_linear_context(void *ctx)
{
   if (fail_at == LINEAR) {
      fail_at = NONE;
      return NULL;
   }
   return __real_linear_context(ctx);
}

int
main(void)
{
   const VkApplicationInfo app = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
      .pApplicationName = "hk instance allocation test",
      .pEngineName = "test",
   };
   const VkInstanceCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &app,
   };

   for (unsigned i = 0; i < 2; i++) {
      VkInstance instance = VK_NULL_HANDLE;
      fail_at = i ? LINEAR : ROOT;
      CHECK(hk_CreateInstance(&info, NULL, &instance) ==
            VK_ERROR_OUT_OF_HOST_MEMORY);
      CHECK(fail_at == NONE && instance == VK_NULL_HANDLE);
      CHECK(glsl_array_type(glsl_float_type(), 16, 0) == NULL);

      CHECK(hk_CreateInstance(&info, NULL, &instance) == VK_SUCCESS);
      CHECK(glsl_array_type(glsl_float_type(), 16, 0) != NULL);
      hk_DestroyInstance(instance, NULL);
      CHECK(glsl_array_type(glsl_float_type(), 16, 0) == NULL);
   }

   return 0;
}
