/* SPDX-License-Identifier: MIT */

#include "compiler/nir/nir_control_flow.h"
#include "gallium/drivers/softpipe/sp_public.h"
#include "glapi/glapi/gen/api_exec_decl.h"
#include "pipe/p_screen.h"
#include "state_tracker/st_context.h"
#include "sw/null/null_sw_winsys.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(expr)                                                            \
   do {                                                                        \
      if (!(expr)) {                                                           \
         fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #expr);           \
         exit(1);                                                              \
      }                                                                        \
   } while (0)

/* Ordinary GLSL linking can inline generated helpers before reaching FP64.
 * Count the pools only within library preparation or operation lowering.
 */
static unsigned fail_pool, pool_calls, fail_count;
static bool in_fp64;

nir_shader *__real_glsl_float64_funcs_to_nir(
   struct gl_context *, const nir_shader_compiler_options *);
nir_shader *__wrap_glsl_float64_funcs_to_nir(
   struct gl_context *, const nir_shader_compiler_options *);
bool __real_nir_lower_doubles_checked(nir_shader *, const nir_shader *,
                                      nir_lower_doubles_options, bool *);
bool __wrap_nir_lower_doubles_checked(nir_shader *, const nir_shader *,
                                      nir_lower_doubles_options, bool *);

nir_shader *
__wrap_glsl_float64_funcs_to_nir(struct gl_context *ctx,
                                const nir_shader_compiler_options *options)
{
   in_fp64 = true;
   nir_shader *lib = __real_glsl_float64_funcs_to_nir(ctx, options);
   in_fp64 = false;
   return lib;
}

bool
__wrap_nir_lower_doubles_checked(nir_shader *shader, const nir_shader *softfp64,
                                 nir_lower_doubles_options options, bool *oom)
{
   in_fp64 = softfp64 && (options & nir_lower_fp64_full_software);
   bool progress = __real_nir_lower_doubles_checked(shader, softfp64, options, oom);
   in_fp64 = false;
   return progress;
}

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
   if (in_fp64 && ++pool_calls == fail_pool)
      fail_count = count;
   bool ok = __real_nir_cf_block_pool_init(pool, impl, count, pred_cap);
   CHECK(!fail_count);
   return ok;
}

void *
__wrap_ralloc_array_size(const void *ctx, size_t size, unsigned count)
{
   if (fail_count) {
      CHECK(!ctx && size == sizeof(nir_block *) && count == fail_count);
      fail_count = fail_pool = 0;
      return NULL;
   }
   return __real_ralloc_array_size(ctx, size, count);
}

static bool
link_program(GLuint program, char *log, GLsizei size)
{
   _mesa_LinkProgram(program);
   GLint status = -1;
   _mesa_GetProgramiv(program, GL_LINK_STATUS, &status);
   _mesa_GetProgramInfoLog(program, size, NULL, log);
   CHECK(status == GL_FALSE || status == GL_TRUE);
   return status == GL_TRUE;
}

static void
test_link(unsigned pool)
{
   struct pipe_screen *screen = softpipe_create_screen(null_sw_create());
   CHECK(screen);
   /* Exercise full software lowering on a surfaceless software screen. */
   nir_shader_compiler_options options = *screen->nir_options[MESA_SHADER_COMPUTE];
   options.lower_doubles_options |= nir_lower_fp64_full_software;
   screen->nir_options[MESA_SHADER_COMPUTE] = &options;
   struct pipe_context *pipe = screen->context_create(screen, NULL, 0);
   CHECK(pipe);
   const struct st_config_options config = {0};
   struct st_context *st =
      st_create_context(API_OPENGL_CORE, pipe, NULL, NULL, &config, false, false);
   CHECK(st && st_api_make_current(st, NULL, NULL));
   const GLchar *source =
      "#version 430\n"
      "layout(local_size_x = 1) in;\n"
      "layout(std430) buffer Data { double x, y, z; };\n"
      "void main() { z = x + y; }\n";
   GLuint shader = _mesa_CreateShader(GL_COMPUTE_SHADER);
   CHECK(shader);
   _mesa_ShaderSource(shader, 1, &source, NULL);
   _mesa_CompileShader(shader);
   GLint compiled;
   char log[4096];
   _mesa_GetShaderiv(shader, GL_COMPILE_STATUS, &compiled);
   if (!compiled) {
      _mesa_GetShaderInfoLog(shader, sizeof(log), NULL, log);
      fprintf(stderr, "%s\n", log);
   }
   CHECK(compiled);
   GLuint program = _mesa_CreateProgram();
   CHECK(program);
   _mesa_AttachShader(program, shader);

   for (unsigned warm = 0; warm < 2; ++warm) {
      CHECK(!!st->ctx->SoftFP64 == warm);
      pool_calls = 0;
      fail_pool = pool;
      CHECK(!link_program(program, log, sizeof(log)));
      CHECK(!fail_pool && pool_calls == pool);
      CHECK(strstr(log, warm ? "software FP64 operation" : "software FP64 library"));
      CHECK(!!st->ctx->SoftFP64 == warm);
      pool_calls = 0;
      if (!link_program(program, log, sizeof(log))) {
         fprintf(stderr, "retry failed: %s\n", log);
         exit(1);
      }
      CHECK(pool_calls >= 2 && st->ctx->SoftFP64);
   }

   _mesa_DeleteShader(shader);
   _mesa_DeleteProgram(program);
   st_destroy_context(st);
   screen->destroy(screen);
}

int
main(void)
{
   test_link(1);
   test_link(2);
   return 0;
}
