# Copyright © 2018 Intel Corporation
# SPDX-License-Identifier: MIT

if not with_platform_windows
  test(
    'st_format_test',
    executable(
      'st_format_test',
      ['st_format.c'],
      include_directories : [inc_include, inc_src, inc_mesa, inc_gallium, inc_gallium_aux],
      link_with : [libmesa, libglapi, libgallium],
      dependencies : [idep_gtest, idep_mesautil],
    ),
    suite : ['st_mesa'],
  )
endif

if with_opengl and with_gallium_softpipe and host_machine.system() == 'linux'
  test(
    'st_fp64_link_oom',
    executable(
      'st_fp64_link_oom',
      ['st_fp64_link_oom.c', main_api_exec_decl_h, main_dispatch_h],
      include_directories : [inc_include, inc_src, inc_mesa, inc_gallium,
                             inc_gallium_aux, inc_gallium_winsys],
      link_with : [libmesa, libglapi, libsoftpipe, libws_null, libgallium,
                   libgalliumvl_stub],
      dependencies : [idep_nir, idep_mesautil, dep_llvm, dep_m, dep_thread, dep_dl],
      link_args : [cc.get_supported_link_arguments('-fno-lto'),
                   '-Wl,--wrap=glsl_float64_funcs_to_nir',
                   '-Wl,--wrap=nir_lower_doubles_checked',
                   '-Wl,--wrap=nir_cf_block_pool_init',
                   '-Wl,--wrap=ralloc_array_size'],
    ),
    # Exercise desktop compute linking on a surfaceless Softpipe context.
    # This test never dispatches the shader.
    env : ['MESA_GL_VERSION_OVERRIDE=4.3', 'MESA_GLSL_VERSION_OVERRIDE=430',
           'MESA_SHADER_CACHE_DISABLE=true'],
    suite : ['st_mesa'],
  )
endif
