# Copyright © 2017 Broadcom
# SPDX-License-Identifier: MIT

libkmsrowinsys = static_library(
  'kmsrowinsys',
  files('kmsro_drm_winsys.c'),
  include_directories : [
    inc_src, inc_include, inc_loader,
    inc_gallium, inc_gallium_aux, inc_gallium_winsys,
  ],
  link_with : libloader,
  c_args : [renderonly_drivers_c_args],
  gnu_symbol_visibility : 'hidden',
  dependencies: [dep_libdrm, idep_mesautil],
)

driver_kmsro = declare_dependency(
  compile_args : '-DGALLIUM_KMSRO',
  link_with : libkmsrowinsys,
)

if with_tests and with_gallium_aurora and with_gallium_zink and host_machine.system() == 'linux'
  # Compile just the two routes under test, even in multi-driver builds.
  cache_test = executable(
    'kmsro-screen-cache',
    files(
      'test-screen-cache.c',
      'kmsro_drm_winsys.c',
      '../../aurora/drm/asahi_drm_winsys.c',
      '../../zink/drm/zink_drm_winsys.c',
      '../../../auxiliary/util/u_screen.c',
    ),
    include_directories : [
      inc_src, inc_include, inc_loader, inc_gallium, inc_gallium_aux,
      inc_gallium_winsys, inc_gallium_drivers,
    ],
    c_args : ['-DGALLIUM_AURORA', '-DGALLIUM_ZINK'],
    dependencies : [dep_libdrm, idep_mesautil],
    link_args : ['-Wl,--wrap=os_dupfd_cloexec'],
  )
  foreach mode : ['agx', 'zink', 'early', 'late', 'dup', 'reject', 'direct']
    test('kmsro-screen-cache-' + mode, cache_test, args : [mode], suite : ['gallium'])
  endforeach
endif
