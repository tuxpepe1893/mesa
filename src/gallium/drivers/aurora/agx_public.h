/*
 * Copyright 2010 Red Hat Inc.
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

struct pipe_screen;
struct pipe_screen_config;
struct renderonly;

struct pipe_screen *agx_screen_create(int fd, struct renderonly *ro,
                                      const struct pipe_screen_config *config);

/* Set *fd_taken when AGX takes responsibility for fd, including on a later
 * initialization error. A NULL screen alone does not imply that fd is free.
 */
struct pipe_screen *
agx_screen_create_with_fd_status(int fd, struct renderonly *ro,
                                 const struct pipe_screen_config *config,
                                 bool *fd_taken);

#ifdef __cplusplus
}
#endif
