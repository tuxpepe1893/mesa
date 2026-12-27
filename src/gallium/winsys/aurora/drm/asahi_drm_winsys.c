/*
 * Copyright 2014 Broadcom
 * Copyright 2018 Alyssa Rosenzweig
 * SPDX-License-Identifier: MIT
 */

#include <errno.h>
#include <fcntl.h>
#include <unistd.h>

#include "pipe/p_screen.h"
#include "util/format/u_format.h"
#include "util/macros.h"
#include "util/os_file.h"
#include "util/u_math.h"
#include "util/u_memory.h"
#include "util/u_screen.h"

#include "aurora/agx_public.h"
#include "drm-uapi/drm.h"
#include "renderonly/renderonly.h"
#include "asahi_drm_public.h"

/* The lookup invokes its callback synchronously, only on a cache miss. */
struct asahi_screen_config {
   struct pipe_screen_config base;
   bool *fd_taken;
};

static struct pipe_screen *
asahi_screen_create(int fd, const struct pipe_screen_config *config,
                    struct renderonly *ro)
{
   const struct asahi_screen_config *lookup =
      container_of(config, const struct asahi_screen_config, base);

   return agx_screen_create_with_fd_status(fd, ro, config, lookup->fd_taken);
}

struct pipe_screen *
asahi_drm_screen_create(int fd, const struct pipe_screen_config *config)
{
   return asahi_drm_screen_create_renderonly(fd, NULL, config);
}

struct pipe_screen *
asahi_drm_screen_create_renderonly(int fd, struct renderonly *ro,
                                   const struct pipe_screen_config *config)
{
   int gpu_fd = os_dupfd_cloexec(fd);
   if (gpu_fd < 0)
      return NULL;

   bool fd_taken = false;
   const struct asahi_screen_config lookup = {
      .base = *config,
      .fd_taken = &fd_taken,
   };
   struct pipe_screen *screen =
      u_pipe_screen_lookup_or_create(gpu_fd, &lookup.base, ro,
                                     asahi_screen_create);

   /* Keep the cached screen's own key live. A hit, cache allocation failure
    * or early device-open failure leaves our duplicate unclaimed.
    */
   if (!fd_taken) {
      int saved_errno = errno;
      close(gpu_fd);
      errno = saved_errno;
   }
   return screen;
}
