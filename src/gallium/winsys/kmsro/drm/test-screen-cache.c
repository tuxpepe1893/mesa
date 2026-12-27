/* SPDX-License-Identifier: MIT */

/* Exercise the real KMSRO, AGX and Zink winsys paths and screen cache.
 * Use pipe descriptors for one render node and stub only device operations.
 */
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <xf86drm.h>

#include "aurora/agx_public.h"
#include "aurora/drm/asahi_drm_public.h"
#include "kmsro_drm_public.h"
#include "loader.h"
#include "pipe/p_screen.h"
#include "pipe-loader/pipe_loader.h"
#include "renderonly/renderonly.h"
#include "util/os_file.h"
#include "zink/zink_public.h"

#define CHECK(expr) do { \
   if (!(expr)) { \
      fprintf(stderr, "%s:%d: %s failed\n", __FILE__, __LINE__, #expr); \
      abort(); \
   } \
} while (0)

static int node[2], loader_fd, ro_fd, agx_fd, screen_fd, recycled = -1;
static struct renderonly *owner;
static unsigned agx_calls, zink_calls, destroys;
static bool fail_dup, fail_early, fail_late, reject_zink;

static void
check_closed(int fd)
{
   CHECK(fd >= 0 && fcntl(fd, F_GETFD) == -1 && errno == EBADF);
}

static void
check_alias(int fd, int original)
{
   CHECK(fd >= 0 && fd != original);
   int same = os_same_file_description(fd, original);
   if (same >= 0)
      CHECK(same == 0);

   /* kcmp and F_DUPFD_QUERY are not universally available. Prove that
    * both descriptors share file status flags, even in that case.
    */
   int flags = fcntl(original, F_GETFL);
   CHECK(flags >= 0 && fcntl(fd, F_GETFL) == flags);
   CHECK(fcntl(fd, F_SETFL, flags ^ O_NONBLOCK) == 0);
   CHECK(fcntl(original, F_GETFL) == (flags ^ O_NONBLOCK));
   CHECK(fcntl(original, F_SETFL, flags) == 0);
   CHECK(fcntl(fd, F_GETFL) == flags);
}

static void
check_live(int fd)
{
   CHECK(fcntl(fd, F_GETFD) >= 0);
   if (fd != node[0])
      check_alias(fd, node[0]);
}

int
drmGetNodeTypeFromFd(int fd)
{
   CHECK(fd == node[1]);
   return DRM_NODE_PRIMARY;
}

int *
pipe_loader_get_compatible_render_capable_device_fds(int fd, unsigned *count)
{
   int *fds = malloc(sizeof(*fds));
   CHECK(fds && fd == node[1]);
   *count = 1;
   loader_fd = fds[0] = dup(node[0]);
   check_live(loader_fd);
   return fds;
}

char *
loader_get_kernel_driver_name(int fd)
{
   ro_fd = fd;
   check_live(fd);
   return strdup("aurora-agx");
}

struct renderonly_scanout *
renderonly_create_gpu_import_for_resource(struct pipe_resource *res,
                                          struct renderonly *ro,
                                          struct winsys_handle *handle)
{
   abort();
}

struct renderonly_scanout *
renderonly_create_kms_dumb_buffer_for_resource(struct pipe_resource *res,
                                               struct renderonly *ro,
                                               struct winsys_handle *handle)
{
   abort();
}

int __real_os_dupfd_cloexec(int fd);
int __wrap_os_dupfd_cloexec(int fd);

int
__wrap_os_dupfd_cloexec(int fd)
{
   check_live(fd);
   if (fail_dup) {
      errno = EMFILE;
      return -1;
   }

   agx_fd = __real_os_dupfd_cloexec(fd);
   CHECK(agx_fd != fd && fcntl(agx_fd, F_GETFD) == FD_CLOEXEC);
   return agx_fd;
}

static int
get_fd(struct pipe_screen *screen)
{
   return screen_fd;
}

static void
destroy(struct pipe_screen *screen)
{
   CHECK(++destroys == 1);
   if (owner)
      owner->destroy(owner);
   CHECK(close(screen_fd) == 0);
}

static struct pipe_screen cached = {
   .caps.graphics = true,
   .get_screen_fd = get_fd,
   .destroy = destroy,
};

struct pipe_screen *
agx_screen_create_with_fd_status(int fd, struct renderonly *ro,
                                 const struct pipe_screen_config *config,
                                 bool *taken)
{
   CHECK(++agx_calls == 1 && fd == agx_fd);
   *taken = !fail_early;
   if (fail_early)
      return NULL;

   if (fail_late) {
      /* A failed device open after ownership transfer may already have
       * recycled the number. The winsys must not close it again.
       */
      CHECK(close(fd) == 0);
      recycled = fcntl(node[1], F_DUPFD_CLOEXEC, fd);
      CHECK(recycled == fd);
      return NULL;
   }

   owner = ro;
   screen_fd = fd;
   return &cached;
}

struct pipe_screen *
zink_drm_create_screen(int fd, const struct pipe_screen_config *config,
                       struct renderonly *ro)
{
   CHECK(++zink_calls == 1 && ro && fd == ro->gpu_fd);
   check_live(fd);
   if (fail_early)
      check_closed(agx_fd);
   if (reject_zink)
      return NULL;

   owner = ro;
   screen_fd = fcntl(fd, F_DUPFD_CLOEXEC, 0);
   check_live(screen_fd);
   return &cached;
}

static struct pipe_screen *
lookup(bool zink, bool direct)
{
   static const struct pipe_screen_config config = {0};
   agx_fd = -1;
   if (direct)
      return asahi_drm_screen_create(node[0], &config);

   struct pipe_screen *screen = zink
      ? kmsro_drm_screen_create_zink(node[1], &config)
      : kmsro_drm_screen_create(node[1], &config);
   check_closed(loader_fd);
   return screen;
}

int
main(int argc, char **argv)
{
   CHECK(argc == 2 && pipe(node) == 0);
   const char *mode = argv[1];
   bool direct = !strcmp(mode, "direct");
   bool zink = !strcmp(mode, "zink");
   reject_zink = !strcmp(mode, "reject");
   fail_dup = !strcmp(mode, "dup");
   fail_early = !strcmp(mode, "early") || reject_zink;
   fail_late = !strcmp(mode, "late");
   CHECK(direct || zink || reject_zink || fail_dup || fail_early ||
         fail_late || !strcmp(mode, "agx"));

   struct pipe_screen *first = lookup(zink, direct);
   CHECK(agx_calls == (!zink && !fail_dup));
   CHECK(zink_calls == (zink || fail_dup || fail_early || fail_late));
   if (reject_zink) {
      CHECK(!first && !destroys);
      check_closed(ro_fd);
   } else {
      CHECK(first == &cached && first->refcnt == 1);
      int retained = ro_fd;
      CHECK(direct ? !owner : owner && owner->gpu_fd == retained);
      fail_dup = false;
      for (unsigned i = 0; i < 4; ++i) {
         struct pipe_screen *hit = lookup(zink, direct);
         CHECK(hit == first && hit->refcnt == 2);
         if (!direct) {
            check_closed(ro_fd);
            check_live(retained);
         }
         if (!zink)
            check_closed(agx_fd);
         hit->destroy(hit);
         CHECK(!destroys && first->refcnt == 1);
         check_live(screen_fd);
      }
      first->destroy(first);
      CHECK(destroys == 1);
      check_closed(screen_fd);
      if (!direct)
         check_closed(retained);
   }
   if (fail_late) {
      check_alias(recycled, node[1]);
      CHECK(close(recycled) == 0);
   }
   CHECK(close(node[0]) == 0 && close(node[1]) == 0);
   return 0;
}
