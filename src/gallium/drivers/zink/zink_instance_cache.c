/* SPDX-License-Identifier: MIT */
#include "vk_enum_to_str.h"
#include "zink_screen.h"

static simple_mtx_t instance_lock = SIMPLE_MTX_INITIALIZER;
static struct zink_instance_info instance_info;
static unsigned instance_refcount;
static VkInstance instance;
static bool instance_failed;

static uint32_t
zink_get_loader_version(struct zink_screen *screen)
{

   uint32_t loader_version = VK_API_VERSION_1_0;

   // Get the Loader version
   GET_PROC_ADDR_INSTANCE_LOCAL(screen, NULL, EnumerateInstanceVersion);
   if (vk_EnumerateInstanceVersion) {
      uint32_t loader_version_temp = VK_API_VERSION_1_0;
      VkResult result = (*vk_EnumerateInstanceVersion)(&loader_version_temp);
      if (VK_SUCCESS == result) {
         loader_version = loader_version_temp;
      } else {
         mesa_loge("ZINK: vkEnumerateInstanceVersion failed (%s)", vk_Result_to_str(result));
      }
   }

   return loader_version;
}

bool
zink_screen_acquire_instance(struct zink_screen *screen, bool no_device_select)
{
   simple_mtx_lock(&instance_lock);
   /* Rusticl discovers screens only once. Retry a transient host allocation
    * failure here, before that discovery can permanently omit the device.
    * Rebuild the extension state on every attempt.
    */
   for (unsigned attempt = 0; !instance && !instance_failed && attempt < 2; attempt++) {
      struct zink_instance_info info = {
         .loader_version = zink_get_loader_version(screen),
         .no_device_select = no_device_select,
      };
      VkInstance created = VK_NULL_HANDLE;
      VkResult result = zink_create_instance(screen, &info, &created);
      if (result == VK_SUCCESS) {
         instance = created;
         instance_info = info;
      } else if (result != VK_ERROR_OUT_OF_HOST_MEMORY) {
         /* Preserve negative caching for permanent loader failures. */
         instance_failed = true;
      }
   }

   /* Only screens with a live instance own a reference. */
   if (instance) {
      instance_refcount++;
      screen->instance = instance;
      screen->instance_info = &instance_info;
   }
   simple_mtx_unlock(&instance_lock);
   return screen->instance != VK_NULL_HANDLE;
}

void
zink_screen_release_instance(struct zink_screen *screen)
{
   if (!screen->instance)
      return;

   simple_mtx_lock(&instance_lock);
   assert(instance_refcount && screen->instance == instance);
   if (--instance_refcount == 0) {
      VKSCR(DestroyInstance)(instance, NULL);
      instance = VK_NULL_HANDLE;
   }
   screen->instance = VK_NULL_HANDLE;
   screen->instance_info = NULL;
   simple_mtx_unlock(&instance_lock);
}
