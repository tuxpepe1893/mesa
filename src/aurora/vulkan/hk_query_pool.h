/*
 * Copyright 2024 Valve Corporation
 * Copyright 2024 Alyssa Rosenzweig
 * Copyright 2022-2023 Collabora Ltd. and Red Hat Inc.
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include "aurora/lib/agx_chip.h"
#include "hk_private.h"
#include "vk_query_pool.h"

struct agx_bo;

struct hk_query_pool {
   struct vk_query_pool vk;

   uint64_t query_start;
   uint64_t query_stride;

   struct agx_bo *bo;
   void *bo_map;
   /* Host-only storage for video query pools in unit tests without DRM BOs. */
   void *host_storage;

   /* For timestamp queries, the kernel-assigned timestamp buffer handle. On
    * the native AGX3 path, occlusion pools bind their availability slots the
    * same way, so the render that ends a query can mark it available through
    * its own retirement timestamp (0 if binding failed). Unused for all other
    * query types.
    */
   uint32_t handle;

   /* log2 of the availability slot size in 32-bit words: 1 for native AGX3
    * occlusion pools (64-bit timestamp slots), 0 otherwise. */
   uint8_t avail_shift;

   unsigned oq_queries;
   bool oq_any_allocated;

   /* Queries that renders count (hk_query_counted_by_render()): the queue and
    * timeline point of the latest submission that ended each query, point 0
    * if none since the last host reset. Read them through
    * hk_oq_latest_submit(). */
   struct hk_oq_submit {
      struct hk_queue *queue;
      uint64_t point;
      /* The submission before that one, which hk_query_forget_submit() goes
       * back to. Only submitting threads use it. */
      struct hk_queue *prev_queue;
      uint64_t prev_point;
      /* Odd while queue and point change. */
      uint32_t seq;
      /* How many submissions were forgotten, for a read that looked one up:
       * its queue uses the point again for other work. */
      uint32_t forgotten;
   } *oq_submit;
};

struct hk_cmd_buffer;
struct hk_cs;
struct hk_device;
struct hk_queue;
struct util_dynarray;

/* Whether vkCmdResetQueryPool batches consecutive resets into one trailing
 * CDM cache flush (emit_zero_queries_g17p() + hk_flush_query_resets()). */
static inline bool
hk_query_reset_batch_supported(enum agx_chip chip)
{
   return agx_chip_is_admitted(chip);
}

/* Whether multiview set_available query zeroing publishes availability through
 * 32-bit hk_g17p_meta_fill_addr(). Restricted to HAL200/G15 native AGX3 with
 * 32-bit availability slots (avail_shift == 0): 64-bit stamped availability
 * slots (avail_shift == 1) and M5 publish inline through
 * libagx_reset_query_struct() so the upper 32 bits remain zero (value 1, never
 * 0x0000000100000001 which hk_GetQueryPoolResults() treats as a kernel
 * retirement timestamp). */
static inline bool
hk_query_reset_publish_meta_fill(enum agx_chip chip, uint8_t avail_shift)
{
   return avail_shift == 0 && agx_chip_native_agx3(chip);
}

struct hk_oq_end {
   struct hk_query_pool *pool;
   uint32_t query;
};

struct hk_ts_query_reset {
   struct hk_query_pool *pool;
   uint32_t first_query;
   uint32_t query_count;
};

enum hk_host_qreset_conflict {
   HK_HOST_QRESET_OK = 0,
   HK_HOST_QRESET_CONFLICT_UNAVAILABLE,
   HK_HOST_QRESET_CONFLICT_STAMP,
   HK_HOST_QRESET_CONFLICT_GPU_ACCESS,
   HK_HOST_QRESET_CONFLICT_BUDGET,
};

/* Record the queue timeline point that the submission of cmd signals. */
void hk_query_note_submit(struct hk_cmd_buffer *cmd, struct hk_queue *queue,
                          uint64_t point);
/* Go back to the submission before it when the kernel did not get that one. */
void hk_query_forget_submit(struct hk_cmd_buffer *cmd, struct hk_queue *queue,
                            uint64_t point);

void hk_finish_dispatched_imm_writes(struct hk_cmd_buffer *cmd,
                                     struct hk_cs *cs, struct hk_cs *dst,
                                     struct util_dynarray *writes);

void hk_query_stamps_init(struct hk_device *dev);
void hk_query_stamps_finish(struct hk_device *dev);
void hk_query_stamps_unbind(struct hk_device *dev, uint32_t handle);
void hk_query_stamps_clear_queue(struct hk_device *dev, struct hk_queue *queue);
bool hk_query_stamps_conflict(struct hk_device *dev, struct hk_queue *queue,
                              uint64_t current_point, const struct hk_cs *cs);
bool hk_query_stamps_host_reset_conflict(
   struct hk_device *dev, const struct hk_ts_query_reset *resets,
   unsigned count, enum hk_host_qreset_conflict *reason_out);
bool hk_query_stamps_has_live_producer(struct hk_device *dev, uint32_t handle,
                                       uint64_t offset_B, bool *tracked_out);
void hk_query_stamps_note_cs(struct hk_device *dev, struct hk_queue *queue,
                             uint64_t point, const struct hk_cs *cs);
void hk_query_stamps_note_req(struct hk_device *dev, struct hk_queue *queue,
                              uint64_t point, uint32_t handle,
                              uint32_t offset_B);
void hk_query_stamps_note_untracked_access(struct hk_device *dev,
                                           struct hk_queue *queue,
                                           uint64_t point);

/* Transactional staging and rollback journal for pending timestamp writes and
 * GPU query accesses during a submission. While attached to queue->stamp_txn,
 * hk_query_stamps_note_*() stages into this transaction without mutating
 * dev->query_stamps; hk_query_stamps_conflict() checks staged stamps lock-free
 * for same-submit hazards; hk_query_stamps_txn_publish() reserves capacity and
 * publishes atomically right before the kernel ioctl while journaling inserts
 * and previous points of merged/advanced records so untouched refusals reverse
 * them exactly under query_stamps.lock. */
struct hk_query_stamp_stage {
   uint32_t handle;
   uint64_t offset_B;
   uint64_t prev_point;
   bool inserted; /* Undo log: true = newly inserted, false = advanced from prev_point */
};

struct hk_query_access_stage {
   uint32_t handle;
   uint64_t start_B;
   uint64_t end_B;
   uint64_t prev_point;
   bool inserted; /* Undo log: true = newly inserted, false = advanced from prev_point */
};

#define HK_QUERY_STAMPS_TXN_INLINE_STAMPS   16u
#define HK_QUERY_STAMPS_TXN_INLINE_ACCESSES 8u

struct hk_query_stamps_txn {
   struct hk_query_stamp_stage stamps_inline[HK_QUERY_STAMPS_TXN_INLINE_STAMPS];
   struct hk_query_stamp_stage *stamps;
   uint32_t stamp_count;
   uint32_t stamp_cap;
   uint32_t stamp_undo_count;

   struct hk_query_access_stage
      accesses_inline[HK_QUERY_STAMPS_TXN_INLINE_ACCESSES];
   struct hk_query_access_stage *accesses;
   uint32_t access_count;
   uint32_t access_cap;
   uint32_t access_undo_count;

   uint64_t staged_handle_mask;
   bool oom;
   bool published;
};

void hk_query_stamps_txn_init(struct hk_query_stamps_txn *txn);
void hk_query_stamps_txn_fini(struct hk_query_stamps_txn *txn);
bool hk_query_stamps_txn_publish(struct hk_device *dev, struct hk_queue *queue,
                                 uint64_t point,
                                 struct hk_query_stamps_txn *txn);
void hk_query_stamps_txn_commit(struct hk_device *dev,
                                struct hk_query_stamps_txn *txn);
void hk_query_stamps_txn_rollback(struct hk_device *dev,
                                  struct hk_queue *queue,
                                  struct hk_query_stamps_txn *txn);
bool hk_cs_is_pure_ts_qreset(const struct hk_cs *cs);
const struct hk_ts_query_reset *
hk_cmd_ts_qresets(const struct hk_cmd_buffer *cmd, unsigned *count_out);
bool hk_cmd_is_pure_ts_qreset(const struct hk_cmd_buffer *cmd);
void hk_host_reset_timestamp_queries(const struct hk_ts_query_reset *resets,
                                     unsigned count);

struct hk_as_pending_prop_write;
struct hk_as_pending_qcopy;
struct hk_buffer;
void hk_cmd_write_as_properties_batch(
   struct hk_cmd_buffer *cmd, const struct hk_as_pending_prop_write *writes,
   uint32_t count);
void hk_cmd_copy_query_pool_results_immediate(
   struct hk_cmd_buffer *cmd, struct hk_query_pool *pool, uint32_t firstQuery,
   uint32_t queryCount, struct hk_buffer *dst_buffer, VkDeviceSize dstOffset,
   VkDeviceSize stride, VkQueryResultFlags flags);
void hk_cmd_copy_query_pool_results_batch(
   struct hk_cmd_buffer *cmd, const struct hk_as_pending_qcopy *qcopies,
   uint32_t count);

VK_DEFINE_NONDISP_HANDLE_CASTS(hk_query_pool, vk.base, VkQueryPool,
                               VK_OBJECT_TYPE_QUERY_POOL)
