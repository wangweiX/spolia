/* spolia-ffi C11/C++17 ABI header (ABI v1, Schema v1). */
#ifndef SPOLIA_FFI_H
#define SPOLIA_FFI_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef int32_t SpoliaStatus;

enum {
    SPOLIA_STATUS_OK = 0,
    SPOLIA_STATUS_NULL_PTR = 1,
    SPOLIA_STATUS_INVALID_UTF8 = 2,
    SPOLIA_STATUS_INVALID_CONFIG = 3,
    SPOLIA_STATUS_SERIALIZE = 4,
    SPOLIA_STATUS_PANIC = 5,
    SPOLIA_STATUS_IO = 6
};

enum {
    SPOLIA_DETAIL_ENGINE_DEFAULT = -1,
    SPOLIA_DETAIL_FULL = 0,
    SPOLIA_DETAIL_SUMMARY_ONLY = 1
};

enum {
    SPOLIA_COMPRESS_NONE = 0,
    SPOLIA_COMPRESS_GZIP = 1,
    SPOLIA_COMPRESS_ZLIB = 2,
    SPOLIA_COMPRESS_DEFLATE = 3
};

enum {
    SPOLIA_COMPRESS_LEVEL_DEFAULT = -1
};

enum {
    SPOLIA_COUNTING_CALIBRATED = 0,
    SPOLIA_COUNTING_ESTIMATED = 1,
    SPOLIA_COUNTING_PAYLOAD_MISSING = 2,
    SPOLIA_COUNTING_TRUNCATED = 3,
    SPOLIA_COUNTING_OVERSIZED = 4,
    SPOLIA_COUNTING_UNSUPPORTED = 5
};

enum {
    SPOLIA_HEALTH_NONE = 0,
    SPOLIA_HEALTH_HEALTHY = 1,
    SPOLIA_HEALTH_WARNING = 2,
    SPOLIA_HEALTH_CRITICAL = 3
};

enum {
    SPOLIA_MEDIA_STATUS_OK = 0,
    SPOLIA_MEDIA_STATUS_NOT_FOUND = 1,
    SPOLIA_MEDIA_STATUS_PAYLOAD_MISSING = 2,
    SPOLIA_MEDIA_STATUS_TRUNCATED = 3,
    SPOLIA_MEDIA_STATUS_OVERSIZED = 4,
    SPOLIA_MEDIA_STATUS_UNSUPPORTED = 5,
    SPOLIA_MEDIA_STATUS_CORRUPTED = 6
};

enum {
    SPOLIA_MEDIA_TYPE_IMAGE = 0,
    SPOLIA_MEDIA_TYPE_AUDIO = 1,
    SPOLIA_MEDIA_TYPE_VIDEO = 2,
    SPOLIA_MEDIA_TYPE_DOCUMENT = 3
};

typedef struct SpoliaTokenCache SpoliaTokenCache;
typedef struct SpoliaExecutor SpoliaExecutor;
typedef struct SpoliaEngine SpoliaEngine;

typedef struct {
    uint8_t *ptr;
    size_t len;
    size_t cap;
} SpoliaByteBuf;

typedef struct {
    uint64_t hits;
    uint64_t misses;
    uint64_t bypassed;
    uint64_t evictions;
    size_t entries;
    size_t capacity;
    double hit_rate;
} SpoliaTokenCacheStats;

typedef struct {
    uint32_t schema_version;
    uint8_t supported;
    uint8_t counting_mode;
    uint8_t health_status;
    uint8_t has_completion_tokens;
    uint8_t has_remaining_tokens;
    uint8_t has_window_usage_rate;
    uint8_t has_cache_hit_rate;
    uint8_t has_reasoning_tokens;
    uint8_t has_calibration_factor;
    uint8_t has_context_window;
    uint8_t reserved[2];
    uint64_t context_window;
    uint64_t prompt_tokens;
    uint64_t completion_tokens;
    uint64_t remaining_tokens;
    uint64_t cache_read_tokens;
    uint64_t cache_write_tokens;
    uint64_t new_input_tokens;
    uint64_t reasoning_tokens;
    double window_usage_rate;
    double cache_hit_rate;
    double calibration_factor;
    uint64_t category_tokens[7];
    size_t item_count;
    size_t media_count;
    char protocol[32];
    char tokenizer[32];
} SpoliaHotSummary;

typedef struct {
    uint8_t status;
    uint8_t has_media;
    uint8_t media_type;
    uint8_t reserved;
    size_t slot;
    char mime_type[64];
    SpoliaByteBuf data;
} SpoliaMediaOutcome;

uint32_t spolia_abi_version(void);
uint32_t spolia_schema_version(void);

void spolia_byte_buf_free(SpoliaByteBuf *buf);
void spolia_media_outcome_free(SpoliaMediaOutcome *outcome);

SpoliaTokenCache *spolia_token_cache_new(size_t max_entries);
SpoliaTokenCache *spolia_token_cache_clone(const SpoliaTokenCache *cache);
SpoliaStatus spolia_token_cache_stats(const SpoliaTokenCache *cache, SpoliaTokenCacheStats *out_stats);
SpoliaStatus spolia_token_cache_clear(const SpoliaTokenCache *cache);
void spolia_token_cache_free(SpoliaTokenCache *cache);

SpoliaExecutor *spolia_executor_new(size_t max_concurrent_workers);
size_t spolia_executor_max_workers(const SpoliaExecutor *exec);
size_t spolia_executor_active_workers(const SpoliaExecutor *exec);
void spolia_executor_free(SpoliaExecutor *exec);

SpoliaStatus spolia_engine_new_default(SpoliaEngine **out_engine, SpoliaByteBuf *out_error);
SpoliaStatus spolia_engine_new_with_config(
    const uint8_t *config_ptr,
    size_t config_len,
    const SpoliaTokenCache *shared_cache,
    const SpoliaExecutor *shared_executor,
    SpoliaEngine **out_engine,
    SpoliaByteBuf *out_error
);
void spolia_engine_free(SpoliaEngine *engine);

typedef int32_t (*SpoliaWriteFn)(const uint8_t *chunk_ptr, size_t chunk_len, void *user_data);

SpoliaStatus spolia_engine_analyze_bytes(
    const SpoliaEngine *engine,
    const uint8_t *envelope_ptr,
    size_t envelope_len,
    const uint8_t *body_ptr,
    size_t body_len,
    bool has_body,
    int32_t detail_mode,
    bool compact_json,
    SpoliaByteBuf *out_json,
    SpoliaHotSummary *out_summary,
    SpoliaByteBuf *out_error
);

SpoliaStatus spolia_engine_analyze_compressed_bytes(
    const SpoliaEngine *engine,
    const uint8_t *envelope_ptr,
    size_t envelope_len,
    const uint8_t *body_ptr,
    size_t body_len,
    bool has_body,
    int32_t detail_mode,
    bool compact_json,
    int32_t compression_codec,
    int32_t compression_level,
    SpoliaByteBuf *out_json,
    SpoliaHotSummary *out_summary,
    SpoliaByteBuf *out_error
);

SpoliaStatus spolia_engine_analyze_to_writer(
    const SpoliaEngine *engine,
    const uint8_t *envelope_ptr,
    size_t envelope_len,
    const uint8_t *body_ptr,
    size_t body_len,
    bool has_body,
    int32_t detail_mode,
    bool compact_json,
    SpoliaWriteFn write_fn,
    void *user_data,
    SpoliaHotSummary *out_summary,
    SpoliaByteBuf *out_error
);

SpoliaStatus spolia_engine_analyze_to_compressed_writer(
    const SpoliaEngine *engine,
    const uint8_t *envelope_ptr,
    size_t envelope_len,
    const uint8_t *body_ptr,
    size_t body_len,
    bool has_body,
    int32_t detail_mode,
    bool compact_json,
    int32_t compression_codec,
    int32_t compression_level,
    SpoliaWriteFn write_fn,
    void *user_data,
    SpoliaHotSummary *out_summary,
    SpoliaByteBuf *out_error
);

SpoliaStatus spolia_engine_extract_media_bytes(
    const SpoliaEngine *engine,
    const uint8_t *body_ptr,
    size_t body_len,
    bool has_body,
    int64_t slot,
    const uint8_t *endpoint_ptr,
    size_t endpoint_len,
    SpoliaMediaOutcome *out_outcome,
    SpoliaByteBuf *out_error
);

#ifdef __cplusplus
}
#endif

#endif /* SPOLIA_FFI_H */
