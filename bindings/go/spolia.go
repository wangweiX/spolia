package spolia

/*
#cgo CFLAGS: -I${SRCDIR}/include
#include "spolia.h"
*/
import "C"

import (
	"errors"
	"fmt"
	"runtime"
	"sync"
	"unsafe"
)

// DetailMode controls whether report items retain full content bodies or emit SummaryOnly telemetry.
type DetailMode int32

const (
	// DetailEngineDefault uses the detail mode configured on the Engine.
	DetailEngineDefault DetailMode = C.SPOLIA_DETAIL_ENGINE_DEFAULT
	// DetailFull retains item content and eligible inline media previews.
	DetailFull DetailMode = C.SPOLIA_DETAIL_FULL
	// DetailSummaryOnly omits item bodies and inline Base64 previews.
	DetailSummaryOnly DetailMode = C.SPOLIA_DETAIL_SUMMARY_ONLY
)

var categoryNames = [7]string{
	"system",
	"tool",
	"skill",
	"file",
	"tool_call",
	"tool_result",
	"message",
}

// TokenCacheStats captures a point-in-time snapshot of a shared TokenCache.
type TokenCacheStats struct {
	Hits      uint64
	Misses    uint64
	Bypassed  uint64
	Evictions uint64
	Entries   uint64
	Capacity  uint64
	HitRate   float64
}

// HotSummary is a zero-JSON-parse hot-path telemetry projection of a spolia report.
type HotSummary struct {
	SchemaVersion     uint32
	Supported         bool
	CountingMode      string
	HealthStatus      string
	ContextWindow     *uint64
	PromptTokens      uint64
	CompletionTokens  *uint64
	RemainingTokens   *uint64
	CacheReadTokens   uint64
	CacheWriteTokens  uint64
	NewInputTokens    uint64
	ReasoningTokens   *uint64
	WindowUsageRate   *float64
	CacheHitRate      *float64
	CalibrationFactor *float64
	CategoryTokens    [7]uint64
	ItemCount         uint64
	MediaCount        uint64
	Protocol          string
	Tokenizer         string
}

// CategoryMap returns per-category token counts keyed by canonical category name.
func (s *HotSummary) CategoryMap() map[string]uint64 {
	m := make(map[string]uint64, len(categoryNames))
	for i, name := range categoryNames {
		m[name] = s.CategoryTokens[i]
	}
	return m
}

// DualAnalysis pairs canonical Schema v1 UTF-8 JSON bytes with a HotSummary from a single pass.
type DualAnalysis struct {
	JSONBytes []byte
	Summary   HotSummary
}

// MediaOutcome holds the decoded inline media attachment or degradation status for a slot.
type MediaOutcome struct {
	Status    string
	HasMedia  bool
	MediaType string
	Slot      uint64
	MimeType  string
	Data      []byte
}

// TokenCache wraps a thread-safe cross-request content-fingerprint tokenization cache.
type TokenCache struct {
	mu  sync.RWMutex
	ptr *C.SpoliaTokenCache
}

// Executor wraps a process-wide bounded concurrency executor capping helper BPE workers.
type Executor struct {
	mu  sync.RWMutex
	ptr *C.SpoliaExecutor
}

// Engine wraps a thread-safe, zero-I/O spolia analysis engine.
type Engine struct {
	mu  sync.RWMutex
	ptr *C.SpoliaEngine
}

// ABIVersion returns the C-ABI version exported by libspolia_ffi.
func ABIVersion() uint32 {
	return uint32(C.spolia_abi_version())
}

// SchemaVersion returns the JSON report contract schema version.
func SchemaVersion() uint32 {
	return uint32(C.spolia_schema_version())
}

// NewTokenCache allocates a bounded cross-request token cache.
func NewTokenCache(maxEntries uint64) *TokenCache {
	c := &TokenCache{ptr: C.spolia_token_cache_new(C.size_t(maxEntries))}
	runtime.SetFinalizer(c, (*TokenCache).Close)
	return c
}

// Stats returns a point-in-time telemetry snapshot of the token cache.
func (c *TokenCache) Stats() (TokenCacheStats, error) {
	c.mu.RLock()
	defer c.mu.RUnlock()
	if c.ptr == nil {
		return TokenCacheStats{}, errors.New("spolia: token cache is closed")
	}
	var raw C.SpoliaTokenCacheStats
	if st := C.spolia_token_cache_stats(c.ptr, &raw); st != C.SPOLIA_STATUS_OK {
		return TokenCacheStats{}, fmt.Errorf("spolia: token_cache_stats failed (status=%d)", int32(st))
	}
	return TokenCacheStats{
		Hits:      uint64(raw.hits),
		Misses:    uint64(raw.misses),
		Bypassed:  uint64(raw.bypassed),
		Evictions: uint64(raw.evictions),
		Entries:   uint64(raw.entries),
		Capacity:  uint64(raw.capacity),
		HitRate:   float64(raw.hit_rate),
	}, nil
}

// Clear evicts all cached entries.
func (c *TokenCache) Clear() error {
	c.mu.RLock()
	defer c.mu.RUnlock()
	if c.ptr == nil {
		return errors.New("spolia: token cache is closed")
	}
	if st := C.spolia_token_cache_clear(c.ptr); st != C.SPOLIA_STATUS_OK {
		return fmt.Errorf("spolia: token_cache_clear failed (status=%d)", int32(st))
	}
	return nil
}

// Close releases the underlying native TokenCache handle (idempotent).
func (c *TokenCache) Close() {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.ptr != nil {
		C.spolia_token_cache_free(c.ptr)
		c.ptr = nil
		runtime.SetFinalizer(c, nil)
	}
}

// NewExecutor allocates a shared process-wide concurrency limiter.
func NewExecutor(maxConcurrentWorkers uint64) *Executor {
	e := &Executor{ptr: C.spolia_executor_new(C.size_t(maxConcurrentWorkers))}
	runtime.SetFinalizer(e, (*Executor).Close)
	return e
}

// MaxWorkers returns the configured maximum concurrent helper worker count.
func (e *Executor) MaxWorkers() uint64 {
	e.mu.RLock()
	defer e.mu.RUnlock()
	if e.ptr == nil {
		return 0
	}
	return uint64(C.spolia_executor_max_workers(e.ptr))
}

// ActiveWorkers returns the currently active helper worker count.
func (e *Executor) ActiveWorkers() uint64 {
	e.mu.RLock()
	defer e.mu.RUnlock()
	if e.ptr == nil {
		return 0
	}
	return uint64(C.spolia_executor_active_workers(e.ptr))
}

// Close releases the underlying native Executor handle (idempotent).
func (e *Executor) Close() {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.ptr != nil {
		C.spolia_executor_free(e.ptr)
		e.ptr = nil
		runtime.SetFinalizer(e, nil)
	}
}

// NewEngine constructs a default stateless spolia Engine.
func NewEngine() (*Engine, error) {
	var engPtr *C.SpoliaEngine
	var errBuf C.SpoliaByteBuf
	st := C.spolia_engine_new_default(&engPtr, &errBuf)
	if st != C.SPOLIA_STATUS_OK {
		return nil, consumeError(st, &errBuf)
	}
	eng := &Engine{ptr: engPtr}
	runtime.SetFinalizer(eng, (*Engine).Close)
	return eng, nil
}

// NewEngineWithConfig constructs an Engine from optional JSON configuration and optional shared handles.
func NewEngineWithConfig(configJSON []byte, cache *TokenCache, exec *Executor) (*Engine, error) {
	var cachePtr *C.SpoliaTokenCache
	if cache != nil {
		cache.mu.RLock()
		defer cache.mu.RUnlock()
		cachePtr = cache.ptr
	}
	var execPtr *C.SpoliaExecutor
	if exec != nil {
		exec.mu.RLock()
		defer exec.mu.RUnlock()
		execPtr = exec.ptr
	}
	cfgPtr, cfgLen := sliceArg(configJSON)
	var engPtr *C.SpoliaEngine
	var errBuf C.SpoliaByteBuf
	st := C.spolia_engine_new_with_config(cfgPtr, cfgLen, cachePtr, execPtr, &engPtr, &errBuf)
	runtime.KeepAlive(configJSON)
	if st != C.SPOLIA_STATUS_OK {
		return nil, consumeError(st, &errBuf)
	}
	eng := &Engine{ptr: engPtr}
	runtime.SetFinalizer(eng, (*Engine).Close)
	return eng, nil
}

// Close releases the underlying native Engine handle (idempotent).
func (e *Engine) Close() {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.ptr != nil {
		C.spolia_engine_free(e.ptr)
		e.ptr = nil
		runtime.SetFinalizer(e, nil)
	}
}

// AnalyzeDual runs single-pass dual-track analysis returning both Schema v1 JSON bytes and HotSummary.
func (e *Engine) AnalyzeDual(body, envelope []byte, hasBody bool, detail DetailMode, compact bool) (*DualAnalysis, error) {
	e.mu.RLock()
	defer e.mu.RUnlock()
	if e.ptr == nil {
		return nil, errors.New("spolia: engine is closed")
	}
	envPtr, envLen := sliceArg(envelope)
	bodyPtr, bodyLen := sliceArg(body)
	var jsonBuf C.SpoliaByteBuf
	var summary C.SpoliaHotSummary
	var errBuf C.SpoliaByteBuf
	st := C.spolia_engine_analyze_bytes(
		e.ptr, envPtr, envLen, bodyPtr, bodyLen, C.bool(hasBody),
		C.int32_t(detail), C.bool(compact), &jsonBuf, &summary, &errBuf,
	)
	runtime.KeepAlive(envelope)
	runtime.KeepAlive(body)
	if st != C.SPOLIA_STATUS_OK {
		C.spolia_byte_buf_free(&jsonBuf)
		return nil, consumeError(st, &errBuf)
	}
	outJSON := copyAndFreeByteBuf(&jsonBuf)
	return &DualAnalysis{
		JSONBytes: outJSON,
		Summary:   convertHotSummary(&summary),
	}, nil
}

// AnalyzeJSON returns canonical Schema v1 UTF-8 JSON bytes.
func (e *Engine) AnalyzeJSON(body, envelope []byte, hasBody bool, detail DetailMode, compact bool) ([]byte, error) {
	e.mu.RLock()
	defer e.mu.RUnlock()
	if e.ptr == nil {
		return nil, errors.New("spolia: engine is closed")
	}
	envPtr, envLen := sliceArg(envelope)
	bodyPtr, bodyLen := sliceArg(body)
	var jsonBuf C.SpoliaByteBuf
	var errBuf C.SpoliaByteBuf
	st := C.spolia_engine_analyze_bytes(
		e.ptr, envPtr, envLen, bodyPtr, bodyLen, C.bool(hasBody),
		C.int32_t(detail), C.bool(compact), &jsonBuf, nil, &errBuf,
	)
	runtime.KeepAlive(envelope)
	runtime.KeepAlive(body)
	if st != C.SPOLIA_STATUS_OK {
		C.spolia_byte_buf_free(&jsonBuf)
		return nil, consumeError(st, &errBuf)
	}
	return copyAndFreeByteBuf(&jsonBuf), nil
}

// AnalyzeHotSummary computes a zero-JSON-parse HotSummary directly in Rust.
func (e *Engine) AnalyzeHotSummary(body, envelope []byte, hasBody bool) (*HotSummary, error) {
	e.mu.RLock()
	defer e.mu.RUnlock()
	if e.ptr == nil {
		return nil, errors.New("spolia: engine is closed")
	}
	envPtr, envLen := sliceArg(envelope)
	bodyPtr, bodyLen := sliceArg(body)
	var summary C.SpoliaHotSummary
	var errBuf C.SpoliaByteBuf
	st := C.spolia_engine_analyze_bytes(
		e.ptr, envPtr, envLen, bodyPtr, bodyLen, C.bool(hasBody),
		C.SPOLIA_DETAIL_SUMMARY_ONLY, true, nil, &summary, &errBuf,
	)
	runtime.KeepAlive(envelope)
	runtime.KeepAlive(body)
	if st != C.SPOLIA_STATUS_OK {
		return nil, consumeError(st, &errBuf)
	}
	res := convertHotSummary(&summary)
	return &res, nil
}

// ExtractMediaBinary locates and Base64-decodes the inline media attachment at 0-based slot.
func (e *Engine) ExtractMediaBinary(body []byte, hasBody bool, slot int64, endpoint string) (*MediaOutcome, error) {
	e.mu.RLock()
	defer e.mu.RUnlock()
	if e.ptr == nil {
		return nil, errors.New("spolia: engine is closed")
	}
	bodyPtr, bodyLen := sliceArg(body)
	epBytes := []byte(endpoint)
	epPtr, epLen := sliceArg(epBytes)
	var raw C.SpoliaMediaOutcome
	var errBuf C.SpoliaByteBuf
	st := C.spolia_engine_extract_media_bytes(
		e.ptr, bodyPtr, bodyLen, C.bool(hasBody), C.int64_t(slot), epPtr, epLen, &raw, &errBuf,
	)
	runtime.KeepAlive(body)
	runtime.KeepAlive(epBytes)
	if st != C.SPOLIA_STATUS_OK {
		C.spolia_media_outcome_free(&raw)
		return nil, consumeError(st, &errBuf)
	}
	defer C.spolia_media_outcome_free(&raw)
	out := &MediaOutcome{
		Status:   decodeMediaStatus(uint8(raw.status)),
		HasMedia: raw.has_media != 0,
	}
	if out.HasMedia {
		out.MediaType = decodeMediaType(uint8(raw.media_type))
		out.Slot = uint64(raw.slot)
		out.MimeType = C.GoString(&raw.mime_type[0])
		if raw.data.ptr != nil && raw.data.len > 0 {
			out.Data = C.GoBytes(unsafe.Pointer(raw.data.ptr), C.int(raw.data.len))
		} else {
			out.Data = []byte{}
		}
	}
	return out, nil
}

func sliceArg(b []byte) (*C.uint8_t, C.size_t) {
	if len(b) == 0 {
		return nil, 0
	}
	return (*C.uint8_t)(unsafe.Pointer(unsafe.SliceData(b))), C.size_t(len(b))
}

func copyAndFreeByteBuf(buf *C.SpoliaByteBuf) []byte {
	defer C.spolia_byte_buf_free(buf)
	if buf.ptr == nil || buf.len == 0 {
		return []byte{}
	}
	return C.GoBytes(unsafe.Pointer(buf.ptr), C.int(buf.len))
}

func consumeError(st C.SpoliaStatus, buf *C.SpoliaByteBuf) error {
	msg := string(copyAndFreeByteBuf(buf))
	if msg == "" {
		return fmt.Errorf("spolia FFI error (status=%d)", int32(st))
	}
	return fmt.Errorf("spolia FFI error (status=%d): %s", int32(st), msg)
}

func optU64(present C.uint8_t, val C.uint64_t) *uint64 {
	if present == 0 {
		return nil
	}
	v := uint64(val)
	return &v
}

func optF64(present C.uint8_t, val C.double) *float64 {
	if present == 0 {
		return nil
	}
	v := float64(val)
	return &v
}

func convertHotSummary(raw *C.SpoliaHotSummary) HotSummary {
	var cats [7]uint64
	for i := 0; i < 7; i++ {
		cats[i] = uint64(raw.category_tokens[i])
	}
	return HotSummary{
		SchemaVersion:     uint32(raw.schema_version),
		Supported:         raw.supported != 0,
		CountingMode:      decodeCountingMode(uint8(raw.counting_mode)),
		HealthStatus:      decodeHealthStatus(uint8(raw.health_status)),
		ContextWindow:     optU64(raw.has_context_window, raw.context_window),
		PromptTokens:      uint64(raw.prompt_tokens),
		CompletionTokens:  optU64(raw.has_completion_tokens, raw.completion_tokens),
		RemainingTokens:   optU64(raw.has_remaining_tokens, raw.remaining_tokens),
		CacheReadTokens:   uint64(raw.cache_read_tokens),
		CacheWriteTokens:  uint64(raw.cache_write_tokens),
		NewInputTokens:    uint64(raw.new_input_tokens),
		ReasoningTokens:   optU64(raw.has_reasoning_tokens, raw.reasoning_tokens),
		WindowUsageRate:   optF64(raw.has_window_usage_rate, raw.window_usage_rate),
		CacheHitRate:      optF64(raw.has_cache_hit_rate, raw.cache_hit_rate),
		CalibrationFactor: optF64(raw.has_calibration_factor, raw.calibration_factor),
		CategoryTokens:    cats,
		ItemCount:         uint64(raw.item_count),
		MediaCount:        uint64(raw.media_count),
		Protocol:          C.GoString(&raw.protocol[0]),
		Tokenizer:         C.GoString(&raw.tokenizer[0]),
	}
}

func decodeCountingMode(code uint8) string {
	switch code {
	case C.SPOLIA_COUNTING_CALIBRATED:
		return "calibrated"
	case C.SPOLIA_COUNTING_ESTIMATED:
		return "estimated"
	case C.SPOLIA_COUNTING_PAYLOAD_MISSING:
		return "payload_missing"
	case C.SPOLIA_COUNTING_TRUNCATED:
		return "truncated"
	case C.SPOLIA_COUNTING_OVERSIZED:
		return "oversized"
	default:
		return "unsupported"
	}
}

func decodeHealthStatus(code uint8) string {
	switch code {
	case C.SPOLIA_HEALTH_HEALTHY:
		return "healthy"
	case C.SPOLIA_HEALTH_WARNING:
		return "warning"
	case C.SPOLIA_HEALTH_CRITICAL:
		return "critical"
	default:
		return ""
	}
}

func decodeMediaStatus(code uint8) string {
	switch code {
	case C.SPOLIA_MEDIA_STATUS_OK:
		return "ok"
	case C.SPOLIA_MEDIA_STATUS_NOT_FOUND:
		return "not_found"
	case C.SPOLIA_MEDIA_STATUS_PAYLOAD_MISSING:
		return "payload_missing"
	case C.SPOLIA_MEDIA_STATUS_TRUNCATED:
		return "truncated"
	case C.SPOLIA_MEDIA_STATUS_OVERSIZED:
		return "oversized"
	case C.SPOLIA_MEDIA_STATUS_CORRUPTED:
		return "corrupted"
	default:
		return "unsupported"
	}
}

func decodeMediaType(code uint8) string {
	switch code {
	case C.SPOLIA_MEDIA_TYPE_IMAGE:
		return "image"
	case C.SPOLIA_MEDIA_TYPE_AUDIO:
		return "audio"
	case C.SPOLIA_MEDIA_TYPE_VIDEO:
		return "video"
	default:
		return "document"
	}
}
