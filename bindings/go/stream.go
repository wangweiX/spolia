package spolia

/*
#cgo CFLAGS: -I${SRCDIR}/include
#include "spolia.h"

extern int32_t spoliaGoWriteCallback(uint8_t *ptr, size_t len, uintptr_t handle);

static int32_t spolia_cgo_write_trampoline(const uint8_t *ptr, size_t len, void *user_data) {
	return spoliaGoWriteCallback((uint8_t *)ptr, len, (uintptr_t)user_data);
}

static SpoliaStatus spolia_cgo_analyze_to_compressed_writer(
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
	uintptr_t handle,
	SpoliaHotSummary *out_summary,
	SpoliaByteBuf *out_error
) {
	return spolia_engine_analyze_to_compressed_writer(
		engine,
		envelope_ptr,
		envelope_len,
		body_ptr,
		body_len,
		has_body,
		detail_mode,
		compact_json,
		compression_codec,
		compression_level,
		spolia_cgo_write_trampoline,
		(void *)handle,
		out_summary,
		out_error
	);
}
*/
import "C"

import (
	"errors"
	"io"
	"runtime"
	"runtime/cgo"
)

// CompressionCodec selects pure-Rust zero-copy streaming compression framing.
type CompressionCodec int32

const (
	// CompressionNone emits raw uncompressed UTF-8 JSON.
	CompressionNone CompressionCodec = C.SPOLIA_COMPRESS_NONE
	// CompressionGzip wraps emitted JSON in RFC 1952 gzip framing.
	CompressionGzip CompressionCodec = C.SPOLIA_COMPRESS_GZIP
	// CompressionZlib wraps emitted JSON in RFC 1950 zlib framing.
	CompressionZlib CompressionCodec = C.SPOLIA_COMPRESS_ZLIB
	// CompressionDeflate wraps emitted JSON in raw RFC 1951 deflate framing.
	CompressionDeflate CompressionCodec = C.SPOLIA_COMPRESS_DEFLATE
)

// DefaultCompressionLevel selects spolia's default compression effort (level 6).
const DefaultCompressionLevel int32 = C.SPOLIA_COMPRESS_LEVEL_DEFAULT

// CompressionOptions pairs a streaming CompressionCodec with an effort level (0..=9).
// Zero-value Level with a compressed Codec defaults to effort level 6 unless explicitly set
// via WithCompressionLevel(codec, 0).
type CompressionOptions struct {
	Codec    CompressionCodec
	Level    int32
	levelSet bool
}

// NoCompression returns uncompressed streaming options.
func NoCompression() CompressionOptions {
	return CompressionOptions{Codec: CompressionNone, Level: DefaultCompressionLevel}
}

// GzipCompression returns RFC 1952 gzip streaming options at default effort level 6.
func GzipCompression() CompressionOptions {
	return CompressionOptions{Codec: CompressionGzip, Level: DefaultCompressionLevel}
}

// ZlibCompression returns RFC 1950 zlib streaming options at default effort level 6.
func ZlibCompression() CompressionOptions {
	return CompressionOptions{Codec: CompressionZlib, Level: DefaultCompressionLevel}
}

// DeflateCompression returns raw RFC 1951 deflate streaming options at default effort level 6.
func DeflateCompression() CompressionOptions {
	return CompressionOptions{Codec: CompressionDeflate, Level: DefaultCompressionLevel}
}

// WithCompressionLevel constructs CompressionOptions with an explicit effort level (0..=9).
func WithCompressionLevel(codec CompressionCodec, level int32) CompressionOptions {
	return CompressionOptions{Codec: codec, Level: level, levelSet: true}
}

func (c CompressionOptions) ffiArgs() (C.int32_t, C.int32_t) {
	level := c.Level
	if !c.levelSet && level == 0 {
		level = DefaultCompressionLevel
	}
	return C.int32_t(c.Codec), C.int32_t(level)
}

func (e *Engine) analyzeToWriterInternal(
	w io.Writer,
	body, envelope []byte,
	hasBody bool,
	detail DetailMode,
	compact bool,
	comp CompressionOptions,
	wantSummary bool,
) (*HotSummary, error) {
	if w == nil {
		return nil, errors.New("spolia: writer must not be nil")
	}
	e.mu.RLock()
	defer e.mu.RUnlock()
	if e.ptr == nil {
		return nil, errors.New("spolia: engine is closed")
	}
	envPtr, envLen := sliceArg(envelope)
	bodyPtr, bodyLen := sliceArg(body)
	codecArg, levelArg := comp.ffiArgs()
	state := &goWriterState{w: w}
	h := cgo.NewHandle(state)
	defer h.Delete()

	var rawSummary C.SpoliaHotSummary
	var summaryPtr *C.SpoliaHotSummary
	if wantSummary {
		summaryPtr = &rawSummary
	}
	var errBuf C.SpoliaByteBuf
	st := C.spolia_cgo_analyze_to_compressed_writer(
		e.ptr,
		envPtr,
		envLen,
		bodyPtr,
		bodyLen,
		C.bool(hasBody),
		C.int32_t(detail),
		C.bool(compact),
		codecArg,
		levelArg,
		C.uintptr_t(h),
		summaryPtr,
		&errBuf,
	)
	runtime.KeepAlive(envelope)
	runtime.KeepAlive(body)
	if st != C.SPOLIA_STATUS_OK {
		ffiErr := consumeError(st, &errBuf)
		if state.err != nil {
			return nil, state.err
		}
		return nil, ffiErr
	}
	if !wantSummary {
		return nil, nil
	}
	summary := convertHotSummary(&rawSummary)
	return &summary, nil
}

// AnalyzeToWriter streams canonical Schema v1 UTF-8 JSON directly into w without allocating
// an intermediate full-report byte buffer.
func (e *Engine) AnalyzeToWriter(
	w io.Writer,
	body, envelope []byte,
	hasBody bool,
	detail DetailMode,
	compact bool,
) error {
	_, err := e.analyzeToWriterInternal(w, body, envelope, hasBody, detail, compact, NoCompression(), false)
	return err
}

// AnalyzeDualToWriter streams canonical Schema v1 UTF-8 JSON directly into w while returning
// a zero-JSON-parse HotSummary from the same analysis pass.
func (e *Engine) AnalyzeDualToWriter(
	w io.Writer,
	body, envelope []byte,
	hasBody bool,
	detail DetailMode,
	compact bool,
) (*HotSummary, error) {
	return e.analyzeToWriterInternal(w, body, envelope, hasBody, detail, compact, NoCompression(), true)
}

// AnalyzeToCompressedWriter streams optionally compressed Schema v1 JSON directly into w.
func (e *Engine) AnalyzeToCompressedWriter(
	w io.Writer,
	body, envelope []byte,
	hasBody bool,
	detail DetailMode,
	compact bool,
	comp CompressionOptions,
) error {
	_, err := e.analyzeToWriterInternal(w, body, envelope, hasBody, detail, compact, comp, false)
	return err
}

// AnalyzeDualToCompressedWriter streams optionally compressed Schema v1 JSON directly into w
// while returning a zero-JSON-parse HotSummary from the same analysis pass.
func (e *Engine) AnalyzeDualToCompressedWriter(
	w io.Writer,
	body, envelope []byte,
	hasBody bool,
	detail DetailMode,
	compact bool,
	comp CompressionOptions,
) (*HotSummary, error) {
	return e.analyzeToWriterInternal(w, body, envelope, hasBody, detail, compact, comp, true)
}

// AnalyzeCompressedJSON returns optionally compressed Schema v1 JSON bytes without buffering
// an intermediate uncompressed full report in memory.
func (e *Engine) AnalyzeCompressedJSON(
	body, envelope []byte,
	hasBody bool,
	detail DetailMode,
	compact bool,
	comp CompressionOptions,
) ([]byte, error) {
	e.mu.RLock()
	defer e.mu.RUnlock()
	if e.ptr == nil {
		return nil, errors.New("spolia: engine is closed")
	}
	envPtr, envLen := sliceArg(envelope)
	bodyPtr, bodyLen := sliceArg(body)
	codecArg, levelArg := comp.ffiArgs()
	var jsonBuf C.SpoliaByteBuf
	var errBuf C.SpoliaByteBuf
	st := C.spolia_engine_analyze_compressed_bytes(
		e.ptr, envPtr, envLen, bodyPtr, bodyLen, C.bool(hasBody),
		C.int32_t(detail), C.bool(compact), codecArg, levelArg, &jsonBuf, nil, &errBuf,
	)
	runtime.KeepAlive(envelope)
	runtime.KeepAlive(body)
	if st != C.SPOLIA_STATUS_OK {
		C.spolia_byte_buf_free(&jsonBuf)
		return nil, consumeError(st, &errBuf)
	}
	return copyAndFreeByteBuf(&jsonBuf), nil
}

// AnalyzeDualCompressed runs single-pass dual-track analysis returning optionally compressed
// Schema v1 JSON bytes paired with a zero-parse HotSummary.
func (e *Engine) AnalyzeDualCompressed(
	body, envelope []byte,
	hasBody bool,
	detail DetailMode,
	compact bool,
	comp CompressionOptions,
) (*DualAnalysis, error) {
	e.mu.RLock()
	defer e.mu.RUnlock()
	if e.ptr == nil {
		return nil, errors.New("spolia: engine is closed")
	}
	envPtr, envLen := sliceArg(envelope)
	bodyPtr, bodyLen := sliceArg(body)
	codecArg, levelArg := comp.ffiArgs()
	var jsonBuf C.SpoliaByteBuf
	var summary C.SpoliaHotSummary
	var errBuf C.SpoliaByteBuf
	st := C.spolia_engine_analyze_compressed_bytes(
		e.ptr, envPtr, envLen, bodyPtr, bodyLen, C.bool(hasBody),
		C.int32_t(detail), C.bool(compact), codecArg, levelArg, &jsonBuf, &summary, &errBuf,
	)
	runtime.KeepAlive(envelope)
	runtime.KeepAlive(body)
	if st != C.SPOLIA_STATUS_OK {
		C.spolia_byte_buf_free(&jsonBuf)
		return nil, consumeError(st, &errBuf)
	}
	return &DualAnalysis{
		JSONBytes: copyAndFreeByteBuf(&jsonBuf),
		Summary:   convertHotSummary(&summary),
	}, nil
}
