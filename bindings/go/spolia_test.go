package spolia

import (
	"bytes"
	"compress/flate"
	"compress/gzip"
	"compress/zlib"
	"encoding/json"
	"errors"
	"io"
	"strings"
	"sync"
	"testing"
)

func TestDualTrackConcurrencyAndMedia(t *testing.T) {
	if ABIVersion() != 1 || SchemaVersion() != 1 {
		t.Fatalf("unexpected versions: abi=%d schema=%d", ABIVersion(), SchemaVersion())
	}

	if _, err := NewEngineWithConfig([]byte(`{"unknown_field":true}`), nil, nil); err == nil {
		t.Fatal("expected invalid config error")
	}

	cache := NewTokenCache(256)
	defer cache.Close()
	exec := NewExecutor(4)
	defer exec.Close()
	if exec.MaxWorkers() != 4 {
		t.Fatalf("expected 4 max workers, got %d", exec.MaxWorkers())
	}

	eng, err := NewEngineWithConfig([]byte(`{"locale":"en","bpe_max_threads":2}`), cache, exec)
	if err != nil {
		t.Fatalf("NewEngineWithConfig failed: %v", err)
	}
	defer eng.Close()

	// Empty and invalid UTF-8 inputs degrade cleanly without errors.
	emptyHot, err := eng.AnalyzeHotSummary(nil, nil, true)
	if err != nil || emptyHot.CountingMode != "payload_missing" {
		t.Fatalf("expected payload_missing, got %+v err=%v", emptyHot, err)
	}
	badHot, err := eng.AnalyzeHotSummary([]byte{0xff, 0xfe}, nil, true)
	if err != nil || badHot.CountingMode != "truncated" {
		t.Fatalf("expected truncated, got %+v err=%v", badHot, err)
	}

	block := strings.Repeat("Shared Go SDK prompt prefix cached across goroutines. ", 1200)
	body := []byte(`{"model":"gpt-4o","messages":[{"role":"system","content":"` + block + `"},{"role":"user","content":"audit"}]}`)
	env := []byte(`{"request_id":"go-sdk-1","model_name":"gpt-4o","context_window":128000}`)

	dual, err := eng.AnalyzeDual(body, env, true, DetailEngineDefault, true)
	if err != nil {
		t.Fatalf("AnalyzeDual failed: %v", err)
	}
	if !dual.Summary.Supported || dual.Summary.PromptTokens == 0 {
		t.Fatalf("unexpected summary: %+v", dual.Summary)
	}
	if dual.Summary.Protocol != "openai_chat_completions" || dual.Summary.Tokenizer != "o200k_base" {
		t.Fatalf("unexpected protocol/tokenizer: %+v", dual.Summary)
	}
	if dual.Summary.CategoryMap()["system"] == 0 {
		t.Fatalf("expected positive system category tokens: %+v", dual.Summary.CategoryMap())
	}

	var parsed struct {
		Summary struct {
			PromptTokens uint64 `json:"prompt_tokens"`
		} `json:"summary"`
	}
	if err := json.Unmarshal(dual.JSONBytes, &parsed); err != nil {
		t.Fatalf("unmarshal dual json failed: %v", err)
	}
	if parsed.Summary.PromptTokens != dual.Summary.PromptTokens {
		t.Fatalf("prompt token mismatch: json=%d pod=%d", parsed.Summary.PromptTokens, dual.Summary.PromptTokens)
	}

	var wg sync.WaitGroup
	errCh := make(chan error, 8)
	for i := 0; i < 8; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			hot, callErr := eng.AnalyzeHotSummary(body, env, true)
			if callErr != nil {
				errCh <- callErr
				return
			}
			if hot.PromptTokens != dual.Summary.PromptTokens {
				errCh <- bytes.ErrTooLarge
			}
		}()
	}
	wg.Wait()
	close(errCh)
	for callErr := range errCh {
		t.Fatalf("concurrent AnalyzeHotSummary failed: %v", callErr)
	}

	stats, err := cache.Stats()
	if err != nil {
		t.Fatalf("cache.Stats failed: %v", err)
	}
	if stats.Hits < 8 {
		t.Fatalf("expected >= 8 cache hits across goroutines, got %+v", stats)
	}
	if err := cache.Clear(); err != nil {
		t.Fatalf("cache.Clear failed: %v", err)
	}

	pngB64 := "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1Pe"
	mediaBody := []byte(`{"model":"gpt-4o","messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,` + pngB64 + `"}}]}]}`)
	media, err := eng.ExtractMediaBinary(mediaBody, true, 0, "")
	if err != nil {
		t.Fatalf("ExtractMediaBinary failed: %v", err)
	}
	if media.Status != "ok" || !media.HasMedia || media.MediaType != "image" || media.MimeType != "image/png" {
		t.Fatalf("unexpected media metadata: %+v", media)
	}
	if !bytes.HasPrefix(media.Data, []byte("\x89PNG\r\n\x1a\n")) {
		t.Fatalf("decoded payload missing PNG signature: %x", media.Data)
	}
}

type failingWriter struct{ err error }

func (f failingWriter) Write([]byte) (int, error) { return 0, f.err }

type shortWriter struct{}

func (shortWriter) Write(p []byte) (int, error) {
	if len(p) == 0 {
		return 0, nil
	}
	return len(p) - 1, nil
}

type panicWriter struct{}

func (panicWriter) Write([]byte) (int, error) { panic("boom-from-go-writer") }

func TestStreamingAnalyzeToWriter(t *testing.T) {
	eng, err := NewEngine()
	if err != nil {
		t.Fatalf("NewEngine failed: %v", err)
	}
	defer eng.Close()

	largeSpan := strings.Repeat(`log \"q\" \/slash\/ \uD83D\uDE80\n`, 2400)
	body := []byte(`{"model":"gpt-4o","messages":[{"role":"tool","tool_call_id":"c1","name":"grep","content":"` + largeSpan + `"},{"role":"user","content":"done"}]}`)
	env := []byte(`{"request_id":"go-stream","model_name":"gpt-4o","context_window":128000}`)

	if err := eng.AnalyzeToWriter(nil, body, env, true, DetailFull, true); err == nil {
		t.Fatal("expected error for nil writer")
	}

	for _, compact := range []bool{true, false} {
		expected, err := eng.AnalyzeDual(body, env, true, DetailFull, compact)
		if err != nil {
			t.Fatalf("AnalyzeDual failed: %v", err)
		}
		var dualBuf bytes.Buffer
		sum, err := eng.AnalyzeDualToWriter(&dualBuf, body, env, true, DetailFull, compact)
		if err != nil {
			t.Fatalf("AnalyzeDualToWriter failed: %v", err)
		}
		if !bytes.Equal(dualBuf.Bytes(), expected.JSONBytes) {
			t.Fatalf("AnalyzeDualToWriter mismatch (compact=%v): got %d bytes, want %d", compact, dualBuf.Len(), len(expected.JSONBytes))
		}
		if sum.PromptTokens != expected.Summary.PromptTokens || sum.CategoryTokens != expected.Summary.CategoryTokens {
			t.Fatalf("summary mismatch: got %+v want %+v", sum, expected.Summary)
		}

		var streamBuf bytes.Buffer
		if err := eng.AnalyzeToWriter(&streamBuf, body, env, true, DetailFull, compact); err != nil {
			t.Fatalf("AnalyzeToWriter failed: %v", err)
		}
		if !bytes.Equal(streamBuf.Bytes(), expected.JSONBytes) {
			t.Fatalf("AnalyzeToWriter mismatch (compact=%v)", compact)
		}
	}

	if err := eng.AnalyzeToWriter(failingWriter{err: io.ErrClosedPipe}, body, env, true, DetailFull, true); !errors.Is(err, io.ErrClosedPipe) {
		t.Fatalf("expected io.ErrClosedPipe, got %v", err)
	}
	if err := eng.AnalyzeToWriter(shortWriter{}, body, env, true, DetailFull, true); !errors.Is(err, io.ErrShortWrite) {
		t.Fatalf("expected io.ErrShortWrite, got %v", err)
	}
	if err := eng.AnalyzeToWriter(panicWriter{}, body, env, true, DetailFull, true); err == nil || !strings.Contains(err.Error(), "boom-from-go-writer") {
		t.Fatalf("expected recovered panic error, got %v", err)
	}

	// Concurrent goroutine streaming under shared Engine.
	var wg sync.WaitGroup
	errCh := make(chan error, 8)
	for i := 0; i < 8; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			var buf bytes.Buffer
			if _, callErr := eng.AnalyzeDualToWriter(&buf, body, env, true, DetailFull, true); callErr != nil {
				errCh <- callErr
			}
		}()
	}
	wg.Wait()
	close(errCh)
	for callErr := range errCh {
		t.Fatalf("concurrent AnalyzeDualToWriter failed: %v", callErr)
	}
}

func decodeCompressed(t *testing.T, codec CompressionCodec, raw []byte) []byte {
	t.Helper()
	switch codec {
	case CompressionNone:
		return raw
	case CompressionGzip:
		r, err := gzip.NewReader(bytes.NewReader(raw))
		if err != nil {
			t.Fatalf("gzip.NewReader failed: %v", err)
		}
		defer r.Close()
		out, err := io.ReadAll(r)
		if err != nil {
			t.Fatalf("gzip read failed: %v", err)
		}
		return out
	case CompressionZlib:
		r, err := zlib.NewReader(bytes.NewReader(raw))
		if err != nil {
			t.Fatalf("zlib.NewReader failed: %v", err)
		}
		defer r.Close()
		out, err := io.ReadAll(r)
		if err != nil {
			t.Fatalf("zlib read failed: %v", err)
		}
		return out
	case CompressionDeflate:
		r := flate.NewReader(bytes.NewReader(raw))
		defer r.Close()
		out, err := io.ReadAll(r)
		if err != nil {
			t.Fatalf("flate read failed: %v", err)
		}
		return out
	default:
		t.Fatalf("unexpected codec %d", codec)
		return nil
	}
}

func TestStreamingCompressionParity(t *testing.T) {
	eng, err := NewEngine()
	if err != nil {
		t.Fatalf("NewEngine failed: %v", err)
	}
	defer eng.Close()

	repeated := strings.Repeat("Go SDK streaming compression benchmark log line. ", 1800)
	body := []byte(`{"model":"gpt-4o","messages":[{"role":"user","content":"` + repeated + `"}]}`)
	env := []byte(`{"request_id":"go-comp","model_name":"gpt-4o","context_window":128000}`)

	plain, err := eng.AnalyzeDual(body, env, true, DetailFull, true)
	if err != nil {
		t.Fatalf("AnalyzeDual failed: %v", err)
	}

	cases := []struct {
		name string
		opts CompressionOptions
	}{
		{"gzip-default", GzipCompression()},
		{"gzip-zero-level-struct", CompressionOptions{Codec: CompressionGzip}},
		{"gzip-store-explicit-0", WithCompressionLevel(CompressionGzip, 0)},
		{"zlib-level-1", WithCompressionLevel(CompressionZlib, 1)},
		{"deflate-default", DeflateCompression()},
	}
	for _, tc := range cases {
		var wbuf bytes.Buffer
		sum, err := eng.AnalyzeDualToCompressedWriter(&wbuf, body, env, true, DetailFull, true, tc.opts)
		if err != nil {
			t.Fatalf("%s AnalyzeDualToCompressedWriter failed: %v", tc.name, err)
		}
		if sum.PromptTokens != plain.Summary.PromptTokens {
			t.Fatalf("%s summary mismatch: got %d want %d", tc.name, sum.PromptTokens, plain.Summary.PromptTokens)
		}
		if tc.name != "gzip-store-explicit-0" && wbuf.Len()*5 >= len(plain.JSONBytes) {
			t.Fatalf("%s expected >= 5x compression: plain=%d compressed=%d", tc.name, len(plain.JSONBytes), wbuf.Len())
		}
		if got := decodeCompressed(t, tc.opts.Codec, wbuf.Bytes()); !bytes.Equal(got, plain.JSONBytes) {
			t.Fatalf("%s writer round-trip mismatch", tc.name)
		}

		var wOnly bytes.Buffer
		if err := eng.AnalyzeToCompressedWriter(&wOnly, body, env, true, DetailFull, true, tc.opts); err != nil {
			t.Fatalf("%s AnalyzeToCompressedWriter failed: %v", tc.name, err)
		}
		if got := decodeCompressed(t, tc.opts.Codec, wOnly.Bytes()); !bytes.Equal(got, plain.JSONBytes) {
			t.Fatalf("%s writer-only round-trip mismatch", tc.name)
		}

		compBytes, err := eng.AnalyzeCompressedJSON(body, env, true, DetailFull, true, tc.opts)
		if err != nil {
			t.Fatalf("%s AnalyzeCompressedJSON failed: %v", tc.name, err)
		}
		if got := decodeCompressed(t, tc.opts.Codec, compBytes); !bytes.Equal(got, plain.JSONBytes) {
			t.Fatalf("%s AnalyzeCompressedJSON round-trip mismatch", tc.name)
		}

		dualComp, err := eng.AnalyzeDualCompressed(body, env, true, DetailFull, true, tc.opts)
		if err != nil {
			t.Fatalf("%s AnalyzeDualCompressed failed: %v", tc.name, err)
		}
		if dualComp.Summary.PromptTokens != plain.Summary.PromptTokens {
			t.Fatalf("%s dual summary mismatch", tc.name)
		}
		if got := decodeCompressed(t, tc.opts.Codec, dualComp.JSONBytes); !bytes.Equal(got, plain.JSONBytes) {
			t.Fatalf("%s AnalyzeDualCompressed round-trip mismatch", tc.name)
		}
	}

	var dummy bytes.Buffer
	if err := eng.AnalyzeToCompressedWriter(&dummy, body, env, true, DetailFull, true, WithCompressionLevel(CompressionGzip, 12)); err == nil {
		t.Fatal("expected error for invalid compression level 12")
	}
	if _, err := eng.AnalyzeCompressedJSON(body, env, true, DetailFull, true, CompressionOptions{Codec: CompressionCodec(99)}); err == nil {
		t.Fatal("expected error for invalid compression codec 99")
	}
}
