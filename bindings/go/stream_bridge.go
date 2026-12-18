package spolia

/*
#include <stddef.h>
#include <stdint.h>
*/
import "C"

import (
	"fmt"
	"io"
	"runtime/cgo"
	"unsafe"
)

type goWriterState struct {
	w   io.Writer
	err error
}

//export spoliaGoWriteCallback
func spoliaGoWriteCallback(ptr *C.uint8_t, length C.size_t, handle C.uintptr_t) (rc C.int32_t) {
	state := cgo.Handle(handle).Value().(*goWriterState)
	defer func() {
		if r := recover(); r != nil {
			state.err = fmt.Errorf("spolia: writer panic: %v", r)
			rc = -2
		}
	}()
	if length == 0 {
		return 0
	}
	// Zero-copy view valid strictly for the synchronous Write call (per io.Writer contract).
	chunk := unsafe.Slice((*byte)(unsafe.Pointer(ptr)), int(length))
	n, err := state.w.Write(chunk)
	if err != nil {
		state.err = err
		return -1
	}
	if n != len(chunk) {
		state.err = io.ErrShortWrite
		return -1
	}
	return 0
}
