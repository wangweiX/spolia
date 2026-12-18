//go:build !spolia_system_lib

package spolia

/*
#cgo CFLAGS: -I${SRCDIR}/include
#cgo darwin,arm64 LDFLAGS: ${SRCDIR}/prebuilt/darwin_arm64/libspolia_ffi.a -lSystem -lc -lm
#cgo darwin,amd64 LDFLAGS: ${SRCDIR}/prebuilt/darwin_amd64/libspolia_ffi.a -lSystem -lc -lm
#cgo linux,amd64 LDFLAGS: ${SRCDIR}/prebuilt/linux_amd64/libspolia_ffi.a -ldl -lm -lpthread
#cgo linux,arm64 LDFLAGS: ${SRCDIR}/prebuilt/linux_arm64/libspolia_ffi.a -ldl -lm -lpthread
#cgo windows,amd64 LDFLAGS: ${SRCDIR}/prebuilt/windows_amd64/libspolia_ffi.a -lws2_32 -luserenv -lbcrypt -lntdll -ladvapi32 -lsynchronization
*/
import "C"
