MINGW_CXX ?= x86_64-w64-mingw32-g++
CXXFLAGS := -O3 -shared -static -static-libgcc -static-libstdc++ -Isrc
LDFLAGS := -luser32 -lkernel32 -luuid -Wl,--enable-stdcall-fixup

OUT := build/d3d11.dll
SRCS := src/d3d11_opt.cpp src/d3d11.def
HDRS := src/opt_shaders.h src/dxbc_patcher.h src/cpu_opt.h

.PHONY: all clean release

all: $(OUT)

$(OUT): $(SRCS) $(HDRS)
	@mkdir -p build
	$(MINGW_CXX) $(CXXFLAGS) $(SRCS) -o $(OUT) $(LDFLAGS)

release: $(OUT)
	@mkdir -p build/release
	cp $(OUT) config/dxvk.conf config/SoraDeckOpt.ini.example README.md LICENSE build/release/
	cd build/release && zip -q -r ../SoraDeckOpt-v1.0.0.zip .

clean:
	rm -rf build
