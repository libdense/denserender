UNAME_S := $(shell uname -s)

.PHONY: all metal wgpu energy gates clean

all:
ifeq ($(UNAME_S),Darwin)
	$(MAKE) metal
	@if command -v cargo >/dev/null 2>&1; then $(MAKE) wgpu; fi
	$(MAKE) energy
else
	$(MAKE) wgpu
endif

metal:
	$(MAKE) -C engines/metal all

wgpu:
	cd engines/wgpu && cargo build --release

energy:
ifeq ($(UNAME_S),Darwin)
	clang -O2 tools/energy.c -o tools/energy -framework IOKit -framework CoreFoundation -lIOReport
endif

gates:
	./bin/denserender gates

clean:
	$(MAKE) -C engines/metal clean
	rm -rf engines/wgpu/target tools/energy out
