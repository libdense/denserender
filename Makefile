UNAME_S := $(shell uname -s)

.PHONY: all metal wgpu softspace-core energy gates verify swarm-speed clean

all:
ifeq ($(UNAME_S),Darwin)
	$(MAKE) metal
	@if command -v cargo >/dev/null 2>&1; then $(MAKE) wgpu; fi
	$(MAKE) softspace-core
	$(MAKE) energy
else
	$(MAKE) wgpu
	$(MAKE) softspace-core
endif

metal:
	$(MAKE) -C engines/metal all

wgpu:
	cd engines/wgpu && cargo clippy --release -- -D warnings && cargo build --release

softspace-core:
	mkdir -p build
	cc -O3 -std=c11 -fopenmp -Wall -Wextra -Werror -shared -fPIC src/softspace_swarm_core.c -lm -o build/libdenserender_softspace.so

energy:
ifeq ($(UNAME_S),Darwin)
	clang -O2 tools/energy.c -o tools/energy -framework IOKit -framework CoreFoundation -lIOReport
endif

gates:
	./bin/denserender gates

verify: wgpu softspace-core gates
	python3 -u src/denserender_swarm.py --tier3-rounds 1000 --tier2-rounds 50 --top-k 8

swarm-speed: softspace-core wgpu
	python3 -u src/denserender_swarm.py --tier3-rounds 1000 --tier2-rounds 50 --top-k 8

clean:
	$(MAKE) -C engines/metal clean
	rm -rf engines/wgpu/target tools/energy out build bin/denserender_wgpu bin/libdenserender_softspace.so
