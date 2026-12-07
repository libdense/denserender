.PHONY: all clean

all: denserender_metal

denserender_metal: denserender_metal.mm
	xcrun clang++ -std=c++17 -O3 -fobjc-arc -Wall -Wno-unused-variable \
		-framework Metal -framework Foundation -framework CoreGraphics \
		-framework ImageIO -framework CoreFoundation -framework AVFoundation \
		-framework CoreVideo -framework CoreMedia \
		denserender_metal.mm -o denserender_metal

clean:
	rm -f denserender_metal
