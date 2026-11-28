# Aqueduct — pure C training framework (CPU + Vulkan compute, no CUDA/ROCm)
#
# Build:            make
# Run unit tests:   make test
# Regenerate SPIR-V (needs glslangValidator):  make shaders
#
# Vulkan is optional at build time: if vulkan/vulkan.h cannot be found the
# build silently degrades to CPU-only (aqueduct --device vulkan then errors
# with a clear message). At runtime the Vulkan loader is dlopen()ed, so the
# binary runs on machines with no Vulkan at all.

CC       ?= cc
CSTD      = -std=c99
OPT      ?= -O3 -funroll-loops
WARN      = -Wall -Wextra -Wno-unused-parameter
DEPS      = -lm -lpthread -ldl

# --- optional local toolchain (see .tools/env.sh) --------------------------
TOOLS    ?= $(CURDIR)/../.tools/debs/root
VK_INC_LOCAL  = $(TOOLS)/usr/include
VK_INC_SYS   ?= $(shell pkg-config --silence-errors --cflags vulkan 2>/dev/null)

BIN       = aqueduct
SRC_DIR   = src
TST_DIR   = tests
BLD       = build

VK_ANY   := $(wildcard $(SRC_DIR)/aq_vk.c $(SRC_DIR)/aq_vk_stub.c)
SRCS      = $(filter-out $(VK_ANY),$(wildcard $(SRC_DIR)/*.c))
OBJS      = $(patsubst $(SRC_DIR)/%.c,$(BLD)/%.o,$(SRCS))

# --- Vulkan detection -------------------------------------------------------
VK_CANDIDATE = $(firstword $(wildcard $(VK_INC_LOCAL)/vulkan/vulkan.h) \
               $(wildcard /usr/include/vulkan/vulkan.h))
ifdef VK_CANDIDATE
VK_FLAGS  = -DAQ_WITH_VULKAN=1 -I$(patsubst %/vulkan/vulkan.h,%,$(VK_CANDIDATE))
VK_SRCS   = src/aq_vk.c
VK_OBJS   = $(BLD)/aq_vk.o
else ifdef VK_INC_SYS
VK_FLAGS  = -DAQ_WITH_VULKAN=1 $(VK_INC_SYS)
VK_SRCS   = src/aq_vk.c
VK_OBJS   = $(BLD)/aq_vk.o
else
VK_FLAGS  = -DAQ_WITH_VULKAN=0
VK_SRCS   = src/aq_vk_stub.c
VK_OBJS   = $(BLD)/aq_vk_stub.o
$(warning Vulkan headers not found — building CPU-only (install libvulkan-dev for Vulkan support))
endif

CFLAGS   += $(CSTD) $(OPT) $(WARN) -I$(SRC_DIR) $(VK_FLAGS) -g
TESTS     = $(patsubst $(TST_DIR)/%.c,$(BLD)/test_%,$(wildcard $(TST_DIR)/test_*.c))

.PHONY: all test shaders clean

all: $(BLD) $(BIN)

$(BIN): $(OBJS) $(BLD)/main.o $(VK_OBJS)
	$(CC) $(CFLAGS) -o $@ $^ $(DEFS) $(DEPS)

$(BLD):
	mkdir -p $(BLD)

$(BLD)/%.o: $(SRC_DIR)/%.c | $(BLD)
	$(CC) $(CFLAGS) -c -o $@ $<

$(BLD)/main.o: main.c | $(BLD)
	$(CC) $(CFLAGS) -c -o $@ $<

$(BLD)/test_%: $(TST_DIR)/%.c $(OBJS) $(VK_OBJS) | $(BLD)
	$(CC) $(CFLAGS) -o $@ $< $(OBJS) $(VK_OBJS) $(DEPS)

test: all $(TESTS)
	@pass=0; fail=0; for t in $(TESTS); do \
	  echo "== $$t"; ./$$t && pass=$$((pass+1)) || fail=$$((fail+1)); \
	done; echo "== $$pass test binaries passed, $$fail failed"; \
	[ $$fail -eq 0 ]

# Regenerate SPIR-V binaries and the embedded C header. Requires
# glslangValidator on PATH (see .tools/env.sh). The generated header is
# committed, so users do not need glslang to build.
shaders: $(SRC_DIR)/aq_vk_spv.h

$(SRC_DIR)/aq_vk_spv.h: $(wildcard $(SRC_DIR)/shaders/*.comp)
	@cd $(SRC_DIR)/shaders && for f in *.comp; do \
	  glslangValidator -V --target-env vulkan1.0 -o $${f%.comp}.spv $$f || exit 1; \
	done
	python3 ../spv_to_header.py   # run from src/shaders; writes ../aq_vk_spv.h

clean:
	rm -rf $(BLD) $(BIN) $(SRC_DIR)/shaders/*.spv
