# Regenerate the embedded SPIR-V after editing a shader:  make -C shader
#
# Each header src/core/shader/<name>_spv.h holds one SPIR-V module, the C
# array narray_<name>_spv, which src/core/gpu_narray_pipelines.c builds into
# the binary. The headers are committed, so building the gem needs no
# glslang. Commit a .comp and its headers together.
#
# A shader with one build makes the header of its own name. A shader with
# several builds is compiled once for each, with a -D define:
#
#   elementwise.comp   once per output dtype:
#                      elementwise_f32 (-DOUT_F32), elementwise_i32 (-DOUT_I32),
#                      elementwise_u16 (-DOUT_U16), elementwise_u8 (-DOUT_U8)
#   sum.comp           sum (float32) and sum_int (-DSUM_INT)
#
# Use glslang 16.6.0, the GLSLANG_VERSION of .github/workflows/ci.yml. CI makes
# the headers again with that version and fails if they differ from the commit.
GLSLANG ?= glslangValidator
OUT = ../src/core/shader

PLAIN = sum fft_bitrev fft_stage fft_stage4 fft_axis_bitrev fft_axis_stage fftshift cmag complex reduce compare where matmul rng scan sort histogram
ELEMENTWISE = f32 i32 u16 u8

all: $(PLAIN:%=$(OUT)/%_spv.h) \
     $(ELEMENTWISE:%=$(OUT)/elementwise_%_spv.h) \
     $(OUT)/sum_int_spv.h

$(PLAIN:%=$(OUT)/%_spv.h): $(OUT)/%_spv.h: %.comp
	@mkdir -p $(@D)
	$(GLSLANG) -V --vn narray_$*_spv $< -o $@

$(OUT)/elementwise_f32_spv.h: DEFINE = -DOUT_F32
$(OUT)/elementwise_i32_spv.h: DEFINE = -DOUT_I32
$(OUT)/elementwise_u16_spv.h: DEFINE = -DOUT_U16
$(OUT)/elementwise_u8_spv.h:  DEFINE = -DOUT_U8

$(OUT)/elementwise_%_spv.h: elementwise.comp
	@mkdir -p $(@D)
	$(GLSLANG) -V $(DEFINE) --vn narray_elementwise_$*_spv $< -o $@

$(OUT)/sum_int_spv.h: sum.comp
	@mkdir -p $(@D)
	$(GLSLANG) -V -DSUM_INT --vn narray_sum_int_spv $< -o $@

.PHONY: all
