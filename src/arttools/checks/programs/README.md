# Machine code that checks run

| file | what | used by |
|---|---|---|
| `kernels.npz` | 44 compiled kernels, each as a program, the address at which it has ended and its constants | `core/programs` |
| `scalar.cc` | the source of the four scalar kernels of `kernels.npz` | |
| `scalar_{udivsi3,umodsi3,divsi3,modsi3}.bin` | the 32-bit division routines of the compiler's runtime library (`__udivsi3` ...) | `core/scalar` |
| `memory_api_*.bin` | one function each with the AIE API's unaligned streams; their source is in a comment of `core/memory.py` | `core/memory` |

All of it was compiled with Peano (https://github.com/Xilinx/llvm-aie) for `aie2p-none-unknown-elf`.

## kernels.npz

Read with `numpy.load(..., allow_pickle=False)`; per kernel:

- `<name>.code`: program memory from address 0. A stub sets every register, calls the kernel (from address 0x400), stores the cycle counter around the
  call and the mark of the end, and loops.
- `<name>.end`: the address of that loop.
- `<name>.constants`: the bytes at 0x7C000 of data memory (tables of the kernel; empty for most). Inputs are drawn when the check runs.

Compiled with Peano 23.0.0.2026122301 with `-O2 -std=c++20 -DNDEBUG` and the flags below, linked with its `libc`, `libm` and compiler runtime
(`--gc-sections`). The sources are `scalar.cc` (this project's own) and the kernels of mlir-aie (https://github.com/Xilinx/mlir-aie, directory
`aie_kernels/`; Copyright (C) Advanced Micro Devices, Inc., `rng/xoshiro128pp.cc` Copyright (C) Denis Ryndine; Apache-2.0 WITH LLVM-exception).

| name | source | function | flags |
|---|---|---|---|
| `gcd` | `scalar.cc` | `gcd` |  |
| `crc` | `scalar.cc` | `crc` |  |
| `recurse` | `scalar.cc` | `recurse` |  |
| `bytes` | `scalar.cc` | `bytes` |  |
| `pass8` | `eltwise/passThrough.cc` | `passThroughLine` | `-DBIT_WIDTH=8` |
| `add_bf16` | `eltwise/add.cc` | `eltwise_add_bf16_vector_size` |  |
| `add_i8` | `eltwise/add.cc` | `eltwise_add_i8_vector` | `-DADD_INT8 -DADD_ELEMS=128` |
| `mul_bf16` | `eltwise/mul.cc` | `eltwise_mul_bf16_vector_size` |  |
| `muladd_bf16` | `eltwise/scale_shift.cc` | `eltwise_mul_add_bf16_vector` |  |
| `scale16` | `eltwise/scale.cc` | `vector_scalar_mul_vector` | `-DBIT_WIDTH=16` |
| `scale32` | `eltwise/scale.cc` | `vector_scalar_mul_vector` | `-DBIT_WIDTH=32` |
| `clamp` | `eltwise/clamp.cc` | `clamp_bf16` |  |
| `power` | `eltwise/magnitude_f32.cc` | `power_f32` | `-DMAGNITUDE_POWER` |
| `magnitude` | `eltwise/magnitude_f32.cc` | `magnitude_f32` |  |
| `tanh` | `activation/tanh.cc` | `tanh_bf16` |  |
| `sigmoid` | `activation/sigmoid.cc` | `sigmoid_bf16` |  |
| `silu` | `activation/silu.cc` | `silu_bf16_size` |  |
| `gelu_erf` | `activation/gelu_erf.cc` | `gelu_erf_bf16_size` |  |
| `leaky_relu` | `activation/leaky_relu.cc` | `leaky_relu_bf16` |  |
| `exp2f` | `activation/exp2f_vec.cc` | `exp2f_vec_f32` |  |
| `log_f32` | `activation/log_f32.cc` | `log_f32_bf16` |  |
| `saxpy` | `datamovement/axpy.cc` | `saxpy` |  |
| `cast` | `datamovement/cast_f32_bf16.cc` | `cast_f32_bf16_row` |  |
| `rope` | `datamovement/rope.cc` | `rope` |  |
| `expand` | `datamovement/expand.cc` | `expand_uint4_to_bfloat16` |  |
| `threshold8` | `vision/threshold.cc` | `thresholdLine` | `-DBIT_WIDTH=8` |
| `rgba2gray` | `vision/rgba2gray.cc` | `rgba2grayLine` |  |
| `gray2rgba` | `vision/gray2rgba.cc` | `gray2rgbaLine` |  |
| `rgba2hue` | `vision/rgba2hue.cc` | `rgba2hueLine` |  |
| `addweighted` | `vision/addWeighted.cc` | `addWeightedLine` | `-DBIT_WIDTH=8` |
| `bitand` | `vision/bitwiseAND.cc` | `bitwiseANDLine` | `-DBIT_WIDTH=8` |
| `filter2d` | `vision/filter2d.cc` | `filter2dLine` |  |
| `argmax_bf16` | `reduce/argmax.cc` | `argmax_vector_bfloat16` |  |
| `argmax_i32` | `reduce/argmax.cc` | `argmax_vector` |  |
| `sum_i32` | `reduce/reduce_add.cc` | `reduce_add_vector` | `-DREDUCE_ADD_ELEMS=64` |
| `sum_bf16` | `reduce/reduce_add.cc` | `reduce_add_vector_bfloat16` | `-DREDUCE_ADD_ELEMS=128` |
| `max_bf16` | `reduce/reduce_max.cc` | `reduce_max_vector_bfloat16` |  |
| `max_f32` | `reduce/reduce_max.cc` | `reduce_max_vector_float` |  |
| `min_i32` | `reduce/reduce_min.cc` | `reduce_min_vector` |  |
| `maxpool` | `reduce/maxpool2d.cc` | `maxpool2d_5x5_i8` | `-DMAXPOOL_WIDTH=32 -DMAXPOOL_CHANNELS=16` |
| `matmul_bfp` | `linalg/mm_bfp.cc` | `matmul_vectorized_bfp16` | `-DDIM_M=16 -DDIM_K=16 -DDIM_N=16` |
| `matvec_bf16` | `linalg/mv_bf16.cc` | `matvec_vectorized_bf16_bf16` | `-DDIM_K=64` |
| `xoshiro` | `rng/xoshiro128pp.cc` | `xoshiro_rng` | `-DLANES=32 -DWORDS=8` |
| `dequant` | `quant/q4nx_dequant.cc` | `q4nx_dequant_bfp` | `-DQ4NX_M_TILE=32 -DQ4NX_K_TILE=64 -DQ4NX_GROUP=32 -DQ4NX_CT_K=64 -DQ4NX_S=8 -DQ4NX_T=8` |
