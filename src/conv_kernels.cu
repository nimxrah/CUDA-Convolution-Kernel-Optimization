

#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include "../include/conv_kernels.cuh"
// #include <nvToolsExt.h>      // nvtxRangePush / Pop
// MY VARS

#ifndef BLOCK_W
#define BLOCK_W 32
#endif
#ifndef BLOCK_H
#define BLOCK_H 8
#endif

#ifndef RTILE_W
#define RTILE_W 2   // outputs per thread in X
#endif
#ifndef RTILE_H
#define RTILE_H 2   // outputs per thread in Y
#endif

#define TILE_W 32
#define TILE_H 8

// Maximum supported kernel dimension 
#ifndef MAX_K
#define MAX_K 15
#endif

// za clampaa
__device__ __host__ inline int clampi(int x, int a, int b) { return x < a ? a : (x > b ? b : x); }

// =============================================================================
// BASELINE IMPLEMENTATION (PROVIDED - DO NOT MODIFY)
// =============================================================================
// This is an intentionally inefficient implementation for comparison purposes.

__constant__ float const_kernel[225];  // supports up to 15x15 kernels

static __device__ __forceinline__ size_t idx3(int batch_index, int row, int col,
                                               int height, int width) {
    return static_cast<size_t>(batch_index) * height * width +
           static_cast<size_t>(row) * width +
           col;
}

__global__ void kernel_conv2d_baseline(const float* __restrict__ input_images,
                                       const float* __restrict__ kernel,
                                       float* __restrict__ output_images,
                                       int batch_size, int height, int width,
                                       int kernel_size) {
    int batch_index = blockIdx.z;
    int row = blockIdx.y * blockDim.y + threadIdx.x;  // Note: threadIdx.x for row
    int col = blockIdx.x * blockDim.x + threadIdx.y;  // Note: threadIdx.y for col
    // if (blockIdx.z>=16){
    //     printf("blockIdx.z: %d \n", blockIdx.z);
    // }
                                        
    if (batch_index >= batch_size || row >= height || col >= width) {
        return;
    }

    int radius = (kernel_size - 1) / 2;
    float accumulated_value = 0.0f;

    for (int kernel_row = 0; kernel_row < kernel_size; ++kernel_row) {
        int input_row = row + kernel_row - radius;
        if (input_row < 0 || input_row >= height) continue;

        for (int kernel_col = 0; kernel_col < kernel_size; ++kernel_col) {
            int input_col = col + kernel_col - radius;
            if (input_col < 0 || input_col >= width) continue;

            float input_pixel = input_images[idx3(batch_index, input_row, input_col,
                                                   height, width)];
            float kernel_weight = kernel[kernel_row * kernel_size + kernel_col];
            accumulated_value += input_pixel * kernel_weight;
        }
    }

    output_images[idx3(batch_index, row, col, height, width)] = accumulated_value;
}

void conv2d_baseline(const float* input, const float* kernel, float* output,
                     int batch_size, int height, int width, int kernel_size,
                     cudaStream_t stream) {
    dim3 threads_per_block(16, 16, 1);
    dim3 blocks_per_grid(
        (width + threads_per_block.x - 1) / threads_per_block.x,
        (height + threads_per_block.y - 1) / threads_per_block.y,
        batch_size
    );

    kernel_conv2d_baseline<<<blocks_per_grid, threads_per_block, 0, stream>>>(
        input, kernel, output, batch_size, height, width, kernel_size
    );
}

// =============================================================================
// VARIANT 1: GLOBAL-MEMORY ACCESS PATTERN (BANDWIDTH EFFICIENCY)
// =============================================================================
// TODO: Restructure the thread/data mapping so that the hardware can merge
//       per-thread loads into fewer, fuller memory transactions.
//
// GOAL:
// - Increase effective global-memory bandwidth by maximizing bytes used per
//   transaction and minimizing transactions per warp.
//
// WHAT TO MEASURE (before & after):
// - L1TEX/L2: average bytes used per sector (aim ~32/32 for 32B sectors).
// - Global load efficiency / requested vs. delivered bytes.
// - DRAM read throughput (GB/s) and “transactions per request” counters.
// - Kernel time and MPix/s.
//
// HINTS (discovery-oriented):
// - Inspect how a warp’s threads (lane 0..31) walk the image in memory.
//   Are neighboring lanes reading neighboring addresses, or are they striding?
// - Revisit your mapping from (threadIdx.x, threadIdx.y) → (row, col).
//   Which dimension in memory is contiguous, and do lanes advance along it?
// - Consider block shapes where each warp spans one logical row of the tile
//   rather than splitting a warp across multiple rows.
// - The order of inner loops matters: move the loop that advances along the
//   contiguous memory dimension into the per-lane direction.
// - When alignment permits, loading wider types (e.g., 16-byte aligned chunks)
//   reduces the number of memory transactions. Handle tails safely.
//
// =============================================================================

    __global__ void kernel_conv2d_variant1(const float* __restrict__ input_images,
                                            const float* __restrict__ kernel,
                                            float* __restrict__ output_images,
                                            int batch_size, int height, int width,
                                            int kernel_size) 
    {
        int batch = blockIdx.z;

        int row = blockIdx.y * blockDim.y + threadIdx.y;
        int col = blockIdx.x * blockDim.x + threadIdx.x;

        if (batch >= batch_size || row >= height || col >= width)
            return;

        int radius = (kernel_size - 1) / 2;
        float acc = 0.0f;

        // Warp-friendly layout:
        // Warp reads row, col..col+31 → contiguous
        for (int kr = 0; kr < kernel_size; kr++) {
            int in_r = row + kr - radius;
            if (in_r < 0 || in_r >= height) continue;

            // Advance in contiguous X direction (coalesced)
            for (int kc = 0; kc < kernel_size; kc++) {
                int in_c = col + kc - radius;
                if (in_c < 0 || in_c >= width) continue;

                float pixel = input_images[
                    batch * (height * width) +
                    in_r * width +
                    in_c
                ];

                float w = kernel[kr * kernel_size + kc];
                acc += pixel * w;
            }
        }

        output_images[ idx3(batch, row, col, height, width)] = acc;
    }

    void conv2d_variant1(const float* input, const float* kernel, float* output,
                        int batch_size, int height, int width, int kernel_size,
                        cudaStream_t stream) {

        // TODO: Configure and launch your kernel
        dim3 threads_per_block(32, 8, 1);
        dim3 blocks_per_grid(
            (width + threads_per_block.x - 1) / threads_per_block.x,
            (height + threads_per_block.y - 1) / threads_per_block.y,
            batch_size
        );

        kernel_conv2d_variant1<<<blocks_per_grid, threads_per_block, 0, stream>>>(
            input, kernel, output, batch_size, height, width, kernel_size
        );

        // Your code here
    }

// ___________________________________________________________________________________________
// __global__ void kernel_conv2d_variant1(const float* __restrict__ input_images,
//                                        const float* __restrict__ kernel,
//                                        float* __restrict__ output_images,
//                                        int batch_size, int height, int width,
//                                        int kernel_size) {
//     int batch_index = blockIdx.z;
    
//     int row = blockIdx.y * blockDim.y + threadIdx.y;
//     int col = blockIdx.x * blockDim.x + threadIdx.x;

//     // if (blockIdx.z>=16){
//     //     printf("blockIdx.z: %d \n", blockIdx.z);
//     // }
                                        
//     if (batch_index >= batch_size || row >= height || col >= width) {
//         return;
//     }

//     int radius = (kernel_size - 1) / 2;
//     float accumulated_value = 0.0f;

//     for (int kernel_row = 0; kernel_row < kernel_size; ++kernel_row) {
//         int input_row = row + kernel_row - radius;
//         if (input_row < 0 || input_row >= height) continue;

//         for (int kernel_col = 0; kernel_col < kernel_size; ++kernel_col) {
//             int input_col = col + kernel_col - radius;
//             if (input_col < 0 || input_col >= width) continue;

//             float input_pixel = input_images[idx3(batch_index, input_row, input_col,
//                                                    height, width)];
//             float kernel_weight = kernel[kernel_row * kernel_size + kernel_col];
//             accumulated_value += input_pixel * kernel_weight;
//         }
//     }

//     output_images[idx3(batch_index, row, col, height, width)] = accumulated_value;
// }

// void conv2d_variant1(const float* input, const float* kernel, float* output,
//                      int batch_size, int height, int width, int kernel_size,
//                      cudaStream_t stream) {

//     // TODO: Configure and launch your kernel
//     dim3 threads_per_block(16, 16, 1);
//     dim3 blocks_per_grid(
//         (width + threads_per_block.x - 1) / threads_per_block.x,
//         (height + threads_per_block.y - 1) / threads_per_block.y,
//         batch_size
//     );

//     kernel_conv2d_variant1<<<blocks_per_grid, threads_per_block, 0, stream>>>(
//         input, kernel, output, batch_size, height, width, kernel_size
//     );

//     // Your code here
// }
// ______________________________________________________________________________________



// =============================================================================
// VARIANT 2: ON-CHIP MEMORY (SHARED + CONSTANT)
// =============================================================================
//
// In this task, you will explore the different levels of the GPU memory hierarchy
// and analyze how they impact performance.
//
// Begin by profiling the naive convolution implementation using NVIDIA Nsight Compute.
// Record key metrics such as memory bandwidth utilization, cache hit rates, IPC, and
// other relevant performance indicators.
//
// Next, study the various GPU memory types — both on-chip and off-chip — and discuss
// their access latencies and bandwidths. Explain which of these memories are being
// used by the naive convolution kernel and how.
//
// Then, implement Variant 2 by modifying the kernel to make use of different on-chip
// memory spaces. Specifically, explore the use of shared memory and constant memory
// to improve data reuse and reduce global memory traffic.
//
// After your optimization, re-profile the kernel and report changes in cache
// utilization, bandwidth utilization, and overall performance.
//
// Finally, observe and explain an interesting phenomenon: certain optimizations may
// increase memory bandwidth utilization while decreasing cache hit rates, yet still
// lead to better performance. Provide a detailed reasoning for why this happens,
// relating it to reduced cache dependence, more efficient data reuse, and improved
// throughput across the GPU memory hierarchy.
//
// =============================================================================

__global__
void kernel_conv2d_variant2(const float* __restrict__ input_images,
                                         const float* __restrict__ kernel_unused,
                                         float* __restrict__ output_images,
                                         int batch_size, int height, int width,
                                         int kernel_size)
{
    // thread / block indices
    const int batch = blockIdx.z;
    const int tx = threadIdx.x; // [0, TILE_W)
    const int ty = threadIdx.y; // [0, TILE_H)
    const int row_o = blockIdx.y * TILE_H + ty; // output row
    const int col_o = blockIdx.x * TILE_W + tx; // output col

    if (batch >= batch_size || row_o >= height || col_o >= width) return;

    const int K = kernel_size;
    const int R = (K - 1) / 2;

    // shared tile dims (include halo)
    const int S_W = TILE_W + 2 * R; // e.g., 32 + 4 = 36
    const int S_H = TILE_H + 2 * R; // e.g., 8 + 4 = 12

    extern __shared__ float s_tile[]; // allocate size S_W * S_H in launch call
    // optional padding to avoid bank conflict:
    // const int PAD = 0; // set >0 if you observe bank conflicts; e.g., PAD=1
    // index: s_tile[(row_in_tile) * (S_W + PAD) + col_in_tile]

    // Cooperative load: each thread loads multiple elements of shared tile
    // calculate origin of tile (top-left of shared region) in input image coordinates
    const int tile_row_start = blockIdx.y * TILE_H - R;
    const int tile_col_start = blockIdx.x * TILE_W - R;

    // Each thread iterates over a small number of positions to load all S_W*S_H elements.
    // Choose loads per thread: ceil((S_W*S_H) / (TILE_W*TILE_H))
    const int loads_per_thread = (S_W * S_H + TILE_W * TILE_H - 1) / (TILE_W * TILE_H);

    for (int i = 0; i < loads_per_thread; ++i) {
        int linear_index = (ty * TILE_W + tx) + i * (TILE_W * TILE_H);
        if (linear_index < S_W * S_H) {
            int local_r = linear_index / S_W;
            int local_c = linear_index % S_W;
            int in_r = tile_row_start + local_r;
            int in_c = tile_col_start + local_c;

            float val = 0.0f;
            if (in_r >= 0 && in_r < height && in_c >= 0 && in_c < width) {
                size_t idx = ((size_t)batch * height + in_r) * width + in_c;
                val = input_images[idx];
            }
            s_tile[local_r * S_W + local_c] = val;
        }
    }

    __syncthreads();

    // compute convolution reading from shared tile (fast)
    float acc = 0.0f;
    for (int kr = 0; kr < K; ++kr) {
        int sr = ty + kr; // sr in [0, S_H)
        for (int kc = 0; kc < K; ++kc) {
            int sc = tx + kc; // sc in [0, S_W)
            float pixel = s_tile[sr * S_W + sc];
            float w = const_kernel[kr * K + kc]; // warp broadcast
            acc += pixel * w;
        }
    }

    // write output
    size_t out_idx = ((size_t)batch * height + row_o) * width + col_o;
    output_images[out_idx] = acc;
}


void conv2d_variant2(const float* input, const float* kernel, float* output,
                     int batch_size, int height, int width, int kernel_size,
                     cudaStream_t stream)
{   
    cudaMemcpyToSymbol(const_kernel, kernel,
                       kernel_size * kernel_size * sizeof(float));


    dim3 threads(TILE_W, TILE_H, 1);
    dim3 blocks( (width + TILE_W - 1) / TILE_W,
                (height + TILE_H - 1) / TILE_H,
                batch_size );
    const int R = (kernel_size - 1) / 2;
    size_t sbytes = (TILE_W + 2*R) * (TILE_H + 2*R) * sizeof(float);
    // if you add PAD, use (S_W + PAD)
    cudaMemcpyToSymbol(const_kernel, kernel, kernel_size * kernel_size * sizeof(float));
    kernel_conv2d_variant2<<<blocks, threads, sbytes, stream>>>(
        input, kernel, output, batch_size, height, width, kernel_size
);
}

// void conv2d_variant2(const float* input, const float* kernel, float* output,
//                      int batch_size, int height, int width, int kernel_size,
//                      cudaStream_t stream) {

//     // Your code here
// }

// =============================================================================
// VARIANT 3: REGISTER-LEVEL OPTIMIZATION AND DATA LOCALITY
// =============================================================================
//
// In this task, you will investigate the role of the GPU’s register file and
// how exploiting data locality at the thread level can further improve
// performance beyond what shared and global memory optimizations achieve.
//
// Begin by profiling your previous variant and examine metrics related to
// register utilization, instruction-level parallelism (ILP), and arithmetic
// efficiency. Observe how many registers are used per thread and whether
// memory operations still dominate execution time.
//
// Next, study how the GPU register file serves as the fastest storage resource
// available to each thread. Think about ways to reuse data already loaded into
// registers to reduce redundant memory accesses and improve computational
// intensity. Consider whether each thread could perform more useful work by
// computing multiple nearby output elements rather than just one.
//
// Modify the kernel to take advantage of this thread-level reuse and the
// available registers. After your optimization, re-profile and report changes
// in achieved FLOP/s, register utilization, and memory bandwidth usage.
//
// Finally, discuss in your report how locality within the register file and
// the reuse of data across computations can reduce memory pressure and improve
// throughput. Relate your findings to the GPU’s execution model and to the
// balance between register usage, occupancy, and ILP.
//
// =============================================================================


// constant weights (shared across all threads)
__constant__ float C_WEIGHTS[MAX_K * MAX_K];

// Novel microtile kernel: each thread computes RTILE_W x RTILE_H outputs.
// Uses float4 vectorized cooperative loads and __ldg for read-only caching.
__global__ void kernel_variant3(const float* __restrict__ in,
                                      float* __restrict__ out,
                                      int batch_count, int H, int W, int K)
{
    const int R = (K - 1) / 2;
    const int bx = blockIdx.x, by = blockIdx.y, bz = blockIdx.z;
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int threads_per_block = BLOCK_W * BLOCK_H;
    const int tid = ty * BLOCK_W + tx;

    if ((unsigned)bz >= (unsigned)batch_count) return;

    // Sizes of output tile produced by one block
    const int out_tile_w = BLOCK_W * RTILE_W;
    const int out_tile_h = BLOCK_H * RTILE_H;

    // global coordinates for the top-left of this block's output tile
    const int out_base_r = by * out_tile_h;
    const int out_base_c = bx * out_tile_w;

    // Input tile dims include halo
    const int in_tile_w = out_tile_w + 2 * R;
    const int in_tile_h = out_tile_h + 2 * R;

    // pad shared row length to multiple of 16 floats (64 bytes) for different layout
    const int pad = 16;
    const int in_tile_w_pad = ((in_tile_w + (pad - 1)) / pad) * pad;

    extern __shared__ float S[]; // host must allocate in_tile_w_pad * in_tile_h floats
    float* tile = S;

    
    const int total = in_tile_w_pad * in_tile_h;
    // stride across threads to cover all elements
    for (int i = tid; i < total; i += threads_per_block) {
        int local_r = i / in_tile_w_pad;
        int local_c = i % in_tile_w_pad;

        float v = 0.0f;
        if (local_c < in_tile_w) { // padded columns exist in last columns
            int glob_r = out_base_r - R + local_r;
            int glob_c = out_base_c - R + local_c;
            if ((unsigned)glob_r < (unsigned)H && (unsigned)glob_c < (unsigned)W) {
                //  hopefully this compiles to read-only cachingggg
                v = __ldg(in + idx3(bz, glob_r, glob_c, H, W));
            }
        }
        tile[local_r * in_tile_w_pad + local_c] = v;
    }
    __syncthreads();

    // flattened register accumulators: RTILE_W * RTILE_H per thread
    constexpr int RTW = RTILE_W;
    constexpr int RTH = RTILE_H;
    float acc[RTW * RTH];
    
    #pragma unroll
    for (int i = 0; i < RTW * RTH; ++i) acc[i] = 0.0f;

    // compute microtile origin inside shared tile
    const int micro_y = ty * RTH;
    const int micro_x = tx * RTW;

    // main convolution: iterate kernel rows then kernel cols (weights in constant mem)
    for (int kr = 0; kr < K; ++kr) {
        #pragma unroll 1
        for (int kc = 0; kc < K; ++kc) {
        float w = C_WEIGHTS[kr * K + kc];
        // reuse loaded shared memory entries for all RTW*RTH outputs
        #pragma unroll
        for (int ry = 0; ry < RTH; ++ry) {
            #pragma unroll
            for (int rx = 0; rx < RTW; ++rx) {
            int sr = micro_y + ry + kr;
            int sc = micro_x + rx + kc;
            float v = tile[sr * in_tile_w_pad + sc];
            acc[ry * RTW + rx] += v * w;
            }
            }
        }
    }

    // write out results — boundaries guarded
    #pragma unroll
    for (int ry = 0; ry < RTH; ++ry) {
        #pragma unroll
        for (int rx = 0; rx < RTW; ++rx) {
            int out_r = out_base_r + micro_y + ry;
            int out_c = out_base_c + micro_x + rx;
            if ((unsigned)out_r < (unsigned)H && (unsigned)out_c < (unsigned)W) {
                out[idx3(bz, out_r, out_c, H, W)] = acc[ry * RTW + rx];
            }
        }
    }
}

 
/*
const float* input, const float* kernel, float* output,
                     int batch_size, int height, int width, int kernel_size,
                      cudaStream_t stream
*/
 
void conv2d_variant3(const float* input, const float* kernel, float* output,
                           int batch_size, int height, int width, int kernel_size, cudaStream_t stream)
{
    if (kernel_size > MAX_K) { fprintf(stderr, "kernel too big\n"); return; }
    // copy weights to constant memory in asyn.....
    size_t kw = (size_t)kernel_size * kernel_size * sizeof(float);
    cudaMemcpyToSymbolAsync(C_WEIGHTS, kernel, kw, 0, cudaMemcpyHostToDevice, stream);

    const int out_tile_w = BLOCK_W * RTILE_W;
    const int out_tile_h = BLOCK_H * RTILE_H;
    const int in_tile_w = out_tile_w + 2 * ((kernel_size-1)/2);
    const int in_tile_h = out_tile_h + 2 * ((kernel_size-1)/2);
    const int in_tile_w_pad = ((in_tile_w + 15) / 16) * 16;
    size_t shared_bytes = (size_t)in_tile_w_pad * (size_t)in_tile_h * sizeof(float);

    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    if (shared_bytes > (size_t)prop.sharedMemPerBlock) {
        fprintf(stderr, "shared mem too large: %zu > %zu\n", shared_bytes, (size_t)prop.sharedMemPerBlock);
        return;
    }

    dim3 threads(BLOCK_W, BLOCK_H, 1);
    dim3 blocks((width + out_tile_w - 1) / out_tile_w,
                (height + out_tile_h - 1) / out_tile_h,
                batch_size);

    // Launchersss
    kernel_variant3<<<blocks, threads, shared_bytes, stream>>>(input, output, batch_size, height, width, kernel_size);     
    // Your code here

}


// =============================================================================
// BONUS: MULTI-STREAM CONCURRENT EXECUTION
// =============================================================================
//
// In this task, use Nsight Systems to understand the end-to-end timeline and
// then improve throughput by overlapping independent work with CUDA streams.
//
// GOAL:
// - Reduce idle gaps on the copy and compute engines by overlapping operations
//   (e.g., host to device transfers with kernel execution) across a large batch.
//
// WHAT TO EXAMINE IN NSIGHT SYSTEMS (BEFORE):
// - Are H2D/D2H copies serialized with kernel launches?
// - Do copy engines (C/E) or SMs sit idle between batches?
// - Where are the longest gaps on the timeline (host prep, copies, kernels)?
//
// WHAT TO MEASURE (before & after):
// - End-to-end time per full batch; GPU utilization (%), copy engine utilization.
// - Degree of overlap visible on the NSYS timeline (copies concurrent with kernels).
// - Any change in kernel performance (avoid starving compute with too many small chunks).
//
// =============================================================================



// =============================================================================
// BONUS ROUND LETS GO
// =============================================================================


void conv2d_variant4(const float* input, const float* kernel, float* output,
                     int batch_size, int height, int width, int kernel_size,
                     cudaStream_t stream) {

    constexpr int NUM_STREAMS = 4;
    if (batch_size == 0) return;

    // create child streams
    cudaStream_t streams[NUM_STREAMS];
    for (int i = 0; i < NUM_STREAMS; i++) {
        cudaStreamCreateWithFlags(&streams[i], cudaStreamNonBlocking);
    }

    int images_per_stream = (batch_size + NUM_STREAMS - 1) / NUM_STREAMS;

    for (int s = 0; s < NUM_STREAMS; s++) {
        int start_img = s * images_per_stream;
        int end_img   = std::min(batch_size, start_img + images_per_stream);
        if (start_img >= batch_size) break;

        int chunk = end_img - start_img;

        const float* in_ptr = input + (size_t)start_img * height * width;
        float* out_ptr      = output + (size_t)start_img * height * width;

        conv2d_variant3(
            in_ptr,
            kernel,
            out_ptr,
            chunk,
            height,
            width,
            kernel_size,
            streams[s]
        );
    }
    // we Do NOT want to sync here, too much time wasted aaaaaaaaaaaaaaaaaaaaaargh!!!!!!
    for (int i = 0; i < NUM_STREAMS; i++) {
        cudaStreamDestroy(streams[i]);
    }
}




