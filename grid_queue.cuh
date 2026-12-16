#pragma once
#include "params.cuh"
#include "recv_queue.cuh"

struct GridQueue {
    int n_pillars = 0;
    GridParams g;
    uint32_t* d_idx = nullptr;
    int* d_slot_cnt = nullptr;

    void alloc(const GridParams& gp, cudaStream_t st) {
        g = gp;
        n_pillars = g.nx * g.ny;
        size_t n_idx = (size_t)n_pillars * g.num_slots * g.pps;
        CUDA_CHECK(cudaMalloc(&d_idx, n_idx * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_slot_cnt, (size_t)n_pillars * g.num_slots * sizeof(int)));
        CUDA_CHECK(cudaMemsetAsync(d_slot_cnt, 0, (size_t)n_pillars * g.num_slots * sizeof(int), st));
    }
    void free_all() {
        if (d_idx) CUDA_CHECK(cudaFree(d_idx));
        if (d_slot_cnt) CUDA_CHECK(cudaFree(d_slot_cnt));
        d_idx = nullptr; d_slot_cnt = nullptr;
    }
    size_t bytes() const {
        return (size_t)n_pillars * g.num_slots * (g.pps * sizeof(uint32_t) + sizeof(int));
    }
};

__global__ void grid_remove_chunk(const float4* __restrict__ ring, int capacity, const int* __restrict__ slot_count,
                                  const FrameState* __restrict__ fs, GridParams g,
                                  int* __restrict__ slot_cnt, uint8_t* __restrict__ touched)
{
    const int slot = fs->slot;
    const int n_old = slot_count[slot];
    const float4* old_pts = ring + (size_t)slot * capacity;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n_old; i += gridDim.x * blockDim.x) {
        float4 q = old_pts[i];
        int p = point_to_pillar(q.x, q.y, q.z, g);
        if (p < 0) continue;
        slot_cnt[(size_t)p * g.num_slots + slot] = 0;
        touched[p] = 1;
    }
}

__global__ void grid_add_chunk(const float4* __restrict__ ring, int capacity, const int* __restrict__ slot_count,
                               const FrameState* __restrict__ fs, GridParams g,
                               uint32_t* __restrict__ grid_idx, int* __restrict__ slot_cnt,
                               uint8_t* __restrict__ touched)
{
    const int slot = fs->slot;
    const int n_new = slot_count[slot];
    const uint32_t base = (uint32_t)slot * (uint32_t)capacity;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n_new; i += gridDim.x * blockDim.x) {
        float4 q = ring[base + i];
        int p = point_to_pillar(q.x, q.y, q.z, g);
        if (p < 0) continue;
        int k = atomicAdd(&slot_cnt[(size_t)p * g.num_slots + slot], 1);
        if (k < g.pps)
            grid_idx[((size_t)p * g.num_slots + slot) * g.pps + k] = base + (uint32_t)i;
        touched[p] = 1;
    }
}

static void enqueue_grid_update(GridQueue& gq, RecvQueue& recv, const FrameState* d_fs, uint8_t* d_touched,
                                cudaStream_t st)
{
    const int TPB = 256;
    const int grid = grid_for(recv.capacity, TPB);
    grid_remove_chunk<<<grid, TPB, 0, st>>>(recv.d_points, recv.capacity, recv.d_slot_count, d_fs, gq.g,
                                            gq.d_slot_cnt, d_touched);
    KERNEL_CHECK("grid_remove_chunk");
    recv_store_chunk<<<grid, TPB, 0, st>>>(recv.d_staging, recv.d_points, recv.capacity, recv.d_slot_count, d_fs);
    KERNEL_CHECK("recv_store_chunk");
    grid_add_chunk<<<grid, TPB, 0, st>>>(recv.d_points, recv.capacity, recv.d_slot_count, d_fs, gq.g, gq.d_idx,
                                         gq.d_slot_cnt, d_touched);
    KERNEL_CHECK("grid_add_chunk");
}
