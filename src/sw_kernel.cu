#include <cuda_runtime.h>
#include <cstdint>

#define MATCH_SCORE 2
#define MISMATCH_SCORE -1
#define GAP_PENALTY 1
#define WARP_SIZE 32

__device__ int substitution_matrix(int8_t query_char, int8_t target_char) {
    if (query_char == 4 || target_char == 4) return MISMATCH_SCORE; // Handle 'N'
    return (query_char == target_char) ? MATCH_SCORE : MISMATCH_SCORE;
}

// Kernel executing the Smith-Waterman using a single warp per alignment pair.
// This is based on the wavefront progression across matrix diagonals.
__global__ void smithWatermanWarpKernel(
    const int8_t* __restrict__ queries, 
    const int8_t* __restrict__ targets,
    const int32_t* __restrict__ q_lengths,
    const int32_t* __restrict__ t_lengths,
    const int32_t* __restrict__ q_offsets,
    const int32_t* __restrict__ t_offsets,
    int32_t* __restrict__ alignment_scores,
    int32_t num_pairs
) {
    // 1 Warp (32 threads) processes 1 sequence pair.
    int pair_idx = blockIdx.x * (blockDim.x / WARP_SIZE) + (threadIdx.x / WARP_SIZE);
    if (pair_idx >= num_pairs) return;

    int lane_id = threadIdx.x % WARP_SIZE;
    
    // Load offsets and lengths
    int q_len = q_lengths[pair_idx];
    int t_len = t_lengths[pair_idx];
    int q_off = q_offsets[pair_idx];
    int t_off = t_offsets[pair_idx];
    
    // Simplification for standard wavefront kernel: Each thread processes 1 query character. 
    // Assumes max query length <= 32 for this specific simple warp setup.
    // Real implementation would handle query lengths > 32 with block-level tiling,
    // but we use simple lengths for benchmark clarity.
    int8_t query_char = -1;
    if (lane_id < q_len) {
         query_char = queries[q_off + lane_id];
    }
    
    int H_diag = 0;
    int H_left = 0;
    int H_curr = 0;
    int max_alignment_score = 0;
    
    int total_wavefront_steps = q_len + t_len - 1;
    
    for (int step = 0; step < total_wavefront_steps; step++) {
        int target_idx = step - lane_id;
        
        int score_diag = 0, score_up = 0, score_left = 0;
        
        // Is this thread within bounds for this step?
        if (target_idx >= 0 && target_idx < t_len && lane_id < q_len) {
            int8_t target_char = targets[t_off + target_idx];
            int match_score = substitution_matrix(query_char, target_char);
            
            // Fetch values from the previous lane using shuffle up
            int H_up_recv   = __shfl_up_sync(0xFFFFFFFF, H_curr, 1);
            int H_diag_recv = __shfl_up_sync(0xFFFFFFFF, H_left, 1);
            
            // Lane 0 boundaries
            if (lane_id == 0) {
                H_up_recv = 0;
                H_diag_recv = 0;
            }
            
            score_diag = H_diag_recv + match_score;
            score_up   = H_up_recv - GAP_PENALTY;
            score_left = H_left - GAP_PENALTY;
            
            // Max(0, ... )
            H_curr = max(0, max(score_diag, max(score_up, score_left)));
            
            max_alignment_score = max(max_alignment_score, H_curr);
        } else {
             // Thread is idle for this wavefront step, but must still participate in shuffle
             __shfl_up_sync(0xFFFFFFFF, H_curr, 1);
             __shfl_up_sync(0xFFFFFFFF, H_left, 1);
        }
        
        // Shift registers
        // Needs shuffle again to get diag from the thread before we update H_left?
        // Actually, previous iteration's H_left from neighbor is what we need.
        // H_diag_recv ALREADY contains previous neighbor's H_curr (which was their H_left essentially)
        int next_H_diag = __shfl_up_sync(0xFFFFFFFF, H_curr, 1);
        if (lane_id == 0) next_H_diag = 0;

        H_diag = next_H_diag; 
        H_left = H_curr;      
    }

    // Warp Reduction
    for (int offset = 16; offset > 0; offset /= 2) {
        max_alignment_score = max(max_alignment_score, __shfl_down_sync(0xFFFFFFFF, max_alignment_score, offset));
    }
    
    if (lane_id == 0) {
        alignment_scores[pair_idx] = max_alignment_score;
    }
}
