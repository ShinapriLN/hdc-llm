
// Tiled Matrix Multiplication Kernel
// Block size should match the local work size defined in the host code
#define BLOCK_SIZE 16

__kernel void matrix_mul(__global const float *A, 
                         __global const float *B, 
                         __global float *C, 
                         const int M, 
                         const int N, 
                         const int K) {
    
    // Thread identifiers
    int globalRow = get_global_id(1); // Row of C (and A)
    int globalCol = get_global_id(0); // Col of C (and B)
    
    // Local memory for the block of A and B
    __local float A_sub[BLOCK_SIZE][BLOCK_SIZE];
    __local float B_sub[BLOCK_SIZE][BLOCK_SIZE];
    
    // Accumulate result
    float acc = 0.0f;
    
    // Loop over all tiles
    int numTiles = K / BLOCK_SIZE;
    for (int t = 0; t < numTiles; t++) {
        
        // Load one tile of A and B into local memory
        int tiledRow = globalRow;
        int tiledCol = t * BLOCK_SIZE + get_local_id(0);
        
        // Check bounds for A
        // A is M x K
        A_sub[get_local_id(1)][get_local_id(0)] = A[tiledRow * K + tiledCol];
        
        tiledRow = t * BLOCK_SIZE + get_local_id(1);
        tiledCol = globalCol;
        
        // Check bounds for B
        // B is K x N
        B_sub[get_local_id(1)][get_local_id(0)] = B[tiledRow * N + tiledCol];
        
        // Synchronize to make sure the tile is loaded
        barrier(CLK_LOCAL_MEM_FENCE);
        
        // Compute partial product for this tile
        for (int k = 0; k < BLOCK_SIZE; k++) {
            acc += A_sub[get_local_id(1)][k] * B_sub[k][get_local_id(0)];
        }
        
        // Synchronize before loading the next tile
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    
    // Store the result
    // C is M x N
    if (globalRow < M && globalCol < N) {
        C[globalRow * N + globalCol] = acc;
    }
}
