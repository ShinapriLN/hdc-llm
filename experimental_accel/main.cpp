#define CL_TARGET_OPENCL_VERSION 120
#include <CL/cl.h>
#include <iostream>
#include <vector>
#include <fstream>
#include <string>
#include <cstdlib>
#include <cmath>
#include <random>

#define CHECK_ERR(err, simple_msg) if (err != CL_SUCCESS) { \
    std::cerr << "OpenCL Error: " << simple_msg << " (" << err << ")" << std::endl; \
    exit(1); \
}

// Dimensions (must be multiples of 16 for this kernel)
const int M = 1024;
const int N = 1024;
const int K = 1024;

std::string load_kernel_source(const char* filename) {
    std::ifstream file(filename);
    if (!file.is_open()) {
        std::cerr << "Failed to load kernel file: " << filename << std::endl;
        exit(1);
    }
    return std::string((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
}

void check_result(const std::vector<float>& A, const std::vector<float>& B, const std::vector<float>& C) {
    std::cout << "Verifying result with CPU (checking random samples)..." << std::endl;
    bool correct = true;
    int samples = 100; // Check 100 random positions
    
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_int_distribution<> disM(0, M - 1);
    std::uniform_int_distribution<> disN(0, N - 1);

    for (int s = 0; s < samples; ++s) {
        int r = disM(gen);
        int c = disN(gen);
        
        float sum = 0.0f;
        for (int k = 0; k < K; ++k) {
            sum += A[r * K + k] * B[k * N + c];
        }
        
        float gpu_val = C[r * N + c];
        if (std::abs(sum - gpu_val) > 1e-4) {
            std::cerr << "Mismatch at (" << r << ", " << c << "): CPU=" << sum << ", GPU=" << gpu_val << std::endl;
            correct = false;
        }
    }
    
    if (correct) {
        std::cout << "Verification PASSED!" << std::endl;
    } else {
        std::cout << "Verification FAILED!" << std::endl;
    }
}

int main() {
    cl_int err;

    // 1. Get Platform and Device
    cl_uint num_platforms;
    err = clGetPlatformIDs(0, NULL, &num_platforms);
    CHECK_ERR(err, "Finding platforms");
    if (num_platforms == 0) {
        std::cerr << "No OpenCL platforms found." << std::endl;
        return 1;
    }

    std::vector<cl_platform_id> platforms(num_platforms);
    clGetPlatformIDs(num_platforms, platforms.data(), NULL);
    
    cl_platform_id platform = platforms[0]; // Use first platform
    // print platform name
    size_t name_len;
    clGetPlatformInfo(platform, CL_PLATFORM_NAME, 0, NULL, &name_len);
    std::vector<char> platform_name(name_len);
    clGetPlatformInfo(platform, CL_PLATFORM_NAME, name_len, platform_name.data(), NULL);
    std::cout << "Using Platform: " << platform_name.data() << std::endl;

    cl_uint num_devices;
    err = clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 0, NULL, &num_devices);
    
    // Fallback to CPU if no GPU found, or handle error
    if (err != CL_SUCCESS || num_devices == 0) {
         std::cout << "No GPU device found, trying CPU..." << std::endl;
         err = clGetDeviceIDs(platform, CL_DEVICE_TYPE_CPU, 0, NULL, &num_devices);
         CHECK_ERR(err, "Finding devices");
    }

    std::vector<cl_device_id> devices(num_devices);
    clGetDeviceIDs(platform, CL_DEVICE_TYPE_ALL, num_devices, devices.data(), NULL);
    
    cl_device_id device = devices[0]; // Use first device
    
    // print device name
    clGetDeviceInfo(device, CL_DEVICE_NAME, 0, NULL, &name_len);
    std::vector<char> device_name(name_len);
    clGetDeviceInfo(device, CL_DEVICE_NAME, name_len, device_name.data(), NULL);
    std::cout << "Using Device: " << device_name.data() << std::endl;


    // 2. Create Context and Command Queue
    cl_context context = clCreateContext(NULL, 1, &device, NULL, NULL, &err);
    CHECK_ERR(err, "Creating context");

    cl_command_queue queue = clCreateCommandQueue(context, device, 0, &err); // OpenCL 1.2 deprecated clCreateCommandQueue but often still used. usage of clCreateCommandQueueWithProperties is preferred for 2.0+
    if (err != CL_SUCCESS) {
        // Try new API if old one fails or if we are strict, but for broad compat:
        // cl_queue_properties properties[] = {0};
        // queue = clCreateCommandQueueWithProperties(context, device, properties, &err);
        CHECK_ERR(err, "Creating command queue");
    }

    // 3. Load and Build Program
    std::string source_str = load_kernel_source("matrix_mul.cl");
    const char* source_ptr = source_str.c_str();
    size_t source_len = source_str.length();

    cl_program program = clCreateProgramWithSource(context, 1, &source_ptr, &source_len, &err);
    CHECK_ERR(err, "Creating program");

    err = clBuildProgram(program, 1, &device, NULL, NULL, NULL);
    if (err != CL_SUCCESS) {
        size_t log_size;
        clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, 0, NULL, &log_size);
        std::vector<char> log(log_size);
        clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, log_size, log.data(), NULL);
        std::cerr << "Build Log:\n" << log.data() << std::endl;
        CHECK_ERR(err, "Building program");
    }

    cl_kernel kernel = clCreateKernel(program, "matrix_mul", &err);
    CHECK_ERR(err, "Creating kernel");

    // 4. Data Preparation
    std::vector<float> A_host(M * K);
    std::vector<float> B_host(K * N);
    std::vector<float> C_host(M * N);

    // Initialize with random values
    for (int i = 0; i < M * K; ++i) A_host[i] = static_cast<float>(rand()) / RAND_MAX;
    for (int i = 0; i < K * N; ++i) B_host[i] = static_cast<float>(rand()) / RAND_MAX;

    // 5. Create Buffers
    cl_mem A_buf = clCreateBuffer(context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof(float) * M * K, A_host.data(), &err);
    CHECK_ERR(err, "Creating buffer A");
    cl_mem B_buf = clCreateBuffer(context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof(float) * K * N, B_host.data(), &err);
    CHECK_ERR(err, "Creating buffer B");
    cl_mem C_buf = clCreateBuffer(context, CL_MEM_WRITE_ONLY, sizeof(float) * M * N, NULL, &err);
    CHECK_ERR(err, "Creating buffer C");

    // 6. Set Arguments
    err  = clSetKernelArg(kernel, 0, sizeof(cl_mem), &A_buf);
    err |= clSetKernelArg(kernel, 1, sizeof(cl_mem), &B_buf);
    err |= clSetKernelArg(kernel, 2, sizeof(cl_mem), &C_buf);
    err |= clSetKernelArg(kernel, 3, sizeof(int), &M);
    err |= clSetKernelArg(kernel, 4, sizeof(int), &N);
    err |= clSetKernelArg(kernel, 5, sizeof(int), &K);
    CHECK_ERR(err, "Setting arguments");

    // 7. Execute Kernel
    size_t global_size[2] = { (size_t)N, (size_t)M }; // Global work size (cols, rows)
    size_t local_size[2] = { 16, 16 };   // Block size (16x16)

    // Ensure global size is multiple of local size
    if (N % 16 != 0 || M % 16 != 0) {
        std::cerr << "Dimensions must be multiples of 16 for this simple tiled implementation." << std::endl;
        return 1;
    }
    
    std::cout << "Starting matrix multiplication (" << M << "x" << N << ")..." << std::endl;
    
    // Event for timing (optional, but good practice)
    cl_event event;
    err = clEnqueueNDRangeKernel(queue, kernel, 2, NULL, global_size, local_size, 0, NULL, &event);
    CHECK_ERR(err, "Enqueueing kernel");
    
    clWaitForEvents(1, &event);
    
    // 8. Read Result
    err = clEnqueueReadBuffer(queue, C_buf, CL_TRUE, 0, sizeof(float) * M * N, C_host.data(), 0, NULL, NULL);
    CHECK_ERR(err, "Reading result");

    std::cout << "Computation complete." << std::endl;

    // 9. Verify
    check_result(A_host, B_host, C_host);

    // Cleanup
    clReleaseMemObject(A_buf);
    clReleaseMemObject(B_buf);
    clReleaseMemObject(C_buf);
    clReleaseKernel(kernel);
    clReleaseProgram(program);
    clReleaseCommandQueue(queue);
    clReleaseContext(context);

    return 0;
}
