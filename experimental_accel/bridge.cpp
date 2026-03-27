#define CL_TARGET_OPENCL_VERSION 120
#include <CL/cl.h>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <mutex>
#include <string>
#include <vector>

// Singleton to manage OpenCL resources
class OpenCLContext {
public:
  static OpenCLContext &getInstance() {
    static OpenCLContext instance;
    return instance;
  }

  cl_context context;
  cl_command_queue queue;
  cl_kernel kernel;
  cl_program program;
  bool initialized = false;

  void init() {
    if (initialized)
      return;

    cl_int err;
    cl_uint num_platforms;
    err = clGetPlatformIDs(0, NULL, &num_platforms);
    if (err != CL_SUCCESS || num_platforms == 0) {
      std::cerr << "Error: No OpenCL platforms found" << std::endl;
      exit(1);
    }

    std::vector<cl_platform_id> platforms(num_platforms);
    clGetPlatformIDs(num_platforms, platforms.data(), NULL);
    cl_platform_id platform = platforms[0];

    cl_uint num_devices;
    err = clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 0, NULL, &num_devices);
    if (err != CL_SUCCESS || num_devices == 0) {
      err = clGetDeviceIDs(platform, CL_DEVICE_TYPE_CPU, 0, NULL, &num_devices);
    }

    std::vector<cl_device_id> devices(num_devices);
    clGetDeviceIDs(platform, CL_DEVICE_TYPE_ALL, num_devices, devices.data(),
                   NULL);
    cl_device_id device = devices[0];

    context = clCreateContext(NULL, 1, &device, NULL, NULL, &err);
    queue = clCreateCommandQueue(context, device, 0, &err);

    // Load kernel from current directory (assumes matrix_mul.cl is in running
    // dir)
    std::ifstream file("matrix_mul.cl");
    if (!file.is_open()) {
      std::cerr << "Error: Could not open matrix_mul.cl" << std::endl;
      exit(1);
    }
    std::string source_str((std::istreambuf_iterator<char>(file)),
                           std::istreambuf_iterator<char>());
    const char *source_ptr = source_str.c_str();
    size_t source_len = source_str.length();

    program =
        clCreateProgramWithSource(context, 1, &source_ptr, &source_len, &err);
    err = clBuildProgram(program, 1, &device, NULL, NULL, NULL);
    if (err != CL_SUCCESS) {
      size_t log_size;
      clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, 0, NULL,
                            &log_size);
      std::vector<char> log(log_size);
      clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, log_size,
                            log.data(), NULL);
      std::cerr << "Build Log:\n" << log.data() << std::endl;
      exit(1);
    }

    kernel = clCreateKernel(program, "matrix_mul", &err);
    initialized = true;
  }

  ~OpenCLContext() {
    if (initialized) {
      clReleaseKernel(kernel);
      clReleaseProgram(program);
      clReleaseCommandQueue(queue);
      clReleaseContext(context);
    }
  }

private:
  OpenCLContext() {}
};

extern "C" {
void launch_matmul(const float *A, const float *B, float *C, int M, int N,
                   int K) {
  OpenCLContext &ctx = OpenCLContext::getInstance();
  if (!ctx.initialized)
    ctx.init();

  cl_int err;

  // Create buffers
  cl_mem A_buf =
      clCreateBuffer(ctx.context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                     sizeof(float) * M * K, (void *)A, &err);
  cl_mem B_buf =
      clCreateBuffer(ctx.context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                     sizeof(float) * K * N, (void *)B, &err);
  cl_mem C_buf = clCreateBuffer(ctx.context, CL_MEM_WRITE_ONLY,
                                sizeof(float) * M * N, NULL, &err);

  // Set args
  err = clSetKernelArg(ctx.kernel, 0, sizeof(cl_mem), &A_buf);
  err |= clSetKernelArg(ctx.kernel, 1, sizeof(cl_mem), &B_buf);
  err |= clSetKernelArg(ctx.kernel, 2, sizeof(cl_mem), &C_buf);
  err |= clSetKernelArg(ctx.kernel, 3, sizeof(int), &M);
  err |= clSetKernelArg(ctx.kernel, 4, sizeof(int), &N);
  err |= clSetKernelArg(ctx.kernel, 5, sizeof(int), &K);

  // Execute
  size_t global_size[2] = {(size_t)N, (size_t)M};
  size_t local_size[2] = {16, 16};

  // Pad global size to multiple of local size if needed (simple approach) or
  // rely on user padding For this demo, we assume dimensions are divisible by
  // 16 as per previous task

  err = clEnqueueNDRangeKernel(ctx.queue, ctx.kernel, 2, NULL, global_size,
                               local_size, 0, NULL, NULL);

  // Read back
  err = clEnqueueReadBuffer(ctx.queue, C_buf, CL_TRUE, 0, sizeof(float) * M * N,
                            C, 0, NULL, NULL);

  // Cleanup buffers immediately to free VRAM
  clReleaseMemObject(A_buf);
  clReleaseMemObject(B_buf);
  clReleaseMemObject(C_buf);
}
}
