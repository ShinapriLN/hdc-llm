#pragma once

#define CL_TARGET_OPENCL_VERSION 120
#ifdef __APPLE__
#include <OpenCL/cl.h>
#else
#include <CL/cl.h>
#endif

#include <iostream>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

class ContextManager {
public:
  static ContextManager &getInstance();

  cl_context context;
  cl_command_queue queue;
  cl_program program;
  cl_kernel matmul_kernel;

private:
  ContextManager();
  ~ContextManager();
  void init();
  bool initialized = false;
};

class ZTensor {
public:
  ZTensor(const std::vector<int> &shape);
  ~ZTensor();

  // Delete copy constructor and assignment to prevent double free of cl_mem
  // For now we assume unique ownership or manual management
  ZTensor(const ZTensor &) = delete;
  ZTensor &operator=(const ZTensor &) = delete;

  void to_device(const float *data);
  void to_host(float *data);

  // Matrix Multiplication: C = this @ other
  ZTensor *matmul(ZTensor *other);

  const std::vector<int> &get_shape() const { return shape; }
  size_t numel() const;
  cl_mem get_buffer() const { return buffer; }

private:
  std::vector<int> shape;
  cl_mem buffer;
  size_t size_bytes;
};
