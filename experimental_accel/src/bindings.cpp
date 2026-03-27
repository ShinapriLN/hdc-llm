#include "tensor.hpp"

extern "C" {
ZTensor *ztensor_create(int *shape, int ndim) {
  std::vector<int> s(shape, shape + ndim);
  return new ZTensor(s);
}

void ztensor_delete(ZTensor *tensor) { delete tensor; }

void ztensor_to_device(ZTensor *tensor, float *data) {
  tensor->to_device(data);
}

void ztensor_to_host(ZTensor *tensor, float *data) { tensor->to_host(data); }

ZTensor *ztensor_matmul(ZTensor *a, ZTensor *b) { return a->matmul(b); }

void ztensor_get_shape(ZTensor *tensor, int *out_shape) {
  const auto &s = tensor->get_shape();
  for (size_t i = 0; i < s.size(); ++i) {
    out_shape[i] = s[i];
  }
}
}
