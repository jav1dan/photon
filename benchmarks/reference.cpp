#include "photon.hpp"
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <memory>
#include <omp.h>
#include <stdexcept>
#include <string>
#include <sys/resource.h>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
using Values = std::vector<double>;

double ms(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start)
      .count();
}

void check(int status) {
  if (status != PHOTON_OK)
    throw std::runtime_error(photon_last_error());
}

struct Workload {
  const char *name;
  double (*cpu)(double, double);
  const char *device;
};

const Workload cases[] = {
    {"add", [](double x, double y) { return x + y; }, "return x+y;"},
    {"multiply", [](double x, double y) { return x * y; }, "return x*y;"},
    {"norm", [](double x, double y) { return std::sqrt(x * x + y * y); },
     "return sqrt(x*x+y*y);"},
    {"polynomial",
     [](double x, double y) { return ((x + 2.0) * x - 3.0) * x + y; },
     "return ((x+2.0)*x-3.0)*x+y;"},
    {"trig", [](double x, double y) { return std::sin(x) + std::cos(y); },
     "return sin(x)+cos(y);"},
    {"iterate",
     [](double x, double y) {
       for (int i = 0; i < 32; ++i)
         x = std::sqrt(x * x + y);
       return x;
     },
     "for(int i=0;i<32;++i) x=sqrt(x*x+y); return x;"}};

std::string source(const Workload &work) {
  return std::string("__device__ double eval(double x, double y) {") +
         work.device + R"(}
extern "C" __global__ void photon_map(const double *x, const double *y,
    double *out, unsigned long long n, int *) {
  unsigned long long i = (unsigned long long)blockIdx.x*blockDim.x+threadIdx.x;
  if (i<n) out[i]=eval(x[i],y[i]);
})";
}

void run(const Workload &work, int n, int repeats, const std::string &mode) {
  Values x(n), y(n), out(n);
  for (int i = 0; i < n; i++) {
    x[i] = (i % 250 - 125) / 64.0;
    y[i] = (i % 250 + 1) / 128.0;
  }
  const bool gpu = mode == "cuda";
  const bool parallel = mode == "parallel";
  if (!gpu && !parallel && mode != "cpp")
    throw std::runtime_error("Unknown mode");
  photon_context *ctx = nullptr;
  if (gpu)
    check(photon_context_create(&ctx));
  std::unique_ptr<photon_context, decltype(&photon_context_destroy)> owner(
      ctx, photon_context_destroy);
  photon_id module = 0;
  if (gpu) {
    photon_id code;
    check(photon_compile(ctx, source(work).c_str(), &code));
    check(photon_module_load(ctx, code, &module));
    check(photon_compiled_code_free(ctx, code));
  }
  int threads = 1;
  for (int r = -1; r < repeats; r++) {
    double upload = 0, download = 0, resident = 0, total = 0;
    float kernel = 0;
    auto start = Clock::now();
    if (gpu) {
      photon_id ids[2], result;
      check(photon_upload(ctx, reinterpret_cast<const char *>(x.data()), n,
                          &ids[0]));
      check(photon_upload(ctx, reinterpret_cast<const char *>(y.data()), n,
                          &ids[1]));
      auto ready = Clock::now();
      check(photon_kernel_launch(ctx, module, ids, 2, &result));
      auto done = Clock::now();
      check(photon_download(ctx, result, reinterpret_cast<char *>(out.data()),
                            n));
      total = ms(start);
      upload = std::chrono::duration<double, std::milli>(ready - start).count();
      resident =
          std::chrono::duration<double, std::milli>(done - ready).count();
      download = total - upload - resident;
      check(photon_buffer_free(ctx, result));
      check(photon_kernel_profile(ctx, module, ids, 2, &result, &kernel));
      check(photon_buffer_free(ctx, result));
      for (auto id : ids)
        check(photon_buffer_free(ctx, id));
    } else {
      if (parallel) {
#pragma omp parallel
        {
#pragma omp single
          threads = omp_get_num_threads();
#pragma omp for schedule(static)
          for (int i = 0; i < n; i++)
            out[i] = work.cpu(x[i], y[i]);
        }
      } else {
        for (int i = 0; i < n; i++)
          out[i] = work.cpu(x[i], y[i]);
      }
      total = ms(start);
    }
    for (int i = 0; i < n; i++) {
      double expected = work.cpu(x[i], y[i]);
      if (!std::isfinite(out[i]) ||
          std::abs(out[i] - expected) > 1e-9 + 1e-9 * std::abs(expected))
        throw std::runtime_error("Invalid native result");
    }
    if (r >= 0) {
      rusage usage{};
      if (getrusage(RUSAGE_SELF, &usage) != 0)
        throw std::runtime_error("Cannot read process RSS");
      std::cout << std::setprecision(17)
                << "{\"peak_rss_bytes\":" << usage.ru_maxrss * 1024
                << ",\"total\":" << total << ",\"threads\":" << threads;
      if (gpu)
        std::cout << ",\"upload\":" << upload << ",\"download\":" << download
                  << ",\"resident\":" << resident << ",\"kernel\":" << kernel;
      if (r == 0) {
        std::cout << ",\"period\":[";
        for (int i = 0; i < n && i < 250; ++i)
          std::cout << (i ? "," : "") << out[i];
        std::cout << "]";
      }
      std::cout << "}\n";
    }
  }
}
} // namespace

int main(int argc, char **argv) {
  try {
    if (argc != 5)
      throw std::runtime_error("Expected mode, workload, size, repetitions");
    int n = std::stoi(argv[3]), repeats = std::stoi(argv[4]);
    if (n < 1 || n > 100000000 || repeats < 1 || repeats > 100)
      throw std::runtime_error("Invalid size or repetitions");
    for (const auto &work : cases) {
      if (work.name == std::string(argv[2])) {
        if (std::string(argv[1]) == "ptx") {
          if (!photon_compile_target(source(work).c_str(), 8, 6))
            throw std::runtime_error(photon_last_error());
          return 0;
        }
        run(work, n, repeats, argv[1]);
        return 0;
      }
    }
    throw std::runtime_error("Unknown workload");
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
