#pragma once
#include "ggml.h" // 确保能使用 ggml_get_us()
#include <algorithm>
#include <cstring>
#include <cmath>
#include <cstdio>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>
struct OpSample {
  double time_us;
};

struct OpStat {
  std::vector<OpSample> samples;
  double total_time_us = 0.0;
  size_t count = 0;
};

class GGMLProfiler {
public:
  static GGMLProfiler &instance() {
    static GGMLProfiler inst;
    return inst;
  }

  void record(const std::string &name, double time_us) {
    std::lock_guard<std::mutex> lock(mu_);
    auto &s = stats_[name];
    // 如果是第一次出现该算子，则在顺序列表中登记
    if (s.count == 0)
      order_.push_back(name);
    s.samples.push_back({time_us});
    s.total_time_us += time_us;
    s.count++;
  }

  void print_summary(double anomaly_sigma = 3.0) {
    std::lock_guard<std::mutex> lock(mu_);
    printf("========= GGML OPERATOR TIME SUMMARY ========%s\n", "=");
    double sum = 0;
    double attention_kq = 0, kq_soft_max=0, kqv=0;
    for (const auto &name : order_) {
      auto it = stats_.find(name);
      if (it == stats_.end())
        continue;
      const auto &s = it->second;
      size_t n = s.samples.size();
      if (n == 0)
        continue;
      sum += s.total_time_us;
      if (strncmp(name.c_str(), "kq-",  3) == 0) {
        attention_kq += s.total_time_us;
      }else if (strncmp(name.c_str(), "kqv-",  4) == 0) {
        kqv += s.total_time_us;
      }else if (strncmp(name.c_str(), "kq_soft_max",  11) == 0) {
        kq_soft_max += s.total_time_us;
      } 
    }
    
    printf("op name, avg(us), percent(%%), std(us), count, anomaly, min samples, min samples, max samples, max samples,\n");
    for (const auto &name : order_) {
      auto it = stats_.find(name);
      if (it == stats_.end())
        continue;
      const auto &s = it->second;
      size_t n = s.samples.size();
      if (n == 0)
        continue;

      double mean = s.total_time_us / n;
      double var = 0.0;
      for (auto &x : s.samples)
        var += (x.time_us - mean) * (x.time_us - mean);
      var /= n;
      double stddev = sqrt(var);

      // 排序查找最小和最大样本
      std::vector<double> times;
      times.reserve(n);
      for (auto &x : s.samples)
        times.push_back(x.time_us);
      std::sort(times.begin(), times.end());

      size_t min_n = std::min<size_t>(2, times.size());
      size_t max_n = std::min<size_t>(2, times.size());

      // 异常检测
      size_t anomaly_count = 0;
      for (auto &x : times)
        if (fabs(x - mean) > anomaly_sigma * stddev)
          anomaly_count++;
      printf("%-40s, %.3f, %.3f %%, %.2f, %zu, %zu ,", name.c_str(), mean, (s.total_time_us / sum) * 100, stddev, n, anomaly_count);

      for (size_t i = 0; i < min_n; ++i)
        printf("%.3f, ", times[i]);
      // printf(",  %s", ":");
      for (size_t i = 0; i < max_n; ++i)
        printf("%.3f, ", times[times.size() - 1 - i]);
      printf(" %s\n", "-");
    }
    printf("attention_kq total time: %.3f ms, percent: %.3f %%\n", attention_kq / 1000, (attention_kq / sum) * 100);
    printf("kqv total time: %.3f ms, percent: %.3f %%\n", kqv / 1000, (kqv / sum) * 100);
    printf("kq_soft_max total time: %.3f ms, percent: %.3f %%\n", kq_soft_max / 1000, (kq_soft_max / sum) * 100);
    printf("%.3f, %.3f, %.3f\n", attention_kq/1000, kqv/1000, kq_soft_max/1000);
    printf("======================all compute time: %.3f us=======================\n", sum);
  }

  void print_softmax() {
    std::lock_guard<std::mutex> lock(mu_);
    printf("========= GGML OPERATOR TIME SUMMARY ========%s\n", "=");
    double sum = 0;
    double attention_kq = 0, kq_soft_max=0, kqv=0, kq_concat=0;
    for (const auto &name : order_) {
      auto it = stats_.find(name);
      if (it == stats_.end())
        continue;
      const auto &s = it->second;
      size_t n = s.samples.size();
      if (n == 0)
        continue;
      sum += s.total_time_us;
      if (strncmp(name.c_str(), "kq-",  3) == 0) {
        attention_kq += s.total_time_us;
      }else if (strncmp(name.c_str(), "kq_concat",  9) == 0) {
        kq_concat += s.total_time_us;
      }else if (strncmp(name.c_str(), "kqv-",  4) == 0) {
        kqv += s.total_time_us;
      }else if (strncmp(name.c_str(), "kq_soft_max",  11) == 0) {
        kq_soft_max += s.total_time_us;
      } 
    }
    
    printf("kq total time: %.3f ms, percent: %.3f %%\n", attention_kq / 1000, (attention_kq / sum) * 100);
    printf("kq_concat total time: %.3f ms, percent: %.3f %%\n", kq_concat / 1000, (kq_concat / sum) * 100);
    printf("kqv total time: %.3f ms, percent: %.3f %%\n", kqv / 1000, (kqv / sum) * 100);
    printf("kq_soft_max total time: %.3f ms, percent: %.3f %%\n", kq_soft_max / 1000, (kq_soft_max / sum) * 100);
    printf("%.3f, %.3f, %.3f\n", attention_kq/1000, kqv/1000, kq_soft_max/1000);
    printf("======================all compute time: %.3f us=======================\n", sum);
  }
  
  void reset() {
    std::lock_guard<std::mutex> lock(mu_);
    stats_.clear();
    order_.clear();
  }

private:
  std::unordered_map<std::string, OpStat> stats_;
  std::vector<std::string> order_; // 按记录顺序存储算子名称
  std::mutex mu_;
};
bool tensor_timing_callback(struct ggml_tensor *tensor, bool start,
                            void *user_data);