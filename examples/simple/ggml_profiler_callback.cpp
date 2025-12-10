#include "ggml-backend.h"
#include "ggml.h"
#include "ggml_profiler.h"
#include <string.h>
#include <unordered_map>

// ⚙️ 使用 ggml_time_us() 替代 std::chrono
bool tensor_timing_callback(struct ggml_tensor *tensor, bool start,
                            void *user_data) {
  static std::unordered_map<const ggml_tensor *, uint64_t> start_times;
  // if (tensor->op == GGML_OP_MUL_MAT) {
  //   struct ggml_tensor *a = tensor->src[0];
  //   struct ggml_tensor *b = tensor->src[1];

  //   if (strncmp("attn_norm_r", b->name, 11) == 0 ||
  //       strncmp("attn_norm", b->name, 9) == 0 ||
  //       strncmp("K_padding", a->name, 8) == 0 ||
  //       strncmp("Q_padding", b->name, 8) == 0 ||
  //       strncmp("K_padding", b->name, 8) == 0 ||
  //       strncmp("Q_padding", a->name, 8) == 0 ||
  //       strncmp("attn_q.weight", a->name + 6, 11) == 0 ||
  //       strncmp("attn_k.weight", a->name + 6, 11) == 0 // blk.2.attn_v.weight
  //       || strncmp("attn_v.weight", a->name + 6, 11) == 0 ||
  //       strncmp("attn_q.weight", a->name + 7, 11) == 0 ||
  //       strncmp("attn_k.weight", a->name + 7, 11) == 0 //
  //       blk.11.attn_v.weight
  //       || strncmp("attn_v.weight", a->name + 7, 11) == 0
  //       //||
  //       // strncmp("ffn_down.weight", a->name + 6, 11) == 0||
  //       // strncmp("ffn_down.weight", a->name + 7, 11) == 0 ||
  //       // strncmp("ffn_gate_par", b->name, 11) == 0
  //   ) {
  // return false;
  if (start) {
    start_times[tensor] = ggml_time_us();
    // if (tensor->op == GGML_OP_MUL_MAT) {
    //   struct ggml_tensor *a = tensor->src[0];
    //   struct ggml_tensor *b = tensor->src[1];
    //   if (strncmp("attn_norm_r", b->name, 11) == 0 ||
    //       strncmp("attn_norm", b->name, 9) == 0 ||
    //       // strncmp("K_padding", a->name, 8) == 0 ||
    //       // strncmp("Q_padding", b->name, 8) == 0 ||
    //       // strncmp("K_padding", b->name, 8) == 0 ||
    //       // strncmp("Q_padding", a->name, 8) == 0 ||
    //       strncmp("attn_q.weight", a->name + 6, 11) == 0 ||
    //       strncmp("attn_k.weight", a->name + 6, 11) == 0 ||// blk.2.attn_v.weight
    //       strncmp("attn_v.weight", a->name + 6, 11) == 0 ||
    //       strncmp("attn_q.weight", a->name + 7, 11) == 0 ||
    //       strncmp("attn_k.weight", a->name + 7, 11) == 0 ||// blk .11.attn_v.weight
    //       strncmp("attn_v.weight", a->name + 7, 11) == 0||
    //       strncmp("ffn_down.weight", a->name + 6, 11) == 0||
    //       strncmp("ffn_down.weight", a->name + 7, 11) == 0 ||
    //       strncmp("ffn_gate_par", b->name, 11) == 0
    //   ) {
        // return true;
    //   } else {
    //     return false;
    //   }
    // } else {
    //   return false;
    // }

  } else {
    auto it = start_times.find(tensor);
    if (it != start_times.end()) {
      uint64_t elapsed = ggml_time_us() - it->second;
      const char *name = strlen(tensor->name) != 0 ? tensor->name : "unnamed";
      GGMLProfiler::instance().record(name, static_cast<double>(elapsed));
      start_times.erase(it);
    }
  }
  // }
  // }

  return true;
}

