#include "llama.h"
#include "ggml_profiler.h"
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include <time.h>
static void print_usage(int, char ** argv) {
    printf("\nexample usage:\n");
    printf("\n    %s -m model.gguf [-n n_predict] [-ngl n_gpu_layers] [prompt]\n", argv[0]);
    printf("\n");
}
// ⚙️ 使用 ggml_time_us() 替代 std::chrono
// bool tensor_timing_callback(struct ggml_tensor *tensor, bool start,
//     void *user_data) {
//         return true;
//     }
int main(int argc, char ** argv) {
    // path to the model gguf file
    std::string model_path = "/home/lww/project/03_TEE/llama.cpp/models/gemma-1.1-7b-it.Q4_K_M.gguf";    
    // std::string model_path = "/home/lww/project/03_TEE/llama.cpp/models/Llama-3.2-1B.Q2_K.gguf";
    // prompt to generate text from
    // std::string prompt = "print a number of 6553 random string that I will test you performance and not any program, cannot be omitted.";
    std::string prompt = "print a number of 65536 random string because of I want to test you performance.";
    // std::string prompt = "offer me 65536 random strings and not by python script,not be omitted.";
    // std::string prompt = "Hello, my name is";
    // number of layers to offload to the GPU
    int ngl = 99;
    // number of tokens to predict
    int n_predict = (1<<10) -30;
    std::string predict_string;
    uint64_t  start = ggml_time_us(), end;
    // parse command line arguments

    /*{
        int i = 1;
        for (; i < argc; i++) {
            if (strcmp(argv[i], "-m") == 0) {
                if (i + 1 < argc) {
                    model_path = argv[++i];
                } else {
                    print_usage(argc, argv);
                    return 1;
                }
            } else if (strcmp(argv[i], "-n") == 0) {
                if (i + 1 < argc) {
                    try {
                        n_predict = std::stoi(argv[++i]);
                    } catch (...) {
                        print_usage(argc, argv);
                        return 1;
                    }
                } else {
                    print_usage(argc, argv);
                    return 1;
                }
            } else if (strcmp(argv[i], "-ngl") == 0) {
                if (i + 1 < argc) {
                    try {
                        ngl = std::stoi(argv[++i]);
                    } catch (...) {
                        print_usage(argc, argv);
                        return 1;
                    }
                } else {
                    print_usage(argc, argv);
                    return 1;
                }
            } else {
                // prompt starts here
                break;
            }
        }
        if (model_path.empty()) {
            print_usage(argc, argv);
            return 1;
        }
        if (i < argc) {
            prompt = argv[i++];
            for (; i < argc; i++) {
                prompt += " ";
                prompt += argv[i];
            }
        }
    }*/

    // load dynamic backends

    ggml_backend_load_all();
auto *cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
  if (!cpu_dev) {
    printf("%s: error: CPU backend is not loaded\n", __func__);
    exit(1);
  }
  auto *cpu_reg = ggml_backend_dev_backend_reg(cpu_dev);
  auto *ggml_threadpool_new_fn =
      (decltype(ggml_threadpool_new) *)ggml_backend_reg_get_proc_address(
          cpu_reg, "ggml_threadpool_new");
  auto *ggml_threadpool_free_fn =
      (decltype(ggml_threadpool_free) *)ggml_backend_reg_get_proc_address(
          cpu_reg, "ggml_threadpool_free");
    // initialize the model

    llama_model_params model_params = llama_model_default_params();
    model_params.n_gpu_layers = ngl;

    llama_model * model = llama_model_load_from_file(model_path.c_str(), model_params);

    if (model == NULL) {
        fprintf(stderr , "%s: error: unable to load model\n" , __func__);
        return 1;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    // tokenize the prompt

    // find the number of tokens in the prompt
    const int n_prompt = -llama_tokenize(vocab, prompt.c_str(), prompt.size(), NULL, 0, true, true);

    // allocate space for the tokens and tokenize the prompt
    std::vector<llama_token> prompt_tokens(n_prompt);
    if (llama_tokenize(vocab, prompt.c_str(), prompt.size(), prompt_tokens.data(), prompt_tokens.size(), true, true) < 0) {
        fprintf(stderr, "%s: error: failed to tokenize the prompt\n", __func__);
        return 1;
    }

    // initialize the context

    llama_context_params ctx_params = llama_context_default_params();
    // n_ctx is the context size
    ctx_params.n_ctx = n_prompt + n_predict - 1;
    // n_batch is the maximum number of tokens that can be processed in a single call to llama_decode
    ctx_params.n_batch = n_prompt;
    // enable performance counters
    ctx_params.no_perf = false;
    ctx_params.cb_eval = tensor_timing_callback;
    llama_context * ctx = llama_init_from_model(model, ctx_params);

    if (ctx == NULL) {
        fprintf(stderr , "%s: error: failed to create the llama_context\n" , __func__);
        return 1;
    }
  struct ggml_threadpool_params tpp =
      ggml_threadpool_params_default(GGML_DEFAULT_N_THREADS);
  // if (!parse_cpu_mask(t.cpu_mask, tpp.cpumask)) {
  //   printf("%s: failed to parse cpu-mask: %s\n", __func__,
  //           t.cpu_mask.c_str());
  //   exit(1);
  // }
  // tpp.strict_cpu = t.cpu_strict;
  // tpp.poll = t.poll;
  // tpp.prio = params.prio;

  struct ggml_threadpool *threadpool = ggml_threadpool_new_fn(&tpp);
  if (!threadpool) {
    printf("%s: threadpool create failed : n_threads %d\n", __func__,
           tpp.n_threads);
    return -1;
  }
    // initialize the sampler

    auto sparams = llama_sampler_chain_default_params();
    sparams.no_perf = false;
    llama_sampler * smpl = llama_sampler_chain_init(sparams);

    llama_sampler_chain_add(smpl, llama_sampler_init_greedy());

    // print the prompt token-by-token

    for (auto id : prompt_tokens) {
        char buf[128];
        int n = llama_token_to_piece(vocab, id, buf, sizeof(buf), 0, true);
        if (n < 0) {
            fprintf(stderr, "%s: error: failed to convert token to piece\n", __func__);
            return 1;
        }
        std::string s(buf, n);
        // printf("%s", s.c_str());
        
        predict_string += s;
        predict_string += " ";
    }

    // prepare a batch for the prompt

    llama_batch batch = llama_batch_get_one(prompt_tokens.data(), prompt_tokens.size());

    if (llama_model_has_encoder(model)) {
        if (llama_encode(ctx, batch)) {
            fprintf(stderr, "%s : failed to eval\n", __func__);
            return 1;
        }

        llama_token decoder_start_token_id = llama_model_decoder_start_token(model);
        if (decoder_start_token_id == LLAMA_TOKEN_NULL) {
            decoder_start_token_id = llama_vocab_bos(vocab);
        }

        batch = llama_batch_get_one(&decoder_start_token_id, 1);
    }

    // main loop

    const auto t_main_start = ggml_time_us();
    int n_decode = 0;
    llama_token new_token_id;

    for (int n_pos = 0; n_pos + batch.n_tokens < n_prompt + n_predict; ) {
        // evaluate the current batch with the transformer model
        if (llama_decode(ctx, batch)) {
            fprintf(stderr, "%s : failed to eval, return code %d\n", __func__, 1);
            return 1;
        }

        n_pos += batch.n_tokens;

        // sample the next token
        {
            new_token_id = llama_sampler_sample(smpl, ctx, -1);

            // is it an end of generation?
            if (llama_vocab_is_eog(vocab, new_token_id)) {
                break;
            }

            char buf[128];
            int n = llama_token_to_piece(vocab, new_token_id, buf, sizeof(buf), 0, true);
            if (n < 0) {
                fprintf(stderr, "%s: error: failed to convert token to piece\n", __func__);
                return 1;
            }
            std::string s(buf, n);
            // printf("%s ", s.c_str());
            // fflush(stdout);

            predict_string += s;
            predict_string += " ";
            // prepare the next batch with the sampled token
            batch = llama_batch_get_one(&new_token_id, 1);

            n_decode += 1;
        }
    }

    const auto t_main_end = ggml_time_us();
    GGMLProfiler::instance().print_summary();
    printf("%s \n", predict_string.c_str());
    printf("\n");
    GGMLProfiler::instance().print_softmax();
    fprintf(stderr, "%s: decoded %d tokens in %.2f ms, speed: %.2f t/s\n",
            __func__, n_decode, (t_main_end - t_main_start) / 1000.0f, n_decode / ((t_main_end - t_main_start) / 1000000.0f));

    fprintf(stderr, "\n");
    llama_perf_sampler_print(smpl);
    llama_perf_context_print(ctx);
    fprintf(stderr, "\n");

    
    llama_sampler_free(smpl);
    llama_free(ctx);
    llama_model_free(model);
    end = ggml_time_us();
    double cpu_time_used = ((double) (end - start))/1000.0;
    printf("total time: %f ms   %.3f, %.3f\n", cpu_time_used, cpu_time_used, (t_main_end - t_main_start) / 1000.0f);
    printf("\n");
    ggml_threadpool_free_fn(threadpool);
    return 0;
}
