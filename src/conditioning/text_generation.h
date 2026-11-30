#ifndef __SD_CONDITIONING_TEXT_GENERATION_H__
#define __SD_CONDITIONING_TEXT_GENERATION_H__

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace LLM {
    struct LLMRunner;
}
class Tokenizer;

namespace sd::text {

    // Interleaved 8-bit pixels: channels (1 to 4) vary fastest, then x, then y.
    struct PromptImage {
        const uint8_t* pixels = nullptr;
        int width             = 0;
        int height            = 0;
        int channels          = 0;
    };

    struct GenerationRequest {
        std::string system_prompt;
        std::string prompt;
        std::vector<PromptImage> images;
        int image_max_pixels   = 0;
        int max_tokens         = 512;
        float temperature      = 0.f;
        float top_p            = 1.f;
        int top_k              = 0;
        float presence_penalty = 0.f;
        int64_t seed           = -1;
    };

    enum class FinishReason {
        Stop,
        Length,
        Cancelled,
    };

    struct GenerationResult {
        bool ok = false;
        std::string text;
        std::string error;
        int64_t seed         = 0;
        int prompt_tokens    = 0;
        int generated_tokens = 0;
        FinishReason finish  = FinishReason::Stop;
        float image_s        = 0.f;
        float prefill_s      = 0.f;
        float decode_s       = 0.f;
    };

    // Chat-template generation with a Qwen3-VL LLM that has an LM head. on_piece receives complete UTF-8
    // pieces and returns false to stop; cancelled() is polled once per token.
    GenerationResult generate(LLM::LLMRunner& llm,
                              Tokenizer& tokenizer,
                              int n_threads,
                              const GenerationRequest& request,
                              const std::function<bool(const std::string&)>& on_piece,
                              const std::function<bool()>& cancelled);

}  // namespace sd::text

#endif  // __SD_CONDITIONING_TEXT_GENERATION_H__
