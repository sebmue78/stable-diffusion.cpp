#include "conditioning/text_generation.h"

#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <random>
#include <set>

#include "core/util.h"
#include "model/te/llm.hpp"
#include "runtime/text_sampler.h"
#include "tokenizers/tokenizer.h"

namespace sd::text {

    namespace {

        // Prompt plus generated tokens; the KV cache costs ~144 KB per token on Qwen3-VL 8B.
        constexpr int64_t MAX_CONTEXT = 16384;

        using clock = std::chrono::steady_clock;

        float seconds_since(clock::time_point t0) {
            return std::chrono::duration<float>(clock::now() - t0).count();
        }

        // Size the vision tower sees: a multiple of the merged patch, scaled down to max_pixels if set.
        void vision_size(int width, int height, int factor, int max_pixels, int& out_w, int& out_h) {
            if (max_pixels > 0 && static_cast<double>(width) * height > max_pixels) {
                const double scale = std::sqrt(static_cast<double>(max_pixels) / (static_cast<double>(width) * height));
                out_w              = std::max(factor, static_cast<int>(std::floor(width * scale / factor)) * factor);
                out_h              = std::max(factor, static_cast<int>(std::floor(height * scale / factor)) * factor);
                return;
            }
            out_w = std::max(factor, static_cast<int>(std::lround(static_cast<double>(width) / factor)) * factor);
            out_h = std::max(factor, static_cast<int>(std::lround(static_cast<double>(height) / factor)) * factor);
        }

        // RGB in [-1, 1] at the vision size, alpha composited on white like the Qwen-Image 2.1 conditioner.
        sd::Tensor<float> vision_input(const PromptImage& image, int width, int height) {
            const int64_t w = image.width, h = image.height, ch = image.channels;
            sd::Tensor<float> rgb({w, h, 3, 1});
            for (int64_t y = 0; y < h; ++y) {
                for (int64_t x = 0; x < w; ++x) {
                    const uint8_t* px = image.pixels + (y * w + x) * ch;
                    const float alpha = ch == 4 ? px[3] / 255.f : 1.f;
                    for (int64_t c = 0; c < 3; ++c) {
                        const float v       = px[std::min<int64_t>(c, ch == 2 ? 0 : ch - 1)] / 255.f;
                        rgb.index(x, y, c, 0) = 2.f * (v * alpha + 1.f - alpha) - 1.f;
                    }
                }
            }
            if (w != width || h != height) {
                rgb = sd::ops::interpolate(rgb, {width, height, 3, 1});
            }
            return rgb;
        }

    }  // namespace

    GenerationResult generate(LLM::LLMRunner& llm,
                              Tokenizer& tokenizer,
                              int n_threads,
                              const GenerationRequest& request,
                              const std::function<bool(const std::string&)>& on_piece,
                              const std::function<bool()>& cancelled) {
        GenerationResult res;
        auto fail = [&](std::string why) {
            LOG_ERROR("text generation: %s", why.c_str());
            res.ok    = false;
            res.error = std::move(why);
            return res;
        };
        if (request.max_tokens <= 0) {
            return fail("max_tokens must be positive");
        }
        if (!request.images.empty() && !llm.enable_vision) {
            return fail("images need the Qwen3-VL vision weights (--llm_vision or a combined encoder)");
        }
        const auto t_start = clock::now();

        std::set<int32_t> stop_tokens;
        for (const char* special : {"<|im_end|>", "<|endoftext|>"}) {
            std::vector<int> id;
            if (!tokenizer.encode(special, id) || id.size() != 1) {
                return fail(std::string("the tokenizer has no ") + special + " token");
            }
            stop_tokens.insert(id[0]);
        }

        // Chat template with one <|image_pad|> per image, which the LLM replaces with all of the image's
        // embeddings; indices count the expanded sequence. Image token counts follow from the sizes.
        const int patch  = llm.config.vision.patch_size;
        const int factor = patch * llm.config.vision.spatial_merge_size;
        std::string prompt;
        if (!request.system_prompt.empty()) {
            prompt += "<|im_start|>system\n" + request.system_prompt + "<|im_end|>\n";
        }
        prompt += "<|im_start|>user\n";
        std::vector<std::pair<int, int>> sizes;
        std::vector<int> embed_index;
        int image_extra_tokens = 0;
        for (size_t i = 0; i < request.images.size(); ++i) {
            const PromptImage& image = request.images[i];
            if (image.pixels == nullptr || image.width <= 0 || image.height <= 0 || image.channels < 1 || image.channels > 4) {
                return fail("invalid image " + std::to_string(i));
            }
            int w = 0, h = 0;
            vision_size(image.width, image.height, factor, request.image_max_pixels, w, h);
            if (request.images.size() > 1) {
                prompt += (i == 0 ? "" : " ") + std::string("<image") + std::to_string(i + 1) + ">";
            }
            prompt += "<|vision_start|>";
            std::vector<int> prefix;
            if (!tokenizer.encode(prompt, prefix)) {
                return fail("failed to tokenize the prompt");
            }
            embed_index.push_back(static_cast<int>(prefix.size()) + image_extra_tokens);
            sizes.emplace_back(w, h);
            image_extra_tokens += (w / factor) * (h / factor) - 1;
            prompt += "<|image_pad|><|vision_end|>";
        }
        prompt += request.prompt + "<|im_end|>\n<|im_start|>assistant\n";
        std::vector<int> ids;
        if (!tokenizer.encode(prompt, ids) || ids.empty()) {
            return fail("failed to tokenize the prompt");
        }
        const int64_t prompt_tokens = static_cast<int64_t>(ids.size()) + image_extra_tokens;
        if (prompt_tokens + request.max_tokens > MAX_CONTEXT) {
            return fail(sd_format("prompt (%" PRId64 " tokens) + max_tokens (%d) exceeds the %" PRId64 "-token limit",
                                  prompt_tokens, request.max_tokens, MAX_CONTEXT));
        }
        res.prompt_tokens = static_cast<int>(prompt_tokens);

        LLM::ImageEmbeds image_embeds;
        LLM::DeepStackImageEmbeds deepstack;
        std::vector<LLM::ImageGrid> grids;
        const auto t_image = clock::now();
        for (size_t i = 0; i < request.images.size(); ++i) {
            const auto [w, h] = sizes[i];
            auto outputs      = llm.encode_image_outputs(n_threads, vision_input(request.images[i], w, h), false);
            const int count   = (w / factor) * (h / factor);
            if (outputs.size() < 2 || outputs[0].shape()[1] != count) {
                llm.runner_end();
                return fail("failed to encode image " + std::to_string(i));
            }
            image_embeds.emplace_back(embed_index[i], std::move(outputs[0]));
            deepstack.resize(outputs.size() - 1);
            for (size_t layer = 1; layer < outputs.size(); ++layer) {
                deepstack[layer - 1].emplace_back(embed_index[i], std::move(outputs[layer]));
            }
            grids.push_back({embed_index[i], count, h / patch, w / patch});
        }
        res.image_s = request.images.empty() ? 0.f : seconds_since(t_image);

        res.seed = request.seed >= 0 ? request.seed : static_cast<int64_t>(std::random_device{}() & 0x7fffffff);
        SamplingParams sampling;
        sampling.temperature      = request.temperature;
        sampling.top_p            = request.top_p;
        sampling.top_k            = request.top_k;
        sampling.presence_penalty = request.presence_penalty;
        Sampler sampler(sampling, static_cast<uint64_t>(res.seed));

        TokenStreamDecoder stream(tokenizer, true);
        bool stopped_early = false;
        auto emit          = [&](const std::string& piece) {
            if (piece.empty()) {
                return true;
            }
            res.text += piece;
            return !on_piece || on_piece(piece);
        };
        // Decode time runs from the first to the last token, so it leaves out releasing the KV cache.
        auto t_decode    = clock::now();
        auto t_last      = t_decode;
        bool first_token = true;
        auto on_token    = [&](int32_t token, const sd::Tensor<float>&) {
            t_last = clock::now();
            if (first_token) {
                res.prefill_s = std::chrono::duration<float>(t_last - t_decode).count();
                t_decode      = t_last;
                first_token   = false;
            }
            if (stop_tokens.count(token)) {
                return true;
            }
            if ((cancelled && cancelled()) || !emit(stream.push(token))) {
                stopped_early = true;
                return false;
            }
            return true;
        };
        std::vector<int32_t> tokens;
        const bool ok = llm.generate(n_threads, sd::Tensor<int32_t>::from_vector(ids), image_embeds, deepstack, grids,
                                     request.max_tokens, stop_tokens, tokens, &sampler, on_token);
        res.decode_s  = std::chrono::duration<float>(t_last - t_decode).count();
        if (!ok) {
            return fail(sd_format("failed after %zu tokens", tokens.size()));
        }
        if (!stopped_early && !emit(stream.flush())) {
            stopped_early = true;
        }
        const bool stopped   = !tokens.empty() && stop_tokens.count(tokens.back());
        res.generated_tokens = static_cast<int>(tokens.size()) - (stopped ? 1 : 0);
        res.finish           = stopped_early ? FinishReason::Cancelled : stopped ? FinishReason::Stop
                                                                                 : FinishReason::Length;
        res.ok               = true;
        LOG_INFO("text generation: %d prompt tokens, %d generated in %.2fs (prefill %.2fs, %.1f tok/s), seed %" PRId64,
                 res.prompt_tokens, res.generated_tokens, seconds_since(t_start), res.prefill_s,
                 res.decode_s > 0 ? (tokens.size() - 1) / res.decode_s : 0.0, res.seed);
        return res;
    }

}  // namespace sd::text
