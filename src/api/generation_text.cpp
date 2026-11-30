#include <chrono>
#include <cstdlib>
#include <cstring>

#include "api/api.h"
#include "api/generation.h"
#include "api/generation_program.h"
#include "dgl/models/text_encoder.h"
#include "model_loader.h"

namespace sd::api {
    namespace {
        std::shared_ptr<dgl::models::TextEncoder> load_text_encoder(GenerationContext& context) {
            auto value   = execute_program(context, text_encoder_program(context));
            auto encoder = value.as<dgl::models::TextEncoder>();
            if (!encoder)
                throw dgl::Error(SD_STATUS_GENERATION_FAILED, "the text encoder program returned no text encoder");
            return encoder;
        }
    }

    sd_status_t supports_text_generation(GenerationContext& context, bool* supported) {
        GenerationRun request(context);
        *supported = load_text_encoder(context)->supports_text_generation();
        return SD_STATUS_OK;
    }

    sd_status_t generate_text(GenerationContext& context,
                              const sd_text_gen_params_t& params,
                              sd_text_cb_t on_piece,
                              void* data,
                              char** text_out,
                              sd_text_gen_result_t* result_out) {
        if (!params.prompt || params.max_tokens <= 0 || params.images_count < 0 || (params.images_count > 0 && !params.images))
            throw dgl::Error(SD_STATUS_INVALID_ARGUMENT, "invalid text generation parameters");
        sd::text::GenerationRequest request;
        request.system_prompt    = params.system_prompt ? params.system_prompt : "";
        request.prompt           = params.prompt;
        request.image_max_pixels = params.image_max_pixels;
        request.max_tokens       = params.max_tokens;
        request.temperature      = params.sample_params.temperature;
        request.top_p            = params.sample_params.top_p;
        request.top_k            = params.sample_params.top_k;
        request.presence_penalty = params.sample_params.presence_penalty;
        request.seed             = params.sample_params.seed;
        for (int i = 0; i < params.images_count; ++i) {
            const sd_tensor_t* image = params.images[i];
            if (!image || sd_tensor_type(image) != SD_TENSOR_U8 || sd_tensor_rank(image) != 3)
                throw dgl::Error(SD_STATUS_INVALID_ARGUMENT, "text generation images must be U8 [C,W,H]");
            request.images.push_back({static_cast<const uint8_t*>(sd_tensor_data(image)),
                                      static_cast<int>(sd_tensor_dim(image, 1)),
                                      static_cast<int>(sd_tensor_dim(image, 2)),
                                      static_cast<int>(sd_tensor_dim(image, 0))});
        }

        GenerationRun run(context);
        const auto t_start = std::chrono::steady_clock::now();
        auto encoder       = load_text_encoder(context);
        const float prepare_s = std::chrono::duration<float>(std::chrono::steady_clock::now() - t_start).count();
        auto piece            = [&](const std::string& text) { return !on_piece || on_piece(text.c_str(), data); };
        auto cancelled        = [&] { return context.cancellation.load() == SD_CANCEL_ALL; };
        auto res = encoder->generate_text(request, piece, cancelled);
        if (!res.ok)
            throw dgl::Error(SD_STATUS_GENERATION_FAILED, res.error);
        if (result_out) {
            result_out->seed             = res.seed;
            result_out->prompt_tokens    = res.prompt_tokens;
            result_out->generated_tokens = res.generated_tokens;
            result_out->finish_reason    = res.finish == sd::text::FinishReason::Stop     ? SD_TEXT_FINISH_STOP
                                           : res.finish == sd::text::FinishReason::Length ? SD_TEXT_FINISH_LENGTH
                                                                                          : SD_TEXT_FINISH_CANCELLED;
            result_out->prepare_s        = prepare_s;
            result_out->image_s          = res.image_s;
            result_out->prefill_s        = res.prefill_s;
            result_out->decode_s         = res.decode_s;
        }
        char* out = static_cast<char*>(std::malloc(res.text.size() + 1));
        if (!out)
            throw std::bad_alloc();
        std::memcpy(out, res.text.c_str(), res.text.size() + 1);
        *text_out = out;
        return SD_STATUS_OK;
    }
}

void sd_text_gen_params_init(sd_text_gen_params_t* params) {
    if (!params)
        return;
    *params                                = {};
    params->prompt                         = "";
    params->max_tokens                     = 512;
    params->sample_params.temperature      = 0.f;
    params->sample_params.top_p            = 1.f;
    params->sample_params.top_k            = 0;
    params->sample_params.presence_penalty = 0.f;
    params->sample_params.seed             = -1;
}

sd_status_t sd_ctx_supports_text_generation(sd_ctx_t* context, bool* supported_out) {
    if (supported_out)
        *supported_out = false;
    return sd::api::call([&] {
        if (!context || !context->engine || !supported_out)
            return sd::api::error(SD_STATUS_INVALID_ARGUMENT, nullptr, "context and supported_out are required");
        return sd::api::supports_text_generation(*context->engine, supported_out);
    },
                         SD_STATUS_LOAD_FAILED);
}

sd_status_t sd_generate_text(sd_ctx_t* context,
                             const sd_text_gen_params_t* params,
                             sd_text_cb_t on_piece,
                             void* data,
                             char** text_out,
                             sd_text_gen_result_t* result_out) {
    if (text_out)
        *text_out = nullptr;
    if (result_out)
        *result_out = {};
    return sd::api::call([&] {
        if (!context || !context->engine || !params || !text_out)
            return sd::api::error(SD_STATUS_INVALID_ARGUMENT, nullptr, "context, params and text_out are required");
        return sd::api::generate_text(*context->engine, *params, on_piece, data, text_out, result_out);
    },
                         SD_STATUS_GENERATION_FAILED);
}

void sd_free_text(char* text) {
    std::free(text);
}

bool sd_llm_file_has_lm_head(const char* llm_path) {
    if (!llm_path || !*llm_path)
        return false;
    try {
        ModelLoader loader;
        if (!loader.init_from_file_and_convert_name(llm_path, "text_encoders.llm."))
            return false;
        for (const auto& name : loader.get_tensor_names())
            if (name == "text_encoders.llm.lm_head.weight")
                return true;
    } catch (...) {
    }
    return false;
}
