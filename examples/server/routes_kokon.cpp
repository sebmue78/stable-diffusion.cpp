// Kokon's endpoints on top of sd-server: a synchronous ESRGAN upscale and text generation with the
// text encoder's LLM (prompt enhancer). Kept in their own file so upstream changes to the other
// routes merge cleanly.

#include "routes.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <shared_mutex>

#include "async_jobs.h"
#include "common/common.h"
#include "common/media_io.h"
#include "common/resource_owners.hpp"
#include "model_catalog.h"

namespace {

    constexpr uint32_t k_max_upscale_dimension = 8192;
    constexpr int k_max_text_tokens            = 4096;
    constexpr int k_max_text_images            = 4;

    // A request that uses the context outside the job queue, so idle timers see it.
    class ContextUse {
        AsyncJobManager& manager_;
        const SDSvrParams& params_;

    public:
        explicit ContextUse(const ServerRuntime& runtime)
            : manager_(*runtime.async_job_manager), params_(*runtime.svr_params) {
            std::lock_guard<std::mutex> lock(manager_.mutex);
            ++manager_.synchronous_jobs;
        }
        ContextUse(const ContextUse&)            = delete;
        ContextUse& operator=(const ContextUse&) = delete;
        ~ContextUse() {
            {
                std::lock_guard<std::mutex> lock(manager_.mutex);
                --manager_.synchronous_jobs;
                manager_.record_context_job_completion(params_);
            }
            manager_.cv.notify_one();
        }
    };

    void error(httplib::Response& res, int status, const std::string& message) {
        res.status = status;
        res.set_content(json({{"error", message}}).dump(), "application/json");
    }

    bool valid_upscale_dimensions(const SDImage& image, int factor, int repeats) {
        if (image.width == 0 || image.height == 0 || factor < 1 || repeats < 1 || repeats > 4) {
            return false;
        }
        uint32_t width  = image.width;
        uint32_t height = image.height;
        for (int i = 0; i < repeats; ++i) {
            if (width > k_max_upscale_dimension / factor || height > k_max_upscale_dimension / factor) {
                return false;
            }
            width *= factor;
            height *= factor;
        }
        return true;
    }

    // The LM head check reads the text encoder file's tensor names once per path.
    bool text_generation_available(const ServerRuntime& runtime) {
        static std::mutex mutex;
        static std::map<std::string, bool> known;
        const std::string path = runtime.ctx_params->llm_path;
        if (path.empty()) {
            return false;
        }
        std::lock_guard<std::mutex> lock(mutex);
        auto it = known.find(path);
        if (it == known.end()) {
            it = known.emplace(path, sd_llm_file_has_lm_head(path.c_str())).first;
        }
        return it->second;
    }

    struct TextGenRequest {
        std::string system_prompt;
        std::string prompt;
        std::vector<SDTensorPtr> images;
        std::vector<const sd_tensor_t*> image_views;
        sd_text_gen_params_t params;
        bool stream = true;
    };

    bool parse_text_gen_request(const json& body, TextGenRequest& request, std::string& error_message) {
        if (!body.is_object()) {
            error_message = "body must be an object";
            return false;
        }
        sd_text_gen_params_init(&request.params);
        if (!body.contains("prompt") || !body["prompt"].is_string() || body["prompt"].get<std::string>().empty()) {
            error_message = "prompt is required";
            return false;
        }
        if (!body.contains("system_prompt") || !body["system_prompt"].is_string()) {
            error_message = "system_prompt is required (an empty string means no system prompt)";
            return false;
        }
        request.prompt        = body["prompt"].get<std::string>();
        request.system_prompt = body["system_prompt"].get<std::string>();
        request.stream        = body.value("stream", true);

        request.params.max_tokens       = body.value("max_tokens", request.params.max_tokens);
        request.params.image_max_pixels = body.value("image_max_pixels", 0);
        if (request.params.max_tokens < 1 || request.params.max_tokens > k_max_text_tokens) {
            error_message = "max_tokens must be between 1 and " + std::to_string(k_max_text_tokens);
            return false;
        }
        if (request.params.image_max_pixels < 0) {
            error_message = "image_max_pixels must not be negative";
            return false;
        }
        if (body.contains("sampling")) {
            const json& s = body["sampling"];
            if (!s.is_object()) {
                error_message = "sampling must be an object";
                return false;
            }
            sd_text_sample_params_t& sp = request.params.sample_params;
            sp.temperature              = s.value("temperature", sp.temperature);
            sp.top_p                    = s.value("top_p", sp.top_p);
            sp.top_k                    = s.value("top_k", sp.top_k);
            sp.presence_penalty         = s.value("presence_penalty", sp.presence_penalty);
            sp.seed                     = s.value("seed", sp.seed);
            if (!std::isfinite(sp.temperature) || sp.temperature < 0.f || !std::isfinite(sp.top_p) || sp.top_p <= 0.f ||
                sp.top_p > 1.f || sp.top_k < 0 || !std::isfinite(sp.presence_penalty)) {
                error_message = "sampling needs temperature >= 0, 0 < top_p <= 1, top_k >= 0 and a finite presence_penalty";
                return false;
            }
        }
        if (body.contains("images")) {
            const json& images = body["images"];
            if (!images.is_array() || images.size() > static_cast<size_t>(k_max_text_images)) {
                error_message = "images must be an array of at most " + std::to_string(k_max_text_images) + " base64 images";
                return false;
            }
            for (const auto& item : images) {
                SDImageOwner image;
                if (!item.is_string() || !decode_base64_image(item.get<std::string>(), 3, 0, 0, image) || image.get().data == nullptr) {
                    error_message = "image " + std::to_string(request.images.size()) + " could not be read";
                    return false;
                }
                auto tensor = image_tensor(image.get());
                if (!tensor) {
                    error_message = "image " + std::to_string(request.images.size()) + " could not be read";
                    return false;
                }
                request.images.push_back(std::move(tensor));
            }
        }
        for (const auto& image : request.images) {
            request.image_views.push_back(image.get());
        }
        request.params.system_prompt = request.system_prompt.c_str();
        request.params.prompt        = request.prompt.c_str();
        request.params.images        = request.image_views.data();
        request.params.images_count  = static_cast<int>(request.image_views.size());
        return true;
    }

    const char* finish_reason_name(sd_text_finish_reason_t reason) {
        switch (reason) {
            case SD_TEXT_FINISH_STOP:
                return "stop";
            case SD_TEXT_FINISH_LENGTH:
                return "length";
            default:
                return "cancelled";
        }
    }

    json text_gen_done_json(const std::string& text, const sd_text_gen_result_t& result) {
        return {
            {"text", text},
            {"finish_reason", finish_reason_name(result.finish_reason)},
            {"seed", result.seed},
            {"usage", {{"prompt_tokens", result.prompt_tokens}, {"completion_tokens", result.generated_tokens}}},
            {"timings", {{"prepare_s", result.prepare_s}, {"image_s", result.image_s}, {"prefill_s", result.prefill_s}, {"decode_s", result.decode_s}}},
        };
    }

    bool write_sse(httplib::DataSink& sink, const char* event, const json& data) {
        // dump() escapes newlines, so the payload is always one SSE data line.
        const std::string message = std::string("event: ") + event + "\ndata: " + data.dump() + "\n\n";
        return sink.write(message.data(), message.size());
    }

    std::string last_error() {
        const char* e = sd_get_last_error();
        return e && *e ? e : "text generation failed";
    }

    // Runs one generation with the context held. Returns false (and sets message) on failure.
    bool run_text_generation(ServerRuntime& runtime, TextGenRequest& request, sd_text_cb_t on_piece, void* data,
                             std::string& text, sd_text_gen_result_t& result, std::string& message) {
        ContextUse use(runtime);
        std::lock_guard<std::mutex> ctx_lock(*runtime.sd_ctx_mutex);
        if (!has_current_model(runtime)) {
            message = "no current model is configured";
            return false;
        }
        char* out = nullptr;
        if (sd_generate_text(runtime.sd_ctx, &request.params, on_piece, data, &out, &result) != SD_STATUS_OK || !out) {
            message = last_error();
            sd_free_text(out);
            return false;
        }
        text = out;
        sd_free_text(out);
        return true;
    }

}  // namespace

json kokon_capabilities(const ServerRuntime& runtime) {
    bool upscale = false;
    {
        std::lock_guard<std::mutex> lock(*runtime.upscaler_mutex);
        for (const auto& entry : *runtime.upscaler_cache) {
            upscale = upscale || entry.image_upscale_factor > 0;
        }
    }
    // 2: the one-context engine, which rejects image_preprocess and ref_image_args (it applies each
    // model's own reference rules).
    return {
        {"kokon_api", 2},
        {"upscale", upscale},
        {"text_generation", text_generation_available(runtime)},
        {"max_upscale_width", k_max_upscale_dimension},
        {"max_upscale_height", k_max_upscale_dimension},
        {"max_text_tokens", k_max_text_tokens},
        {"max_text_images", k_max_text_images},
    };
}

void register_kokon_endpoints(httplib::Server& svr, ServerRuntime& rt) {
    ServerRuntime* runtime = &rt;
    RuntimeRoutes routes(svr, rt);

    // Synchronous ESRGAN pass with an RGB model from --hires-upscalers-dir. It waits for a running job and
    // holds the context, so an upscale never shares the GPU with a generation.
    routes.post("/sdcpp/v1/upscale", [runtime](const httplib::Request& req, httplib::Response& res) {
        try {
            if (req.body.empty()) {
                return error(res, 400, "empty body");
            }
            json body = json::parse(req.body);
            if (!body.is_object()) {
                return error(res, 400, "body must be an object");
            }
            for (const char* key : {"repeats", "tile_size", "output_compression"}) {
                if (body.contains(key) && !(body[key].is_number_integer() && body[key].get<int64_t>() >= std::numeric_limits<int>::min() &&
                                            body[key].get<int64_t>() <= std::numeric_limits<int>::max())) {
                    return error(res, 400, std::string(key) + " must be a 32-bit integer");
                }
            }
            ImgGenJobRequest output_options;
            std::string error_message;
            if (!assign_output_options(output_options, body.value("output_format", std::string("png")), body.value("output_compression", 100), true,
                                       error_message)) {
                return error(res, 400, error_message);
            }
            std::optional<int> tile_size = runtime->default_gen_params->upscale_tile_size;
            if (body.contains("tile_size")) {
                tile_size = body["tile_size"].get<int>();
            }
            if (tile_size && *tile_size < 32) {
                return error(res, 400, "tile_size must be at least 32");
            }
            const int repeats        = std::clamp(body.value("repeats", 1), 1, 4);
            const std::string wanted = body.value("upscaler", std::string());
            const std::string encoded = body.value("image", std::string());
            if (encoded.empty()) {
                return error(res, 400, "image is required");
            }
            SDImageOwner input;
            if (!decode_base64_image(encoded, 3, 0, 0, input) || input.get().data == nullptr) {
                return error(res, 400, "image could not be read");
            }

            refresh_upscaler_cache(*runtime);
            int model_scale = 0;
            std::string model_path, used_name;
            {
                std::lock_guard<std::mutex> lock(*runtime->upscaler_mutex);
                for (const auto& entry : *runtime->upscaler_cache) {
                    if (entry.image_upscale_factor > 0 && (wanted.empty() || entry.name == wanted)) {
                        model_path  = entry.fullpath;
                        used_name   = entry.name;
                        model_scale = entry.image_upscale_factor;
                        break;
                    }
                }
            }
            if (model_path.empty()) {
                return error(res, 400, wanted.empty() ? "no RGB ESRGAN upscaler models are available; start the server with --hires-upscalers-dir"
                                                      : "no compatible image upscaler called " + wanted);
            }
            if (!valid_upscale_dimensions(input.get(), model_scale, repeats)) {
                return error(res, 400, "upscaled dimensions must not exceed 8192 x 8192");
            }

            ContextUse use(*runtime);
            std::lock_guard<std::mutex> ctx_lock(*runtime->sd_ctx_mutex);
            const auto& ctx = *runtime->ctx_params;
            UpscalerCtxPtr upscaler(create_sd_upscaler(model_path.c_str(), ctx.diffusion_conv_direct, ctx.n_threads,
                                                       tile_size, ctx.backend ? ctx.backend->c_str() : nullptr,
                                                       ctx.params_backend ? ctx.params_backend->c_str() : nullptr, ctx.linear_type));
            if (!upscaler) {
                return error(res, 500, "the upscaler model could not be loaded");
            }
            const int factor = sd_upscaler_get_scale(upscaler.get());
            // The model file may have changed since its metadata was cached.
            if (!valid_upscale_dimensions(input.get(), factor, repeats)) {
                return error(res, 400, "upscaled dimensions must not exceed 8192 x 8192");
            }
            sd_result_t* generated = nullptr;
            if (!upscale_sd_image(upscaler.get(), input.get(), &generated, repeats) || !generated) {
                sd_result_free(generated);
                return error(res, 500, "upscale failed");
            }
            const char* info_ptr        = sd_result_get_generation_info(generated, 0);
            const std::string info      = info_ptr ? info_ptr : "";
            SDImageOwner current(take_result_image(generated, 0));
            sd_result_free(generated);

            const std::string& format = output_options.output_format;
            const SDImage result      = current.get();
            auto bytes                = encode_image_to_vector(format == "jpeg"   ? EncodedImageFormat::JPEG
                                                               : format == "webp" ? EncodedImageFormat::WEBP
                                                                                  : EncodedImageFormat::PNG,
                                                               result.data, result.width, result.height, result.channel, info, output_options.output_compression);
            if (bytes.empty()) {
                return error(res, 500, "the result could not be encoded");
            }
            json out;
            out["generation_info"] = info;
            out["upscaler"]        = used_name;
            out["scale"]           = factor;
            out["repeats"]         = repeats;
            out["width"]           = result.width;
            out["height"]          = result.height;
            out["output_format"]   = format;
            out["images"]          = json::array({{{"index", 0}, {"b64_json", base64_encode(bytes)}}});
            res.status             = 200;
            res.set_content(out.dump(), "application/json");
        } catch (const json::exception& e) {
            res.status = 400;
            res.set_content(json({{"error", "invalid request"}, {"message", e.what()}}).dump(), "application/json");
        } catch (const std::exception& e) {
            error(res, 500, std::string("server_error: ") + e.what());
        }
    });

    // Text generation with the text encoder's LLM. Synchronous like /upscale. With "stream" (the default) the
    // reply is Server-Sent Events: "delta" {text} per piece, then "done" {text, finish_reason, seed, usage,
    // timings} or "error" {error}. Closing the connection stops the generation.
    routes.post("/sdcpp/v1/text_gen", [runtime](const httplib::Request& req, httplib::Response& res) {
        try {
            if (!text_generation_available(*runtime)) {
                return error(res, 400, "the loaded model has no text encoder that supports text generation");
            }
            auto request = std::make_shared<TextGenRequest>();
            std::string error_message;
            if (req.body.empty() || !parse_text_gen_request(json::parse(req.body), *request, error_message)) {
                return error(res, 400, req.body.empty() ? "empty body" : error_message);
            }
            if (!request->stream) {
                std::string text, message;
                sd_text_gen_result_t result = {};
                if (!run_text_generation(*runtime, *request, nullptr, nullptr, text, result, message)) {
                    return error(res, 500, message);
                }
                res.status = 200;
                res.set_content(text_gen_done_json(text, result).dump(), "application/json");
                return;
            }
            res.status = 200;
            res.set_header("Cache-Control", "no-cache");
            res.set_chunked_content_provider("text/event-stream", [runtime, request](size_t, httplib::DataSink& sink) {
                // Sent before waiting for a running job, so the client gets the headers at once.
                const std::string waiting = ": waiting for the model\n\n";
                if (!sink.write(waiting.data(), waiting.size())) {
                    return false;
                }
                // Holds the model selection while generating, like the other routes.
                std::shared_lock<std::shared_mutex> model_lock(runtime->models->model_mutex);
                auto on_piece = [](const char* piece, void* data) {
                    return write_sse(*static_cast<httplib::DataSink*>(data), "delta", {{"text", piece}});
                };
                std::string text, message;
                sd_text_gen_result_t result = {};
                if (run_text_generation(*runtime, *request, on_piece, &sink, text, result, message)) {
                    write_sse(sink, "done", text_gen_done_json(text, result));
                } else {
                    write_sse(sink, "error", {{"error", message}});
                }
                sink.done();
                return true;
            });
        } catch (const json::exception& e) {
            res.status = 400;
            res.set_content(json({{"error", "invalid json"}, {"message", e.what()}}).dump(), "application/json");
        } catch (const std::exception& e) {
            error(res, 500, std::string("server_error: ") + e.what());
        }
    });
}
