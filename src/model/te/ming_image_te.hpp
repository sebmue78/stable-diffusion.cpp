#ifndef __SD_MODEL_TE_MING_IMAGE_TE_HPP__
#define __SD_MODEL_TE_MING_IMAGE_TE_HPP__

#include "llm.hpp"

namespace MingImageTE {
    struct MingImageTEConfig {
        LLM::LLMConfig backbone;
        LLM::LLMConfig connector;
        int64_t num_queries   = 256;
        int64_t caption_dim   = 2560;
        int64_t diffusion_dim = 3840;
        // Ming-Image-Layer reads the image it splits through its vision tower (Qwen2.5-VL ViT).
        bool vision = false;
        LLM::LLMVisionConfig vision_config;

        static MingImageTEConfig detect_from_weights(const String2TensorStorage& tensors, const std::string& prefix) {
            MingImageTEConfig config;
            for (const auto& entry : tensors) {
                if (starts_with(entry.first, prefix + ".llm.backbone.") &&
                    contains(entry.first, ".mlp.experts.") && entry.second.type == GGML_TYPE_I8) {
                    throw std::runtime_error("Ming-Image INT8/W4A8 text encoder experts are not supported; use the BF16 text encoder");
                }
            }
            bool vision           = false;
            config.backbone       = LLM::LLMConfig::detect_from_weights(tensors, prefix + ".llm.backbone.", LLM::LLMArch::BAILING_MOE, vision);
            config.connector      = LLM::LLMConfig::detect_from_weights(tensors, prefix + ".connector.", LLM::LLMArch::QWEN2, vision);
            const auto query      = tensors.find(prefix + ".connector.query_tokens_dict.16x16");
            const auto projection = tensors.find(prefix + ".connector.proj_out.weight");
            const auto direct     = tensors.find(prefix + ".connector.proj_directvlm.1.weight");
            if (query == tensors.end() || projection == tensors.end() || direct == tensors.end()) {
                throw std::runtime_error("Ming-Image requires the learned queries, connector and both condition projections");
            }
            config.num_queries   = query->second.ne[1];
            config.caption_dim   = projection->second.ne[1];
            config.diffusion_dim = direct->second.ne[1];
            if (config.num_queries != 256 || config.caption_dim != 2560 || config.diffusion_dim != 3840 ||
                config.backbone.num_layers != 20 || config.backbone.hidden_size != 2048 ||
                config.connector.num_layers != 28 || config.connector.hidden_size != 1536) {
                throw std::runtime_error("unsupported Ming-Image text encoder configuration");
            }
            const std::string vision_prefix = prefix + ".llm.vision.";
            const auto patch                = tensors.find(vision_prefix + "patch_embed.proj.weight");
            const auto mlp                  = tensors.find(vision_prefix + "blocks.0.mlp.gate_proj.weight");
            const auto merger               = tensors.find(vision_prefix + "merger.mlp.2.weight");
            if (patch != tensors.end() && mlp != tensors.end() && merger != tensors.end() &&
                tensors.count(prefix + ".llm.linear_proj.0.weight") && tensors.count(prefix + ".llm.linear_proj.2.weight")) {
                config.vision                        = true;
                config.vision_config.arch            = LLM::LLMVisionArch::QWEN2_5_VL;
                config.vision_config.hidden_size     = mlp->second.ne[0];
                config.vision_config.intermediate_size = mlp->second.ne[1];
                config.vision_config.out_hidden_size = merger->second.ne[1];
                int layers                           = 0;
                while (tensors.count(vision_prefix + "blocks." + std::to_string(layers) + ".norm1.weight"))
                    ++layers;
                config.vision_config.num_layers = layers;
                if (layers != 32 || config.vision_config.hidden_size != 1280) {
                    throw std::runtime_error("unsupported Ming-Image vision tower configuration");
                }
            }
            LOG_VERBOSE("ming_image_te: queries = %" PRId64 ", caption_dim = %" PRId64 ", diffusion_dim = %" PRId64,
                        config.num_queries, config.caption_dim, config.diffusion_dim);
            return config;
        }
    };

    struct ConnectorModel : LLM::TextModel {
        explicit ConnectorModel(const LLM::LLMConfig& config)
            : LLM::TextModel(config, "ming_image.connector") {
            blocks.erase("embed_tokens");
        }
    };

    class MingImageTextModel : public GGMLBlock {
        MingImageTEConfig config;

        void init_params(ggml_context* ctx, const String2TensorStorage& tensors = {}, const std::string prefix = "") override {
            params["connector.query_tokens_dict.16x16"] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, config.backbone.hidden_size, config.num_queries);
        }

    public:
        explicit MingImageTextModel(const MingImageTEConfig& config)
            : config(config) {
            blocks["llm.backbone"]               = std::make_shared<LLM::TextModel>(config.backbone, "ming_image.backbone");
            blocks["connector"]                  = std::make_shared<ConnectorModel>(config.connector);
            blocks["connector.proj_in"]          = std::make_shared<Linear>(config.backbone.hidden_size, config.connector.hidden_size);
            blocks["connector.proj_out"]         = std::make_shared<Linear>(config.connector.hidden_size, config.caption_dim);
            blocks["connector.proj_directvlm.0"] = std::make_shared<RMSNorm>(config.backbone.hidden_size * 3, 1e-5f);
            blocks["connector.proj_directvlm.1"] = std::make_shared<Linear>(config.backbone.hidden_size * 3, config.diffusion_dim);
            if (config.vision) {
                blocks["llm.vision"]        = std::make_shared<LLM::VisionModel>(false, config.vision_config);
                blocks["llm.linear_proj.0"] = std::make_shared<Linear>(config.vision_config.out_hidden_size, config.backbone.hidden_size, true);
                blocks["llm.linear_proj.2"] = std::make_shared<Linear>(config.backbone.hidden_size, config.backbone.hidden_size, true);
            }
        }

        std::shared_ptr<LLM::VisionModel> vision_model() {
            return std::dynamic_pointer_cast<LLM::VisionModel>(blocks["llm.vision"]);
        }

        // Vision features [8192, n] -> the thinker's image embeddings, as the reference
        // `F.normalize(linear_proj(feats), dim=-1)`.
        ggml_tensor* project_image(GGMLRunnerContext* ctx, ggml_tensor* feats) {
            auto x = std::dynamic_pointer_cast<Linear>(blocks["llm.linear_proj.0"])->forward(ctx, feats);
            x      = ggml_gelu_erf(ctx->ggml_ctx, x);
            x      = std::dynamic_pointer_cast<Linear>(blocks["llm.linear_proj.2"])->forward(ctx, x);
            return ggml_l2_norm(ctx->ggml_ctx, x, 1e-12f);
        }

        // `images`: (first token, embeddings [hidden, n]) of each image in the prompt, in order.
        ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* ids, int64_t prompt_length, ggml_tensor* mask, ggml_tensor* image_mask, ggml_tensor* cos, ggml_tensor* sin, ggml_tensor* connector_positions,
                             const std::vector<std::pair<int64_t, ggml_tensor*>>& images = {}) {
            auto gctx                 = ctx->ggml_ctx;
            auto backbone             = std::dynamic_pointer_cast<LLM::TextModel>(blocks["llm.backbone"]);
            auto connector            = std::dynamic_pointer_cast<ConnectorModel>(blocks["connector"]);
            auto embedded             = backbone->embed(ctx, ids);
            const int64_t query_start = prompt_length + 1;
            std::vector<std::pair<int64_t, ggml_tensor*>> spans = images;
            spans.push_back({query_start, params["connector.query_tokens_dict.16x16"]});
            ggml_tensor* x = nullptr;
            int64_t at     = 0;
            auto append    = [&](ggml_tensor* part) { x = x == nullptr ? part : ggml_concat(gctx, x, part, 1); };
            for (const auto& [start, values] : spans) {
                if (start > at)
                    append(ggml_ext_slice(ctx, embedded, 1, at, start));
                append(values);
                at = start + values->ne[1];
            }
            if (at < embedded->ne[1])
                append(ggml_ext_slice(ctx, embedded, 1, at, embedded->ne[1]));
            // HF hidden_states[20] includes final RMSNorm; sd.cpp selects it as num_layers + 1.
            x            = backbone->forward_embeds(ctx, x, nullptr, mask, {5, 12, 21}, {}, nullptr, false, image_mask, cos, sin);
            auto direct  = ggml_ext_slice(ctx, x, 1, 0, prompt_length);
            direct       = std::dynamic_pointer_cast<RMSNorm>(blocks["connector.proj_directvlm.0"])->forward(ctx, direct);
            direct       = std::dynamic_pointer_cast<Linear>(blocks["connector.proj_directvlm.1"])->forward(ctx, direct);
            auto queries = ggml_ext_slice(ctx, x, 0, config.backbone.hidden_size * 2, config.backbone.hidden_size * 3);
            queries      = ggml_ext_slice(ctx, queries, 1, query_start, query_start + config.num_queries);
            queries      = std::dynamic_pointer_cast<Linear>(blocks["connector.proj_in"])->forward(ctx, queries);
            queries      = connector->forward_embeds(ctx, queries, connector_positions, nullptr, {});
            queries      = std::dynamic_pointer_cast<Linear>(blocks["connector.proj_out"])->forward(ctx, queries);
            queries      = ggml_pad(gctx, queries, static_cast<int>(config.diffusion_dim - config.caption_dim), 0, 0, 0);
            return ggml_concat(gctx, queries, direct, 1);
        }
    };

    struct MingImageTextRunner : GGMLRunner {
        MingImageTEConfig config;
        MingImageTextModel model;

        MingImageTextRunner(ggml_backend_t backend, const String2TensorStorage& tensors, const std::string& prefix, std::shared_ptr<RunnerWeightManager> weight_manager = nullptr)
            : GGMLRunner(backend, weight_manager), config(MingImageTEConfig::detect_from_weights(tensors, prefix)), model(config) {
            model.init(params_ctx, tensors, prefix);
        }

        std::string get_desc() override { return "ming_image_text"; }

        void get_param_tensors(std::map<std::string, ggml_tensor*>& tensors, const std::string& prefix) {
            model.get_param_tensors(tensors, prefix);
        }

        void get_param_tensor_ops(std::map<ggml_tensor*, enum ggml_op>& ops) {
            model.get_param_tensor_ops(ops);
        }

        std::vector<int> window_index_vec, window_inverse_index_vec;
        std::vector<float> window_mask_vec, vision_pe_vec;
        std::array<std::vector<int32_t>, 4> pos_embed_idx_data;
        std::array<std::vector<float>, 4> pos_embed_weight_data;

        // The size the vision tower reads an image at: the reference processor's smart resize
        // with min = max = 451584 pixels (28 px blocks).
        static std::pair<int, int> vision_size(int width, int height) {
            const int factor = 28;
            const double px  = 451584.0;
            int h            = std::max(factor, static_cast<int>(std::round(height / static_cast<double>(factor))) * factor);
            int w            = std::max(factor, static_cast<int>(std::round(width / static_cast<double>(factor))) * factor);
            if (static_cast<double>(h) * w > px) {
                const double beta = std::sqrt(static_cast<double>(height) * width / px);
                h                 = std::max(factor, static_cast<int>(std::floor(height / beta / factor)) * factor);
                w                 = std::max(factor, static_cast<int>(std::floor(width / beta / factor)) * factor);
            } else if (static_cast<double>(h) * w < px) {
                const double beta = std::sqrt(px / (static_cast<double>(height) * width));
                h                 = static_cast<int>(std::ceil(height * beta / factor)) * factor;
                w                 = static_cast<int>(std::ceil(width * beta / factor)) * factor;
            }
            return {w, h};
        }

        struct ImageEmbedding {
            sd::Tensor<float> values;  // [hidden, grid_h * grid_w]
            int64_t grid_h = 0, grid_w = 0;
        };

        // `image`: [W, H, >= 3, 1] in 0..1. Returns the image's thinker embeddings on the merged grid.
        ImageEmbedding compute_image(int n_threads, const sd::Tensor<float>& image) {
            if (!config.vision) {
                LOG_ERROR("this Ming-Image text encoder has no vision tower");
                return {};
            }
            auto rgb       = image.shape()[2] > 3 ? sd::ops::slice(image, 2, 0, 3) : image;
            auto [w, h]    = vision_size(static_cast<int>(rgb.shape()[0]), static_cast<int>(rgb.shape()[1]));
            auto pixels    = sd::ops::interpolate(rgb, std::vector<int64_t>{w, h, 3, 1});
            const float means[] = {0.48145466f, 0.4578275f, 0.40821073f};
            const float stds[]  = {0.26862954f, 0.26130258f, 0.27577711f};
            for (int c = 0; c < 3; ++c)
                for (int64_t i = 0; i < int64_t(w) * h; ++i) {
                    float& v = pixels[i + int64_t(c) * w * h];
                    v        = (std::clamp(v, 0.f, 1.f) - means[c]) / stds[c];
                }
            auto graph = [&]() {
                auto gf    = new_graph_custom(LLM::LLM_GRAPH_SIZE);
                auto input = make_input(pixels);
                auto ctx   = get_context();
                auto feats = LLM::LLMRunner::encode_image_common(this, &ctx, input, config.vision_config, model.vision_model(),
                                                                 window_index_vec, window_inverse_index_vec, window_mask_vec,
                                                                 vision_pe_vec, pos_embed_idx_data, pos_embed_weight_data);
                ggml_build_forward_expand(gf, model.project_image(&ctx, feats));
                return gf;
            };
            ImageEmbedding result;
            result.values = take_or_empty(GGMLRunner::compute(graph, n_threads));
            result.grid_h = h / 28;
            result.grid_w = w / 28;
            return result;
        }

        // `tokens` holds the prompt with each image's placeholder already expanded to its tokens;
        // `images` gives each image's first token and embeddings.
        sd::Tensor<float> compute(int n_threads, const std::vector<int>& tokens, const std::vector<std::pair<int64_t, const ImageEmbedding*>>& images = {}) {
            const int64_t prompt_length = tokens.size();
            const int64_t query_start   = prompt_length + 1;
            const int64_t total         = prompt_length + config.num_queries + 2;
            std::vector<int32_t> ids(tokens.begin(), tokens.end());
            ids.push_back(157158);
            ids.insert(ids.end(), config.num_queries, 157157);
            ids.push_back(157159);
            auto input = sd::Tensor<int32_t>({total}, std::move(ids));
            sd::Tensor<float> attention_mask({total, total});
            sd::Tensor<float> image_mask({1, total});
            sd::Tensor<float> cos({32, 1, total}), sin({32, 1, total});
            std::vector<int32_t> positions(config.num_queries);
            std::iota(positions.begin(), positions.end(), 0);
            auto connector_positions = sd::Tensor<int32_t>({config.num_queries}, std::move(positions));
            // video_rope as in the reference: each image (and the 16x16 query bank, a 1 x 256 grid)
            // takes one text position, its tokens spread over (h, w) around it.
            struct Block {
                int64_t start, gh, gw;
            };
            std::vector<Block> blocks;
            for (const auto& [start, image] : images)
                blocks.push_back({start, image->grid_h, image->grid_w});
            blocks.push_back({query_start, 1, config.num_queries});
            std::vector<double> t(total), hh(total), ww(total);
            for (int64_t i = 0; i < total; ++i)
                t[i] = static_cast<double>(i);
            for (const auto& b : blocks)
                for (int64_t i = b.start + b.gh * b.gw; i < total; ++i)
                    t[i] -= static_cast<double>(b.gh * b.gw - 1);
            hh = t;
            ww = t;
            int64_t shift = 0;
            for (const auto& b : blocks) {
                for (int64_t k = 0; k < b.gh * b.gw; ++k) {
                    const int64_t i = b.start + k;
                    const double at = static_cast<double>(b.start - shift);
                    t[i]            = at;
                    hh[i]           = at + static_cast<double>(k / b.gw - (b.gh - 1) / 2);
                    ww[i]           = at + static_cast<double>(k % b.gw - (b.gw - 1) / 2);
                    image_mask[i]   = 1.f;
                }
                shift += b.gh * b.gw - 1;
            }
            for (int64_t token = 0; token < total; ++token) {
                for (int64_t key = 0; key < total; ++key) {
                    attention_mask[key + token * total] = key > token ? -INFINITY : 0.f;
                }
                for (int j = 0; j < 32; ++j) {
                    const double position = j < 24 ? (j % 2 ? ww[token] : hh[token]) : t[token];
                    const float frequency = 1.f / std::pow(600000.f, static_cast<float>(2 * j) / 64.f);
                    const float angle     = static_cast<float>(position) * frequency;
                    cos[token * 32 + j]   = std::cos(angle);
                    sin[token * 32 + j]   = std::sin(angle);
                }
            }
            auto graph = [&]() {
                auto gf  = new_graph_custom(LLM::LLM_GRAPH_SIZE);
                auto ctx = get_context();
                std::vector<std::pair<int64_t, ggml_tensor*>> embeds;
                for (const auto& [start, image] : images)
                    embeds.push_back({start, make_input(image->values)});
                auto out = model.forward(&ctx, make_input(input), prompt_length, make_input(attention_mask),
                                         make_input(image_mask), make_input(cos), make_input(sin), make_input(connector_positions), embeds);
                ggml_build_forward_expand(gf, out);
                return gf;
            };
            return take_or_empty(GGMLRunner::compute(graph, n_threads));
        }
    };
}

#endif  // __SD_MODEL_TE_MING_IMAGE_TE_HPP__
