#ifndef __SD_MODEL_DIFFUSION_MING_IMAGE_HPP__
#define __SD_MODEL_DIFFUSION_MING_IMAGE_HPP__

#include "core/pe_cache.h"
#include "z_image.hpp"

namespace MingImage {
    struct MingImageConfig : ZImage::ZImageConfig {
        bool split_qkv = true;
        // Ming-Image-Layer checkpoints pad with learned tokens that take part in attention
        // ("learned" alignment padding); 0.1 Design drops its zero-masked padding instead.
        bool learned_padding = false;

        static MingImageConfig detect_from_weights(const String2TensorStorage& tensors, const std::string& prefix) {
            MingImageConfig config;
            static_cast<ZImage::ZImageConfig&>(config) = ZImage::ZImageConfig::detect_from_weights(tensors, prefix);
            config.split_qkv                           = tensors.count(prefix + ".layers.0.attention.qkv.weight") == 0;
            config.learned_padding                     = tensors.count(prefix + ".x_pad_token") > 0 && tensors.count(prefix + ".cap_pad_token") > 0;
            return config;
        }
    };

    class MingImageModel : public GGMLBlock {
        MingImageConfig config;

    public:
        explicit MingImageModel(const MingImageConfig& config)
            : config(config) {
            blocks["x_embedder"]     = std::make_shared<Linear>(config.patch_size * config.patch_size * config.in_channels, config.hidden_size);
            blocks["t_embedder"]     = std::make_shared<TimestepEmbedder>(1024, 256, std::min<int64_t>(config.hidden_size, 256));
            blocks["cap_embedder.0"] = std::make_shared<RMSNorm>(config.cap_feat_dim, config.norm_eps);
            blocks["cap_embedder.1"] = std::make_shared<Linear>(config.cap_feat_dim, config.hidden_size);
            auto add_blocks          = [&](const std::string& prefix, int64_t count, bool modulation) {
                for (int64_t i = 0; i < count; ++i) {
                    blocks[prefix + std::to_string(i)] = std::make_shared<ZImage::JointTransformerBlock>(
                        static_cast<int>(i), config.hidden_size, config.head_dim, config.num_heads,
                        config.num_kv_heads, config.multiple_of, config.ffn_dim_multiplier,
                        config.norm_eps, config.qk_norm, modulation, true, config.split_qkv, 1e-5f);
                }
            };
            add_blocks("noise_refiner.", config.num_refiner_layers, true);
            add_blocks("context_refiner.", config.num_refiner_layers, false);
            add_blocks("layers.", config.num_layers, true);
            blocks["final_layer"] = std::make_shared<ZImage::FinalLayer>(config.hidden_size, config.patch_size, config.out_channels);
        }

        void init_params(ggml_context* ctx, const String2TensorStorage& tensors = {}, const std::string prefix = "") override {
            if (config.learned_padding) {
                params["cap_pad_token"] = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, config.hidden_size);
                params["x_pad_token"]   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, config.hidden_size);
            }
        }

        static int64_t pad_len(int64_t n) {
            return Rope::bound_mod(static_cast<int>(n), ZImage::SEQ_MULTI_OF);
        }

        // Tokens of the image stream: `frames` target frames of x ([W, H, frames, C]), then each
        // clean reference frame (Ming-Image-Layer: the image being split), as in the reference
        // `patchify_and_embed`, which concatenates them on the frame axis.
        ggml_tensor* embed_images(GGMLRunnerContext* ctx, ggml_tensor* x, int64_t frames, const std::vector<ggml_tensor*>& refs) {
            auto gctx     = ctx->ggml_ctx;
            auto embedder = std::dynamic_pointer_cast<Linear>(blocks["x_embedder"]);
            ggml_tensor* img;
            if (frames > 1) {
                img = DiT::patchify_3d(ctx, DiT::pad_to_patch_size(ctx, x, config.patch_size, config.patch_size), 1, config.patch_size, config.patch_size, 1, false);
            } else {
                img = DiT::pad_and_patchify(ctx, x, config.patch_size, config.patch_size, false);
            }
            img = embedder->forward(ctx, img);
            for (auto ref : refs) {
                auto r = DiT::pad_and_patchify(ctx, ref, config.patch_size, config.patch_size, false);
                img    = ggml_concat(gctx, img, embedder->forward(ctx, r), 1);
            }
            return img;
        }

        // x: [W, H, C] (one frame) or [W, H, frames, C] (Ming-Image-Layer: composite + layers).
        // Returns the denoiser output for the target frames only, in x's layout.
        ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x, int64_t frames, const std::vector<ggml_tensor*>& refs,
                             ggml_tensor* timestep, ggml_tensor* context, ggml_tensor* direct, ggml_tensor* pe) {
            auto gctx           = ctx->ggml_ctx;
            const int64_t width = x->ne[0], height = x->ne[1];
            const int64_t h_len = (height + config.patch_size - 1) / config.patch_size;
            const int64_t w_len = (width + config.patch_size - 1) / config.patch_size;
            auto img            = embed_images(ctx, x, frames, refs);
            auto txt            = std::dynamic_pointer_cast<RMSNorm>(blocks["cap_embedder.0"])->forward(ctx, context);
            txt                 = std::dynamic_pointer_cast<Linear>(blocks["cap_embedder.1"])->forward(ctx, txt);
            txt                 = ggml_concat(gctx, txt, direct, 1);
            if (config.learned_padding) {
                const int64_t txt_pad = pad_len(txt->ne[1]), img_pad = pad_len(img->ne[1]);
                if (txt_pad > 0)
                    txt = ggml_concat(gctx, txt, ggml_repeat_4d(gctx, params["cap_pad_token"], config.hidden_size, txt_pad, 1, 1), 1);
                if (img_pad > 0)
                    img = ggml_concat(gctx, img, ggml_repeat_4d(gctx, params["x_pad_token"], config.hidden_size, img_pad, 1, 1), 1);
            }
            auto t              = std::dynamic_pointer_cast<TimestepEmbedder>(blocks["t_embedder"])->forward(ctx, timestep);
            const int64_t n_txt = txt->ne[1], n_img = img->ne[1];
            auto txt_pe         = ggml_ext_slice(ctx, pe, 3, 0, n_txt);
            auto img_pe         = ggml_ext_slice(ctx, pe, 3, n_txt, n_txt + n_img);
            for (int64_t i = 0; i < config.num_refiner_layers; ++i) {
                txt = std::dynamic_pointer_cast<ZImage::JointTransformerBlock>(blocks["context_refiner." + std::to_string(i)])->forward(ctx, txt, txt_pe);
                sd::ggml_graph_cut::mark_graph_cut(txt, "ming_image.context_refiner." + std::to_string(i), "txt");
            }
            for (int64_t i = 0; i < config.num_refiner_layers; ++i) {
                img = std::dynamic_pointer_cast<ZImage::JointTransformerBlock>(blocks["noise_refiner." + std::to_string(i)])->forward(ctx, img, img_pe, nullptr, t);
                sd::ggml_graph_cut::mark_graph_cut(img, "ming_image.noise_refiner." + std::to_string(i), "img");
            }
            auto combined = ggml_concat(gctx, txt, img, 1);
            for (int64_t i = 0; i < config.num_layers; ++i) {
                combined = std::dynamic_pointer_cast<ZImage::JointTransformerBlock>(blocks["layers." + std::to_string(i)])->forward(ctx, combined, pe, nullptr, t);
                sd::ggml_graph_cut::mark_graph_cut(combined, "ming_image.layers." + std::to_string(i), "combined");
            }
            const int64_t n_target = frames * h_len * w_len;
            img                    = ggml_ext_slice(ctx, combined, 1, n_txt, n_txt + n_target);
            img                    = std::dynamic_pointer_cast<ZImage::FinalLayer>(blocks["final_layer"])->forward(ctx, img, t);
            if (frames > 1) {
                img = DiT::unpatchify_3d(ctx, img, frames, h_len, w_len, 1, config.patch_size, config.patch_size, false);
                img = ggml_ext_slice(ctx, img, 1, 0, height);
                img = ggml_ext_slice(ctx, img, 0, 0, width);
            } else {
                img = DiT::unpatchify_and_crop(ctx, img, height, width, config.patch_size, config.patch_size, false);
            }
            return ggml_scale(gctx, img, -1.f);
        }
    };

    // Positions as in the reference `patchify_and_embed`: caption tokens (queries, then the direct
    // context) count 1, 2, ... on the first axis; frame f of the image stream (targets, then
    // references) sits at caption length (padded to 32) + 1 + f with its (h, w) grid; image
    // padding is at (0, 0, 0). With zero-masked padding, the padding tokens are left out.
    inline std::vector<std::vector<float>> gen_ming_image_ids(int64_t n_txt, int64_t frames, int64_t h_len, int64_t w_len,
                                                             const std::vector<std::pair<int64_t, int64_t>>& refs, bool learned_padding) {
        const int64_t padded_txt = n_txt + Rope::bound_mod(static_cast<int>(n_txt), ZImage::SEQ_MULTI_OF);
        std::vector<std::vector<float>> ids;
        for (int64_t i = 0; i < (learned_padding ? padded_txt : n_txt); ++i)
            ids.push_back({static_cast<float>(i + 1), 0.f, 0.f});
        const int64_t start = padded_txt + 1;
        int64_t n_img       = 0;
        auto add_frame      = [&](int64_t f, int64_t fh, int64_t fw) {
            for (int64_t y = 0; y < fh; ++y)
                for (int64_t x = 0; x < fw; ++x)
                    ids.push_back({static_cast<float>(start + f), static_cast<float>(y), static_cast<float>(x)});
            n_img += fh * fw;
        };
        for (int64_t f = 0; f < frames; ++f)
            add_frame(f, h_len, w_len);
        for (size_t r = 0; r < refs.size(); ++r)
            add_frame(frames + static_cast<int64_t>(r), refs[r].first, refs[r].second);
        if (learned_padding) {
            for (int64_t i = 0; i < Rope::bound_mod(static_cast<int>(n_img), ZImage::SEQ_MULTI_OF); ++i)
                ids.push_back({0.f, 0.f, 0.f});
        }
        return ids;
    }

    struct MingImageRunner : DiffusionModelRunner {
        sd::PECache pe_cache_;
        MingImageConfig config;
        MingImageModel model;

        MingImageRunner(ggml_backend_t backend, const String2TensorStorage& tensors, const std::string& prefix, std::shared_ptr<RunnerWeightManager> weight_manager = nullptr)
            : DiffusionModelRunner(backend, prefix, weight_manager),
              config(MingImageConfig::detect_from_weights(tensors, prefix)),
              model(config) {
            model.init(params_ctx, tensors, prefix);
        }

        std::string get_desc() override { return "ming_image"; }

        void get_param_tensors(std::map<std::string, ggml_tensor*>& tensors, const std::string& prefix) override {
            model.get_param_tensors(tensors, prefix);
        }

        sd::Tensor<float> compute(int n_threads, const DiffusionParams& inputs) override {
            const auto* extra = diffusion_extra_as<MingImageDiffusionExtra>(inputs);
            if (inputs.context == nullptr || extra->direct_context == nullptr) {
                LOG_ERROR("Ming-Image requires both query and direct text conditions");
                return {};
            }
            const bool has_refs = inputs.ref_latents != nullptr && !inputs.ref_latents->empty();
            if (has_refs && !config.learned_padding) {
                LOG_ERROR("Ming-Image reference-image conditioning needs a Ming-Image-Layer checkpoint");
                return {};
            }
            // A layered latent is [W, H, frames, C(, N = 1)]; a single image [W, H, C(, 1)].
            const int64_t frames = inputs.x->dim() == 5 ? inputs.x->shape()[2] : 1;
            auto graph           = [&]() {
                auto gf      = new_graph_custom(ZImage::Z_IMAGE_GRAPH_SIZE);
                auto x       = make_input(*inputs.x);
                auto t       = make_input(*inputs.timesteps);
                auto context = make_input(*inputs.context);
                auto direct  = make_input(*extra->direct_context);
                GGML_ASSERT(frames > 1 || x->ne[3] == 1);
                std::vector<ggml_tensor*> refs;
                std::vector<std::pair<int64_t, int64_t>> ref_grid;
                if (has_refs) {
                    for (const auto& ref : *inputs.ref_latents) {
                        auto r = make_input(ref);
                        // A reference may arrive with a frame axis of 1: [W, H, 1, C].
                        if (r->ne[2] == 1 && r->ne[3] == config.in_channels)
                            r = ggml_reshape_4d(compute_ctx, r, r->ne[0], r->ne[1], r->ne[3], 1);
                        GGML_ASSERT(r->ne[2] == config.in_channels);
                        refs.push_back(r);
                        ref_grid.push_back({(r->ne[1] + config.patch_size - 1) / config.patch_size, (r->ne[0] + config.patch_size - 1) / config.patch_size});
                    }
                }
                const int64_t n_txt = context->ne[1] + direct->ne[1];
                const int64_t h_len = (x->ne[1] + config.patch_size - 1) / config.patch_size;
                const int64_t w_len = (x->ne[0] + config.patch_size - 1) / config.patch_size;
                sd::PECacheKey pe_key("ming_image.pe");
                pe_key.add_shape(x).add(n_txt).add(frames).add(config.patch_size).add(config.theta).add(config.axes_dim);
                pe_key.add(config.axes_dim_sum).add(circular_x_enabled).add(circular_y_enabled).add(config.learned_padding);
                pe_key.add_shapes(refs);
                auto pe  = make_input(pe_cache_.get_or_create(pe_key, [&]() {
                    Rope::Embedding embedding;
                    embedding.ids    = gen_ming_image_ids(n_txt, frames, h_len, w_len, ref_grid, config.learned_padding);
                    embedding.values = Rope::embed_nd(embedding.ids, 1, static_cast<float>(config.theta), config.axes_dim);
                    const int64_t n  = static_cast<int64_t>(embedding.ids.size());
                    return sd::Tensor<float>({2, 2, config.axes_dim_sum / 2, n}, finish_rope_pe(std::move(embedding)));
                }));
                auto ctx = get_context();
                auto out = model.forward(&ctx, x, frames, refs, t, context, direct, pe);
                ggml_build_forward_expand(gf, out);
                return gf;
            };
            return restore_trailing_singleton_dims(GGMLRunner::compute(graph, n_threads, false), inputs.x->dim());
        }
    };
}

#endif  // __SD_MODEL_DIFFUSION_MING_IMAGE_HPP__
