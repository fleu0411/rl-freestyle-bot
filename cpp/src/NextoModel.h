#pragma once

#include <private/GigaLearnCPP/Util/Models.h>
#include <torch/torch.h>
#include <ATen/autocast_mode.h>
#include <ATen/Context.h>
#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <torch/script.h>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "NextoAction.h"
#include "NextoObs.h"

namespace Freestyle {

struct NextoArchConfig {
    int nEntities = 37;
    int extraBlocks = 0;
    int extraMlpWidth = 0;

    bool operator==(const NextoArchConfig& o) const {
        return nEntities == o.nEntities && extraBlocks == o.extraBlocks && extraMlpWidth == o.extraMlpWidth;
    }
    bool operator!=(const NextoArchConfig& o) const { return !(*this == o); }
};

inline int ParseJsonIntField(const std::string& json, const std::string& key, int defaultVal) {
    std::string pat = "\"" + key + "\"";
    size_t pos = json.find(pat);
    if (pos == std::string::npos) return defaultVal;
    pos = json.find(':', pos + pat.size());
    if (pos == std::string::npos) return defaultVal;
    pos++;
    while (pos < json.size() && std::isspace((unsigned char)json[pos])) pos++;
    if (pos >= json.size()) return defaultVal;
    try {
        return std::stoi(json.substr(pos));
    } catch (...) {
        return defaultVal;
    }
}

inline NextoArchConfig ReadNextoMeta(const std::filesystem::path& folder, NextoArchConfig defaults = {}) {
    NextoArchConfig cfg = defaults;
    std::filesystem::path metaPath = folder / "NEXTO_META.json";
    if (!std::filesystem::exists(metaPath)) {
        return cfg;
    }
    std::ifstream in(metaPath);
    if (!in) return cfg;
    std::stringstream ss;
    ss << in.rdbuf();
    std::string text = ss.str();
    cfg.nEntities = ParseJsonIntField(text, "n_entities", defaults.nEntities);
    cfg.extraBlocks = ParseJsonIntField(text, "extra_blocks", 0);
    cfg.extraMlpWidth = ParseJsonIntField(text, "extra_mlp_width", 0);
    return cfg;
}

// Native libtorch C++ implementation of Nexto's EARLPerceiver block (embed_dim=128, num_heads=4, ff=512).
// Pre-norm residual structure:
//   x = q_in + out_proj(SDPA(norm1(q_in), norm2(kv_in)))
//   out = x + linear2(relu(linear1(norm3(x))))
// When out_proj and linear2 are zero-initialized (with normal init on in_proj_weight and linear1),
// the block is an exact mathematical identity at step 0 while preserving non-zero, symmetry-broken gradients.
struct NextoEARLBlockImpl : torch::nn::Module {
    static constexpr int EMBED_DIM = 128;
    static constexpr int NUM_HEADS = 4;
    static constexpr int HEAD_DIM = EMBED_DIM / NUM_HEADS; // 32
    static constexpr int FF_DIM = 512;

    torch::Tensor in_proj_weight;
    torch::Tensor in_proj_bias;
    torch::nn::Linear out_proj{nullptr};
    torch::nn::Linear linear1{nullptr};
    torch::nn::Linear linear2{nullptr};
    torch::nn::LayerNorm norm1{nullptr};
    torch::nn::LayerNorm norm2{nullptr};
    torch::nn::LayerNorm norm3{nullptr};

    NextoEARLBlockImpl() {
        in_proj_weight = register_parameter("attention_in_proj_weight", torch::empty({3 * EMBED_DIM, EMBED_DIM}));
        in_proj_bias = register_parameter("attention_in_proj_bias", torch::zeros({3 * EMBED_DIM}));
        torch::nn::init::xavier_uniform_(in_proj_weight);
        out_proj = register_module("attention_out_proj", torch::nn::Linear(EMBED_DIM, EMBED_DIM));
        linear1 = register_module("linear1", torch::nn::Linear(EMBED_DIM, FF_DIM));
        linear2 = register_module("linear2", torch::nn::Linear(FF_DIM, EMBED_DIM));
        norm1 = register_module("norm1", torch::nn::LayerNorm(torch::nn::LayerNormOptions({EMBED_DIM})));
        norm2 = register_module("norm2", torch::nn::LayerNorm(torch::nn::LayerNormOptions({EMBED_DIM})));
        norm3 = register_module("norm3", torch::nn::LayerNorm(torch::nn::LayerNormOptions({EMBED_DIM})));
    }

    // Zero-init only output projections so block(q_in, kv_in, mask) == q_in exactly at step 0,
    // while in_proj_weight and linear1 keep normal init so gradients flow cleanly on step 1.
    void InitIdentity() {
        torch::NoGradGuard ng;
        torch::nn::init::xavier_uniform_(in_proj_weight);
        in_proj_bias.zero_();
        out_proj->weight.zero_();
        out_proj->bias.zero_();
        torch::nn::init::kaiming_uniform_(linear1->weight, std::sqrt(5.0));
        {
            double bound = 1.0 / std::sqrt((double)EMBED_DIM);
            torch::nn::init::uniform_(linear1->bias, -bound, bound);
        }
        linear2->weight.zero_();
        linear2->bias.zero_();
        norm1->weight.fill_(1.0f);
        norm1->bias.zero_();
        norm2->weight.fill_(1.0f);
        norm2->bias.zero_();
        norm3->weight.fill_(1.0f);
        norm3->bias.zero_();
    }

    // q_in: [B, 1, 128], kv_in: [B, S, 128], key_padding_mask: [B, S] (0.0 for valid, -1e9 for padded)
    torch::Tensor forward(torch::Tensor q_in, torch::Tensor kv_in, torch::Tensor key_padding_mask, torch::Tensor prepared_mask = {}) {
        auto qn = norm1->forward(q_in);   // [B, 1, 128]
        auto kvn = norm2->forward(kv_in); // [B, S, 128]

        const int64_t B = qn.size(0);
        const int64_t T = qn.size(1); // 1
        const int64_t S = kvn.size(1);

        // Fused KV projection + zero-copy [B, H, L, D] layout + fused SDPA
        auto q = torch::nn::functional::linear(qn, in_proj_weight.narrow(0, 0, EMBED_DIM), in_proj_bias.narrow(0, 0, EMBED_DIM));
        auto kv = torch::nn::functional::linear(kvn, in_proj_weight.narrow(0, EMBED_DIM, 2 * EMBED_DIM), in_proj_bias.narrow(0, EMBED_DIM, 2 * EMBED_DIM));
        auto kv_chunks = kv.chunk(2, -1);

        q = q.view({B, T, NUM_HEADS, HEAD_DIM}).transpose(1, 2);
        auto k = kv_chunks[0].view({B, S, NUM_HEADS, HEAD_DIM}).transpose(1, 2);
        auto v = kv_chunks[1].view({B, S, NUM_HEADS, HEAD_DIM}).transpose(1, 2);

        // Chunk along batch dim at 32768 to stay safely below CUDA gridDim.y/z max (65535)
        constexpr int64_t SDPA_MAX_B = 32768;
        torch::Tensor attn_out;
        if (B <= SDPA_MAX_B) {
            if (prepared_mask.defined()) {
                attn_out = at::scaled_dot_product_attention(q, k, v, prepared_mask);
            } else if (key_padding_mask.defined()) {
                auto mask4d = key_padding_mask.view({B, 1, 1, S}).to(q.scalar_type());
                attn_out = at::scaled_dot_product_attention(q, k, v, mask4d);
            } else {
                attn_out = at::scaled_dot_product_attention(q, k, v);
            }
        } else {
            std::vector<torch::Tensor> parts;
            parts.reserve((B + SDPA_MAX_B - 1) / SDPA_MAX_B);
            for (int64_t off = 0; off < B; off += SDPA_MAX_B) {
                int64_t len = std::min(SDPA_MAX_B, B - off);
                auto qc = q.narrow(0, off, len);
                auto kc = k.narrow(0, off, len);
                auto vc = v.narrow(0, off, len);
                if (prepared_mask.defined()) {
                    parts.push_back(at::scaled_dot_product_attention(qc, kc, vc, prepared_mask.narrow(0, off, len)));
                } else if (key_padding_mask.defined()) {
                    auto mc = key_padding_mask.narrow(0, off, len).view({len, 1, 1, S}).to(q.scalar_type());
                    parts.push_back(at::scaled_dot_product_attention(qc, kc, vc, mc));
                } else {
                    parts.push_back(at::scaled_dot_product_attention(qc, kc, vc));
                }
            }
            attn_out = torch::cat(parts, 0);
        }
        attn_out = attn_out.transpose(1, 2).reshape({B, T, EMBED_DIM}); // [B, T, E]
        attn_out = out_proj->forward(attn_out);

        auto x = q_in + attn_out;
        auto ff = linear2->forward(torch::relu(linear1->forward(norm3->forward(x))));
        return x + ff;
    }
};
TORCH_MODULE(NextoEARLBlock);

// Native libtorch C++ implementation of the Nexto policy network (444,032 base params)
// with optional grow-in-place extra EARL blocks (+198,528 params each) and/or
// extra residual MLP head (LayerNorm(128)->Linear(128,W)->ReLU->Linear(W,128)).
struct NextoNetImpl : torch::nn::Module {
    torch::nn::Linear q_lin0{nullptr}, q_lin2{nullptr};
    torch::nn::Linear kv_lin0{nullptr}, kv_lin2{nullptr};
    NextoEARLBlock block0{nullptr}, block1{nullptr};
    torch::nn::Linear out_net0{nullptr}, out_net2{nullptr}, out_net4{nullptr};
    torch::nn::Linear emb_convertor{nullptr};
    torch::Tensor actions_table; // [90, 8] buffer

    // Optional grow-in-place extensions (registered AFTER base modules to preserve tensor order 0..44)
    std::vector<NextoEARLBlock> extra_blocks;
    torch::nn::LayerNorm extra_mlp_norm{nullptr};
    torch::nn::Linear extra_mlp_lin1{nullptr};
    torch::nn::Linear extra_mlp_lin2{nullptr};

    int nEntities;
    int extraBlocks;
    int extraMlpWidth;

    explicit NextoNetImpl(int nEntities_ = 37, int extraBlocks_ = 0, int extraMlpWidth_ = 0)
        : nEntities(nEntities_), extraBlocks(std::max(0, extraBlocks_)), extraMlpWidth(std::max(0, extraMlpWidth_)) {
        q_lin0 = register_module("q_lin0", torch::nn::Linear(32, 128));
        q_lin2 = register_module("q_lin2", torch::nn::Linear(128, 128));
        kv_lin0 = register_module("kv_lin0", torch::nn::Linear(24, 128));
        kv_lin2 = register_module("kv_lin2", torch::nn::Linear(128, 128));
        block0 = register_module("block0", NextoEARLBlock());
        block1 = register_module("block1", NextoEARLBlock());
        out_net0 = register_module("out_net0", torch::nn::Linear(8, 32));
        out_net2 = register_module("out_net2", torch::nn::Linear(32, 32));
        out_net4 = register_module("out_net4", torch::nn::Linear(32, 32));
        emb_convertor = register_module("emb_convertor", torch::nn::Linear(128, 32));

        NextoAction parser;
        auto tbl = torch::zeros({(int64_t)parser.actions.size(), 8}, torch::kFloat32);
        auto acc = tbl.accessor<float, 2>();
        for (int64_t i = 0; i < (int64_t)parser.actions.size(); ++i) {
            for (int64_t j = 0; j < 8; ++j) {
                acc[i][j] = parser.actions[i][j];
            }
        }
        actions_table = register_buffer("actions_table", tbl);

        extra_blocks.reserve(extraBlocks);
        for (int i = 0; i < extraBlocks; ++i) {
            auto blk = register_module("extra_block_" + std::to_string(i), NextoEARLBlock());
            blk->InitIdentity();
            extra_blocks.push_back(blk);
        }

        if (extraMlpWidth > 0) {
            extra_mlp_norm = register_module("extra_mlp_norm", torch::nn::LayerNorm(torch::nn::LayerNormOptions({NextoEARLBlockImpl::EMBED_DIM})));
            extra_mlp_lin1 = register_module("extra_mlp_lin1", torch::nn::Linear(NextoEARLBlockImpl::EMBED_DIM, extraMlpWidth));
            extra_mlp_lin2 = register_module("extra_mlp_lin2", torch::nn::Linear(extraMlpWidth, NextoEARLBlockImpl::EMBED_DIM));
            InitExtraMlpIdentity();
        }
    }

    void InitExtraMlpIdentity() {
        if (extraMlpWidth <= 0) return;
        torch::NoGradGuard ng;
        extra_mlp_norm->weight.fill_(1.0f);
        extra_mlp_norm->bias.zero_();
        torch::nn::init::kaiming_uniform_(extra_mlp_lin1->weight, std::sqrt(5.0));
        {
            double bound = 1.0 / std::sqrt((double)NextoEARLBlockImpl::EMBED_DIM);
            torch::nn::init::uniform_(extra_mlp_lin1->bias, -bound, bound);
        }
        extra_mlp_lin2->weight.zero_();
        extra_mlp_lin2->bias.zero_();
    }

    void InitExtraIdentity() {
        for (auto& blk : extra_blocks) {
            blk->InitIdentity();
        }
        InitExtraMlpIdentity();
    }

    int64_t CountParams() const {
        int64_t total = 0;
        for (const auto& p : this->parameters()) {
            total += p.numel();
        }
        return total;
    }

    // flatObs: [B, 32 + nEntities*24 + nEntities] -> logits [B, 90]
    torch::Tensor forward(torch::Tensor flatObs) {
        const int64_t B = flatObs.size(0);
        auto q = flatObs.narrow(1, 0, NextoObsBuilder::Q_DIM).unsqueeze(1); // [B, 1, 32]
        auto kv = flatObs.narrow(1, NextoObsBuilder::Q_DIM, nEntities * NextoObsBuilder::KV_DIM)
                         .view({B, nEntities, NextoObsBuilder::KV_DIM});    // [B, S, 24]
        auto mask = flatObs.narrow(1, NextoObsBuilder::Q_DIM + nEntities * NextoObsBuilder::KV_DIM, nEntities); // [B, S]

        auto q_emb = torch::relu(q_lin2->forward(torch::relu(q_lin0->forward(q))));
        auto kv_emb = torch::relu(kv_lin2->forward(torch::relu(kv_lin0->forward(kv))));

        torch::Tensor preparedMask;
        if (mask.defined())
            preparedMask = mask.view({B, 1, 1, nEntities}).to(q_emb.scalar_type());
        auto x = block0->forward(q_emb, kv_emb, mask, preparedMask);
        x = block1->forward(x, kv_emb, mask, preparedMask);
        for (auto& blk : extra_blocks) {
            x = blk->forward(x, kv_emb, mask, preparedMask);
        }
        x = torch::relu(x); // [B, 1, 128]
        if (extraMlpWidth > 0) {
            auto mlp = extra_mlp_lin2->forward(torch::relu(extra_mlp_lin1->forward(extra_mlp_norm->forward(x))));
            x = x + mlp;
        }

        auto player_emb = emb_convertor->forward(x).squeeze(1); // [B, 32]
        auto act_emb = torch::relu(out_net4->forward(torch::relu(out_net2->forward(torch::relu(out_net0->forward(actions_table)))))); // [90, 32]
        return torch::matmul(player_emb, act_emb.transpose(0, 1)); // [B, 90]
    }

    // Copy weights from a smaller (or equal) NextoNet while keeping new blocks/width at exact identity init.
    void CopyFromSmaller(const std::shared_ptr<NextoNetImpl>& src) {
        torch::NoGradGuard ng;
        auto copyLin = [](torch::nn::Linear& dst, const torch::nn::Linear& s) {
            dst->weight.copy_(s->weight.to(dst->weight.device(), dst->weight.scalar_type()));
            dst->bias.copy_(s->bias.to(dst->bias.device(), dst->bias.scalar_type()));
        };
        auto copyLn = [](torch::nn::LayerNorm& dst, const torch::nn::LayerNorm& s) {
            dst->weight.copy_(s->weight.to(dst->weight.device(), dst->weight.scalar_type()));
            dst->bias.copy_(s->bias.to(dst->bias.device(), dst->bias.scalar_type()));
        };
        auto copyBlock = [&](NextoEARLBlock& dst, const NextoEARLBlock& s) {
            dst->in_proj_weight.copy_(s->in_proj_weight.to(dst->in_proj_weight.device(), dst->in_proj_weight.scalar_type()));
            dst->in_proj_bias.copy_(s->in_proj_bias.to(dst->in_proj_bias.device(), dst->in_proj_bias.scalar_type()));
            copyLin(dst->out_proj, s->out_proj);
            copyLin(dst->linear1, s->linear1);
            copyLin(dst->linear2, s->linear2);
            copyLn(dst->norm1, s->norm1);
            copyLn(dst->norm2, s->norm2);
            copyLn(dst->norm3, s->norm3);
        };

        copyLin(q_lin0, src->q_lin0);
        copyLin(q_lin2, src->q_lin2);
        copyLin(kv_lin0, src->kv_lin0);
        copyLin(kv_lin2, src->kv_lin2);
        copyBlock(block0, src->block0);
        copyBlock(block1, src->block1);
        copyLin(out_net0, src->out_net0);
        copyLin(out_net2, src->out_net2);
        copyLin(out_net4, src->out_net4);
        copyLin(emb_convertor, src->emb_convertor);
        actions_table.copy_(src->actions_table.to(actions_table.device(), actions_table.scalar_type()));

        int sharedExtra = std::min((int)src->extra_blocks.size(), (int)extra_blocks.size());
        for (int i = 0; i < sharedExtra; ++i) {
            copyBlock(extra_blocks[i], src->extra_blocks[i]);
        }
        for (int i = sharedExtra; i < (int)extra_blocks.size(); ++i) {
            extra_blocks[i]->InitIdentity();
        }

        if (extraMlpWidth > 0) {
            if (src->extraMlpWidth == extraMlpWidth) {
                copyLn(extra_mlp_norm, src->extra_mlp_norm);
                copyLin(extra_mlp_lin1, src->extra_mlp_lin1);
                copyLin(extra_mlp_lin2, src->extra_mlp_lin2);
            } else if (src->extraMlpWidth == 0) {
                InitExtraMlpIdentity();
            } else if (src->extraMlpWidth < extraMlpWidth) {
                int sw = src->extraMlpWidth;
                copyLn(extra_mlp_norm, src->extra_mlp_norm);
                extra_mlp_lin1->weight.narrow(0, 0, sw).copy_(
                    src->extra_mlp_lin1->weight.to(extra_mlp_lin1->weight.device(), extra_mlp_lin1->weight.scalar_type()));
                extra_mlp_lin1->bias.narrow(0, 0, sw).copy_(
                    src->extra_mlp_lin1->bias.to(extra_mlp_lin1->bias.device(), extra_mlp_lin1->bias.scalar_type()));
                extra_mlp_lin2->weight.zero_();
                extra_mlp_lin2->weight.narrow(1, 0, sw).copy_(
                    src->extra_mlp_lin2->weight.to(extra_mlp_lin2->weight.device(), extra_mlp_lin2->weight.scalar_type()));
                extra_mlp_lin2->bias.copy_(
                    src->extra_mlp_lin2->bias.to(extra_mlp_lin2->bias.device(), extra_mlp_lin2->bias.scalar_type()));
            }
        }
    }

    // Load exact pretrained weights from Rolv-Arild/Necto's TorchScript nexto-model.pt
    // (identity-initializing any extra blocks/MLP) and verify numerical output parity (< 1e-4 max abs diff).
    float LoadFromTorchScript(const std::filesystem::path& ptPath) {
        if (!std::filesystem::exists(ptPath)) {
            throw std::runtime_error("Nexto weights file not found: " + ptPath.string());
        }
        auto jitMod = torch::jit::load(ptPath.string(), torch::kCPU);
        std::unordered_map<std::string, torch::Tensor> src;
        for (const auto& p : jitMod.named_parameters()) {
            src[p.name] = p.value.detach().clone().to(torch::kCPU);
        }

        auto copyParam = [&](torch::Tensor& dst, const std::string& key) {
            auto it = src.find(key);
            if (it == src.end()) {
                throw std::runtime_error("Missing Nexto parameter in TorchScript file: " + key);
            }
            if (dst.sizes() != it->second.sizes()) {
                throw std::runtime_error("Shape mismatch for Nexto parameter: " + key);
            }
            torch::NoGradGuard ng;
            dst.copy_(it->second.to(dst.device(), dst.scalar_type()));
        };

        copyParam(q_lin0->weight, "net.earl.query_preprocess.0.weight");
        copyParam(q_lin0->bias, "net.earl.query_preprocess.0.bias");
        copyParam(q_lin2->weight, "net.earl.query_preprocess.2.weight");
        copyParam(q_lin2->bias, "net.earl.query_preprocess.2.bias");

        copyParam(kv_lin0->weight, "net.earl.key_value_preprocess.0.weight");
        copyParam(kv_lin0->bias, "net.earl.key_value_preprocess.0.bias");
        copyParam(kv_lin2->weight, "net.earl.key_value_preprocess.2.weight");
        copyParam(kv_lin2->bias, "net.earl.key_value_preprocess.2.bias");

        auto loadBlock = [&](NextoEARLBlock& blk, const std::string& prefix) {
            copyParam(blk->in_proj_weight, prefix + ".attention.in_proj_weight");
            copyParam(blk->in_proj_bias, prefix + ".attention.in_proj_bias");
            copyParam(blk->out_proj->weight, prefix + ".attention.out_proj.weight");
            copyParam(blk->out_proj->bias, prefix + ".attention.out_proj.bias");
            copyParam(blk->linear1->weight, prefix + ".linear1.weight");
            copyParam(blk->linear1->bias, prefix + ".linear1.bias");
            copyParam(blk->linear2->weight, prefix + ".linear2.weight");
            copyParam(blk->linear2->bias, prefix + ".linear2.bias");
            copyParam(blk->norm1->weight, prefix + ".norm1.weight");
            copyParam(blk->norm1->bias, prefix + ".norm1.bias");
            copyParam(blk->norm2->weight, prefix + ".norm2.weight");
            copyParam(blk->norm2->bias, prefix + ".norm2.bias");
            copyParam(blk->norm3->weight, prefix + ".norm3.weight");
            copyParam(blk->norm3->bias, prefix + ".norm3.bias");
        };

        loadBlock(block0, "net.earl.blocks.0");
        loadBlock(block1, "net.earl.blocks.1");

        copyParam(out_net0->weight, "net.output.net.0.weight");
        copyParam(out_net0->bias, "net.output.net.0.bias");
        copyParam(out_net2->weight, "net.output.net.2.weight");
        copyParam(out_net2->bias, "net.output.net.2.bias");
        copyParam(out_net4->weight, "net.output.net.4.weight");
        copyParam(out_net4->bias, "net.output.net.4.bias");
        copyParam(emb_convertor->weight, "net.output.emb_convertor.weight");
        copyParam(emb_convertor->bias, "net.output.emb_convertor.bias");

        InitExtraIdentity();

        // Self-check parity on CPU with random inputs
        torch::NoGradGuard ng;
        auto origDevice = q_lin0->weight.device();
        this->to(torch::kCPU);
        auto q_test = torch::randn({4, 1, NextoObsBuilder::Q_DIM});
        auto kv_test = torch::randn({4, nEntities, NextoObsBuilder::KV_DIM});
        auto m_test = torch::zeros({4, nEntities});
        auto tup = c10::ivalue::Tuple::create({q_test, kv_test, m_test});
        auto jitOut = jitMod.forward({tup}).toTuple()->elements()[0].toTensor();

        auto flatTest = torch::cat({q_test.squeeze(1), kv_test.view({4, -1}), m_test}, 1);
        auto nativeOut = this->forward(flatTest);
        float maxDiff = (jitOut - nativeOut).abs().max().item<float>();
        this->to(origDevice);

        if (maxDiff > 1e-4f) {
            throw std::runtime_error("Nexto native C++ parity check failed! maxDiff=" + std::to_string(maxDiff));
        }
        return maxDiff;
    }
};
TORCH_MODULE(NextoNet);

// GigaLearnCPP Model subclass wrapping NextoNet for native PPO fine-tuning,
// grow-in-place checkpoint loading, and PolicyVersionManager self-play cloning.
class NextoPolicyModel : public GGL::Model {
public:
    NextoNet net{nullptr};
    int nEntities;
    NextoArchConfig arch;

    NextoPolicyModel(const char* name, GGL::ModelConfig cfg, torch::Device dev,
                     int nEntities_ = 37, int extraBlocks_ = 0, int extraMlpWidth_ = 0)
        : nEntities(nEntities_), arch{nEntities_, std::max(0, extraBlocks_), std::max(0, extraMlpWidth_)} {
        this->modelName = name;
        this->config = cfg;
        this->device = dev;

        net = register_module("net", NextoNet(arch.nEntities, arch.extraBlocks, arch.extraMlpWidth));
        net->to(device);
        this->optim = GGL::MakeOptimizer(config.optimType, this->parameters(), 0.0f);
    }

    torch::Tensor Forward(torch::Tensor input, bool halfPrec) override {
        static const bool envInferBf16 = []() {
            const char* v = std::getenv("GGL_NEXTO_INFER_BF16");
            return v && std::string(v) == "1";
        }();
        static const bool envTrainBf16 = []() {
            const char* v = std::getenv("GGL_NEXTO_TRAIN_BF16");
            return v && std::string(v) == "1";
        }();
        static const bool initTf32 = []() {
            const char* v = std::getenv("GGL_ALLOW_TF32");
            if (v && std::string(v) == "1") {
                at::globalContext().setAllowTF32CuBLAS(true);
                at::globalContext().setAllowTF32CuDNN(true);
            }
            return true;
        }();
        (void)initTf32;

        const bool isInfer = !torch::GradMode::is_enabled();
        const bool useBf16 = device.is_cuda() && (isInfer ? (halfPrec || envInferBf16 || envTrainBf16) : envTrainBf16);
        if (useBf16) {
            bool prevEn = at::autocast::is_autocast_enabled(at::kCUDA);
            auto prevDt = at::autocast::get_autocast_dtype(at::kCUDA);
            at::autocast::set_autocast_dtype(at::kCUDA, at::kBFloat16);
            at::autocast::set_autocast_enabled(at::kCUDA, true);
            auto out = net->forward(input);
            at::autocast::set_autocast_enabled(at::kCUDA, prevEn);
            at::autocast::set_autocast_dtype(at::kCUDA, prevDt);
            return out.to(torch::kFloat32);
        }
        return net->forward(input);
    }

    GGL::Model* MakeEmptyClone() override {
        return new NextoPolicyModel(modelName, config, device, arch.nEntities, arch.extraBlocks, arch.extraMlpWidth);
    }

    torch::Tensor CopyParams() const override {
        return torch::nn::utils::parameters_to_vector(this->parameters()).cpu();
    }

    void Save(std::filesystem::path folder, bool saveOptim = true) override {
        std::filesystem::path path = GetSavePath(folder);
        {
            std::ofstream streamOut(path, std::ios::binary);
            torch::save(net, streamOut);
        }
        // Write metadata so RLBot v5 inference and C++ eval/opponents auto-detect Nexto architecture
        {
            std::ofstream meta(folder / "NEXTO_META.json");
            meta << "{\n"
                 << "  \"arch\": \"nexto_earl\",\n"
                 << "  \"obs_mode\": \"nexto\",\n"
                 << "  \"n_entities\": " << arch.nEntities << ",\n"
                 << "  \"obs_size\": " << (NextoObsBuilder::Q_DIM + arch.nEntities * NextoObsBuilder::KV_DIM + arch.nEntities) << ",\n"
                 << "  \"num_actions\": 90,\n"
                 << "  \"action_masking\": false,\n"
                 << "  \"tick_skip\": 8,\n"
                 << "  \"extra_blocks\": " << arch.extraBlocks << ",\n"
                 << "  \"extra_mlp_width\": " << arch.extraMlpWidth << ",\n"
                 << "  \"num_params\": " << net->CountParams() << "\n"
                 << "}\n";
        }
        if (saveOptim && optim) {
            torch::serialize::OutputArchive optimArchive;
            optim->save(optimArchive);
            optimArchive.save_to(GetOptimSavePath(folder).string());
        }
    }

    void Load(std::filesystem::path folder, bool allowNotExist, bool loadOptim = true) override {
        std::filesystem::path path = GetSavePath(folder);
        if (!std::filesystem::exists(path)) {
            if (allowNotExist) {
                return;
            }
            throw std::runtime_error("NextoPolicyModel checkpoint not found: " + path.string());
        }

        NextoArchConfig ckptArch = ReadNextoMeta(folder, NextoArchConfig{arch.nEntities, 0, 0});

        if (ckptArch != arch) {
            if (!loadOptim) {
                // Inference-only load (frozen opponent, past self-play version, eval):
                // adapt architecture to match checkpoint on disk so original-size opponents
                // run at full original speed with zero overhead.
                arch = ckptArch;
                nEntities = arch.nEntities;
                net = replace_module("net", NextoNet(arch.nEntities, arch.extraBlocks, arch.extraMlpWidth));
                net->to(device);
                std::ifstream streamIn(path, std::ios::binary);
                streamIn >> std::noskipws;
                torch::load(net, streamIn, device);
                return;
            }

            // Live learner resume from a smaller checkpoint: grow in place with identity init
            // and keep a fresh policy optimizer.
            if (ckptArch.nEntities != arch.nEntities ||
                ckptArch.extraBlocks > arch.extraBlocks ||
                ckptArch.extraMlpWidth > arch.extraMlpWidth) {
                throw std::runtime_error(
                    "Incompatible Nexto checkpoint arch for grow-on-load: ckpt(nEnt=" +
                    std::to_string(ckptArch.nEntities) + ", extraBlocks=" + std::to_string(ckptArch.extraBlocks) +
                    ", extraMlpWidth=" + std::to_string(ckptArch.extraMlpWidth) + ") -> target(nEnt=" +
                    std::to_string(arch.nEntities) + ", extraBlocks=" + std::to_string(arch.extraBlocks) +
                    ", extraMlpWidth=" + std::to_string(arch.extraMlpWidth) + ")");
            }

            NextoNet srcNet(ckptArch.nEntities, ckptArch.extraBlocks, ckptArch.extraMlpWidth);
            srcNet->to(device);
            {
                std::ifstream streamIn(path, std::ios::binary);
                streamIn >> std::noskipws;
                torch::load(srcNet, streamIn, device);
            }
            int64_t oldParams = srcNet->CountParams();
            net->CopyFromSmaller(srcNet.ptr());
            int64_t newParams = net->CountParams();
            std::cout << "[NextoGrow] Grew policy in place on load from " << folder.string()
                      << " | extra_blocks " << ckptArch.extraBlocks << "->" << arch.extraBlocks
                      << " | extra_mlp_width " << ckptArch.extraMlpWidth << "->" << arch.extraMlpWidth
                      << " | params " << oldParams << "->" << newParams
                      << " (fresh policy optimizer)\n";
            return;
        }

        {
            std::ifstream streamIn(path, std::ios::binary);
            streamIn >> std::noskipws;
            torch::load(net, streamIn, device);
        }
        if (loadOptim && optim) {
            auto optPath = GetOptimSavePath(folder);
            if (std::filesystem::exists(optPath)) {
                try {
                    torch::serialize::InputArchive optimArchive;
                    optimArchive.load_from(optPath.string(), device);
                    optim->load(optimArchive);
                } catch (...) {
                    // Fresh optimizer if incompatible
                }
            }
        }
    }
};

} // namespace Freestyle
