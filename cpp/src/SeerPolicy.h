#pragma once
#include <torch/torch.h>
#include <torch/script.h>
#include <cstdint>
#include <fstream>
#include <iterator>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>
#include "NextoAction.h"

namespace Freestyle {

// Frozen Seer V6 policy. Only the encoder and policy head are needed.
class SeerPolicy {
    struct Linear {
        torch::Tensor w, b;
        torch::Tensor operator()(const torch::Tensor& x) const { return torch::nn::functional::linear(x, w, b); }
    };
    struct Block {
        Linear a, b;
        torch::Tensor operator()(const torch::Tensor& x) const {
            auto h = torch::leaky_relu(a(x), 0.01);
            return torch::leaky_relu(b(h) + x, 0.01);
        }
    };
    Linear input, output;
    std::vector<Block> blocks;
    torch::Tensor masks;
    torch::Device device = torch::kCPU;
public:
    std::vector<RLGC::Action> actions;

    void Load(const std::string& path, torch::Device dev) {
        torch::NoGradGuard ng;
        device = dev;
        std::ifstream f(path, std::ios::binary);
        if (!f) throw std::runtime_error("Cannot open Seer weights: " + path);
        auto readU32 = [&]() {
            uint32_t v = 0;
            f.read(reinterpret_cast<char*>(&v), 4);
            if (!f) throw std::runtime_error("Truncated Seer weights: " + path);
            return v;
        };
        char magic[8] = {};
        f.read(magic, 8);
        if (std::string(magic, 8) != "SEERV6W1")
            throw std::runtime_error("Expected converted Seer weights (scripts/download_opponents.py): " + path);
        std::map<std::string, torch::Tensor> weights;
        uint32_t count = readU32();
        if (count > 100) throw std::runtime_error("Invalid Seer weight count");
        for (uint32_t i = 0; i < count; ++i) {
            uint32_t len = readU32();
            if (len > 256) throw std::runtime_error("Invalid Seer weight name");
            std::string key(len, '\0');
            f.read(key.data(), len);
            uint32_t rows = readU32(), cols = readU32();
            if (rows == 0 || rows > 768 || cols > 768) throw std::runtime_error("Invalid Seer weight shape");
            auto t = cols ? torch::empty({(int64_t)rows, (int64_t)cols}, torch::kFloat32)
                          : torch::empty({(int64_t)rows}, torch::kFloat32);
            f.read(reinterpret_cast<char*>(t.data_ptr<float>()), t.numel() * 4);
            if (!f) throw std::runtime_error("Truncated Seer weights: " + path);
            weights[key] = t;
        }
        auto linear = [&](const std::string& name, int in, int out) {
            auto w = weights.at(name + ".weight"), b = weights.at(name + ".bias");
            if (w.dim() != 2 || w.size(0) != out || w.size(1) != in || b.numel() != out)
                throw std::runtime_error("Unexpected Seer weight shape: " + name);
            return Linear{w.to(device, torch::kFloat32), b.to(device, torch::kFloat32)};
        };
        input = linear("encoder.0", 267, 768);
        blocks.clear();
        for (const std::string prefix : {"encoder.", "policy_network."}) {
            int first = prefix == "encoder." ? 2 : 0;
            for (int i = first; i < first + 3; ++i) {
                std::string n = prefix + std::to_string(i);
                blocks.push_back({linear(n + ".layer0", 768, 768), linear(n + ".layer1", 768, 768)});
            }
        }
        output = linear("policy_network.3", 768, 90);
        NextoAction base;
        actions = base.actions;
        for (size_t i = 24; i < actions.size(); ++i) actions[i].handbrake = 0.0f;

        // Allowed actions when the car has no boost, no flip, is on the ground,
        // or is airborne, respectively.
        const char* patterns[4] = {
            "111111111111110011001100101010101010101010101010101010101010101010101010101010101010101010",
            "111111111111111111111111111111110011001100111111111111000011001111111111110011001100111111",
            "111111111111111111111111000000000000000000000000000000001100000000000000000000000000000000",
            "101010101010101010101010111111111111111111111111111111111111111111111111111111111111111111",
        };
        auto m = torch::empty({4, 90}, torch::kBool);
        auto acc = m.accessor<bool, 2>();
        for (int j = 0; j < 4; ++j)
            for (int i = 0; i < 90; ++i) acc[j][i] = patterns[j][i] == '1';
        masks = m.to(device);
    }

    torch::Tensor Logits(torch::Tensor x) {
        x = x.to(device);
        auto h = torch::leaky_relu(input(x), 0.01);
        for (auto& block : blocks) h = block(h);
        auto logits = output(h);
        auto allowed = torch::ones_like(logits, torch::kBool);
        auto conditions = std::vector<torch::Tensor>{x.select(1,13) > 0, x.select(1,15) == 1,
            x.select(1,14) != 1, x.select(1,14) == 1};
        for (int j = 0; j < 4; ++j)
            allowed = allowed & (conditions[j].unsqueeze(1) | masks[j].unsqueeze(0));
        return logits.masked_fill(~allowed, -1e8f);
    }
};
} // namespace Freestyle
