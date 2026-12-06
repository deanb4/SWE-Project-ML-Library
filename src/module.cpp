#include "mllib/module.h"
#include <algorithm>
#include <cstdint>
#include <fstream>
#include <stdexcept>

namespace {
    // first 4 bytes of every weights file so load can tell file came from save
    const char MAGIC[4] = {'M','L','L','B'};

    // write / read the raw bytes of n values starting at data
    template<typename T>
    void write_raw(std::ofstream& file, const T* data, size_t n) {
        file.write(reinterpret_cast<const char*>(data), n * sizeof(T));
    }

    template<typename T>
    void read_raw(std::ifstream& file, T* data, size_t n) {
        file.read(reinterpret_cast<char*>(data), n* sizeof(T));
    }
}

void Module::register_module(const Module& child) {
    // Tensor copies share storage and grads with the layer's own tensors,
    // so the optimizier still updates the layers weights through these copies
    for (const Tensor& p : child.parameters()) {
        params.push_back(p);
    }
}

Tensor Module::operator()(const Tensor& x) const {
    return forward(x);
}

std::vector<Tensor> Module::parameters() const {
    return params;
}


void Module::save(const std::string& path) const {
    std::ofstream file(path, std::ios::binary);
    if (!file) {
        throw std::runtime_error("Save: could not open " + path);
    }

    std::vector<Tensor> tensors = parameters();
    uint64_t count = tensors.size();
    write_raw(file, MAGIC, 4);
    write_raw(file, &count, 1);

    for (const Tensor& p : tensors) {
        if (p.get_dtype() != Dtype::FLOAT32) {
            throw std::runtime_error("save: only FLOAT32 parameters are supported");
        }

        const std::vector<int64_t>& shape = p.get_shape();
        uint64_t ndim = shape.size();
        write_raw(file, &ndim, 1);
        write_raw(file, shape.data(), shape.size());
        write_raw(file, static_cast<const float*>(p.get_data()->get_ptr()), p.num_elements());
    }

    if (!file) {
        throw std::runtime_error("save: failed while writing");
    }

}

void Module::load(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        throw std::runtime_error("load: could not open " + path);
    }

    char magic[4] = {};
    uint64_t count = 0;
    read_raw(file,magic,4);
    read_raw(file, &count, 1);
    if (!file || !std::equal(magic, magic + 4, MAGIC)) {
        throw std::runtime_error("load: " + path + " is not a weights file made by save()");
    }

    std::vector<Tensor> tensors = parameters();
    if (count != tensors.size()) {
        throw std::runtime_error("load: " + path + " hold " + std::to_string(count) +
                                " tensors but the model has " + std::to_string(tensors.size()));
    }

    for (Tensor& p : tensors) {
        uint64_t ndim = 0;
        read_raw(file, &ndim, 1);
        if (!file || ndim != p.get_shape().size()) {
            throw std::runtime_error("load: " + path + " was saved from a model with different layers");
        }

        std::vector<int64_t> shape(ndim);
        read_raw(file, shape.data(), shape.size());
        if (!file || shape != p.get_shape()) {
            throw std::runtime_error("load: " + path + " was saved from a model with different layers");
        }

        read_raw(file, static_cast<float*>(p.get_data()->get_ptr()), p.num_elements());
        if (!file) {
            throw std::runtime_error("load: " + path + " ended early");
        }
    }
    
}
