#ifndef MNIST_CNN_MODEL_H
#define MNIST_CNN_MODEL_H

// The MNIST CNN, shared by the training program (mnist_cnn.cpp) and the DLL the web app
// loads (app/cnn_api.cpp). Both must build exactly the same layers, or load() won't find
// the shapes the weights were saved with.
//
// (N, 784) -> (N, 1, 28, 28) -> conv 3x3 stride 2 -> (N, 8, 14, 14) -> relu
//                            -> conv 3x3 stride 2 -> (N, 16, 7, 7)  -> relu
//                            -> flatten (N, 784) -> linear -> (N, 128) -> relu -> linear -> (N, 10)
// The stride-2 convolutions halve the image size, so no pooling layer is needed

#include <cstddef>
#include <cstdint>
#include "mllib/conv2d.h"
#include "mllib/function.h"
#include "mllib/linear.h"
#include "mllib/module.h"
#include "mllib/tensor.h"

struct Cnn : Module {
    Conv2d conv1{1, 8, 3, 2, 1};
    Conv2d conv2{8, 16, 3, 2, 1};
    Linear fc1{16 * 7 * 7, 128};
    Linear fc2{128, 10};

    Cnn() {
        register_module(conv1);
        register_module(conv2);
        register_module(fc1);
        register_module(fc2);
    }

    // images: (N, 784) normalized rows, as from load_images + normalize
    // returns: (N, 10) logits, one score per digit
    Tensor forward(const Tensor& images) const override {
        Function F("cnn", {}, nullptr);
        int64_t n = images.get_shape()[0];
        Tensor x = F.reshape(images, {n, 1, 28, 28});
        x = F.relu(conv1(x));
        x = F.relu(conv2(x));
        x = F.relu(fc1(F.reshape(x, {n, -1})));
        return fc2(x);
    }
};

// Shifts pixels from 0..1 to mean 0, std 1, using MNIST's average (0.1307) and spread (0.3081).
// With only positive pixels, all the weights in a kernel get pushed the same way at once,
// which makes learning zig-zag and slow.
// The model only ever saw normalized pixels, so anything it predicts on must be normalized too.
// (inline: a function defined in a header needs it, or every .cpp including it gets its own copy
// and the linker complains)
inline void normalize(const Tensor& images) {
    float* pixels = static_cast<float*>(images.get_data()->get_ptr());
    for (size_t i = 0; i < images.num_elements(); ++i) {
        pixels[i] = (pixels[i] - 0.1307f) / 0.3081f;
    }
}

#endif