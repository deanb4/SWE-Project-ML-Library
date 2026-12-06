// A plain C interface to the MNIST CNN, built as a DLL so Python can call it with ctypes.
//
// Python can't call C++ directly: C++ renames ("mangles") functions to encode their argument
// types, and has classes and exceptions Python knows nothing about. extern "C" keeps each name
// exactly as written and only uses C types (pointers, ints, floats), which ctypes understands.
// __declspec(dllexport) is the Windows way of making a function visible outside the DLL.
//
// Python side: app/digit_model.py

#include <cstring>
#include <exception>
#include <memory>
#include <stdexcept>
#include <string>
#include "mllib/autograd.h"
#include "mllib/tensor.h"
#include "mnist_cnn_model.h"

#ifdef _WIN32
#define CNN_API extern "C" __declspec(dllexport)
#else
#define CNN_API extern "C"
#endif

namespace {
    // the message of the last exception, for cnn_last_error(). An exception must never
    // escape into Python (would crash the entire server), so every function catches them
    std::string last_error;
}

// Build the CNN and fills it with the weights saved in path.
// returns the model, or nullptr on fail
CNN_API void* cnn_load(const char* path){
    try {
        // this DLL only predicts, never trains, so the autograd graph is never needed
        Autograd::set_grad_enabled(false);

        // unique_ptr deletes the model if load() throws; release() hands it to the caller
        // who frees it later with cnn_free
        auto model = std::make_unique<Cnn>();
        model->load(path);
        return model.release();
    } catch (const std::exception& e) {
        last_error = e.what();
        return nullptr;
    }
}

// pixels: 794 floats, one 28x28 image row by row, 0 = black background, 1 = white ink
// (the same as one of load_images, before normalize)
// logits: filled with 10 scores, one per digit, the highest is the prediction
// Returns 0 on success, -1 on failure (see cnn_last_error)
CNN_API int cnn_predict(const void* model, const float* pixels, float* logits) {
    try {
        if (model == nullptr || pixels == nullptr || logits == nullptr) {
            throw std::invalid_argument("cnn_predict got a null pointer");
        }
        const Cnn& cnn = *static_cast<const Cnn*>(model);

        // copy the pixels into a (1, 784) tensor: a batch holding one image
        Tensor image = Tensor::full({1,784}, 0.0, Dtype::FLOAT32);
        std::memcpy(image.get_data()->get_ptr(), pixels, 784 * sizeof(float)); // copy pixels to tensor
        normalize(image); // calling internally so users dont forget

        Tensor out = cnn(image);
        std::memcpy(logits, out.get_data()->get_ptr(), 10 * sizeof(float));
        return 0;
    } catch (const std::exception& e) {
        last_error = e.what();
        return -1;
    }
}

// free a model made by cnn_load
CNN_API void cnn_free(void* model) {
    delete static_cast<Cnn*>(model);
}

// what went wrong in the last failed call
CNN_API const char* cnn_last_error() {
    return last_error.c_str();
}