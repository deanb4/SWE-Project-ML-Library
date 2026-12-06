# mllib

A machine learning library written from scratch in C++17. It has tensors, automatic
differentiation, layers and optimizers, and uses no third-party ML code. It trains a small CNN
on MNIST to about **98.6%** test accuracy, and that model runs a live handwritten-digit demo.

**[Live demo → mllib-digits.fly.dev](https://mllib-digits.fly.dev)**

Draw a digit and the C++ model classifies it. The **Library** tab explains every part of the
library interactively, and ends with a step-by-step trace of one prediction. The demo server
sleeps when idle, so the first request can take a few seconds.

## Features

- **Tensors:** a `Tensor` reads a shared `Storage` buffer through a shape and a dtype. There
  are 8 dtypes, from `FLOAT64` to `BOOL`.
- **Ops:** `add`, `sub`, `mul`, `div`, `matmul`, `sum`, `mean`, `relu`, `reshape`,
  `transpose`, `cross_entropy` and `im2col`.
- **Autograd:** every op records how its output was made. `loss.backward()` sorts that graph
  topologically, then applies each op's gradient rule from the loss back to the weights.
- **Layers:** `Linear`, `Conv2d` (built from im2col and one matmul), `Embedding`, `LayerNorm`,
  `ReLU` and `Sequential`. They all share a `Module` base class with `parameters()`, `save()`
  and `load()`.
- **Optimizers:** `SGD` and `Adam`.
- **Data:** a loader for MNIST's IDX files, and `TextDataset` for character-level language
  modeling.

## Results

| Model | Program | MNIST test accuracy |
|---|---|---|
| 784 → 128 → 10 MLP | `examples/mnist_mlp.cpp` | about 97.8% |
| 2 conv layers + 2 linear layers | `examples/mnist_cnn.cpp` | about 98.6% |

## What the code looks like

The CNN behind the demo, from `examples/mnist_cnn_model.h`:

```cpp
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
```

One training step, from `examples/mnist_cnn.cpp`:

```cpp
Tensor loss = F.cross_entropy(model(x), y);

optimizer.zero_grad();
loss.backward();
optimizer.step();
```

## Building

You need CMake 3.18 or newer and a C++17 compiler (MSVC, GCC or Clang).

```sh
cmake -S . -B build
cmake --build build --config Release
```

To train the CNN, run the program below from the project root. It trains for 5 epochs on the
MNIST files in `data/`, then saves the weights to `cnn.bin`.

```sh
./build/Release/mnist_cnn      # Windows (Visual Studio): .\build\Release\mnist_cnn.exe
./build/mnist_cnn              # Linux and macOS
```

## Tests

There are 130 GoogleTest tests, covering:

- every op's output and its gradient (gradients are also compared with a numerical estimate)
- the autograd engine
- the layers, the optimizers and the data loader

CMake downloads GoogleTest automatically.

```sh
cmake --build build --config Debug
ctest --test-dir build -C Debug --output-on-failure
```

For more, see [tests/HOW_TO_RUN_TESTS.txt](tests/HOW_TO_RUN_TESTS.txt).

## The web app

```
browser (Vite, vanilla JS) → POST /predict (FastAPI) → image_to_pixels (Pillow)
  → ctypes → cnn_api, the C++ model as a shared library → probabilities → bars
```

The server turns a drawing into a 28×28 image the way MNIST digits were made:

1. crop to the ink
2. fit the digit into 20×20
3. center it by its center of mass

It then passes the 784 pixels to the C++ model through four plain C functions in
`app/cnn_api.cpp`.

To run it locally, you need `cnn.bin` in the project root (it's included in the repo, or you
can make it with `mnist_cnn`). Start the API in one terminal:

```sh
cmake --build build --config Release --target cnn_api
pip install -r app/requirements.txt
cd app
python -m uvicorn server:app --port 8000
```

Then start the website in a second terminal and open http://localhost:5173:

```sh
cd web
npm install
npm run dev
```

To deploy, the `Dockerfile` builds the website, the Linux version of the C++ library and the
Python server into one image. `fly deploy` publishes it to Fly.io.

## Project layout

```
include/mllib/   public headers: tensor, function, autograd, layers, optimizers, data
src/             the library's implementation
examples/        xor, mnist_mlp, mnist_cnn (+ mnist_cnn_model.h)
tests/           GoogleTest unit tests
tests/specs/     specs a coding agent can follow to generate the tests
app/             cnn_api.cpp (C API for the model) and the FastAPI server
web/             the website: demo page and the interactive Library explainer
web/specs/       the spec for the Library page
data/            MNIST in IDX format
```

## What's next

A character-level GPT. `TextDataset`, `Embedding` and `LayerNorm` are done, including their
backward passes. Next is causal self-attention, which needs `softmax` and the other math ops
declared in `function.h`.
