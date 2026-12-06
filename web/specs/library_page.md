# Spec: the Library page ("mllib, explained")

**Produces:**

- `web/library.html`
- `web/src/library.js`
- `web/src/library.css`

**Edits:**

- `web/src/navbar.js`: the Library link goes to `/library.html`.
- `web/vite.config.js`: add `library: resolve(__dirname, 'library.html'),` to
  `build.rollupOptions.input`, next to `main` and `showcase`.

**Uses:** `API_URL` and `CLASS_NAMES` from `web/src/api.js`, which already exist.

## Goal

The page is an interactive explanation of our C++ library, reached from the site's **Library**
tab. It's written for classmates, the professor and teammates who know some C++ and basic ML but
haven't read our code. After reading it, a visitor should be able to explain:

- how a Tensor stores its data
- how each op computes its gradient
- how autograd decides what to run and in which order
- how layers, Module and the optimizers fit together
- how Conv2d turns a convolution into one matrix multiply
- what one training step does
- **exactly** what happens, function by function, between pressing *Classify image* on the demo
  page and the bars appearing

Two rules shape every section:

1. **Show, then explain.** Each concept has something to click, step through or drag, next to a
   short explanation.
2. **Every number is computed live** in JavaScript with the same math as the C++ code. Don't use
   screenshots or hard-coded results that could drift away from the code. The exceptions are
   values that describe a training run, such as accuracy and training time; take those from
   the latest run of the example programs.

## Source of truth

Read these before writing any page text:

- `include/mllib/*.h` and `src/*.cpp`
- `examples/mnist_mlp.cpp`, `examples/mnist_cnn.cpp` and `examples/mnist_cnn_model.h`
- `app/cnn_api.cpp`, `app/digit_model.py` and `app/server.py`
- `web/src/showcase.js` and `web/src/api.js`

Rules:

- **Code shown on the page is quoted from those files.** You may trim it (mark gaps with `…`)
  and simplify types in a comment, but never invent code that doesn't exist.
- **Every fact must be checked against the code:** shapes, defaults, accuracies, dtypes, file
  names and the errors that are thrown.
- **If the code and this spec disagree, the code wins.** Note each disagreement in your final
  report. This spec was written against one version of the library, and the library keeps
  changing.
- **Check which ops are still unimplemented when you build** (at the time of writing: `exp`,
  `log`, `sqrt`, `tanh`, `sigmoid` and `softmax`), and keep the "not written yet" notes accurate.

## Constraints

- **Vanilla JavaScript with Vite**, like the rest of `web/`. No framework, no new npm
  dependencies and no scripts from a CDN. The only external resource is Google Fonts, for
  IBM Plex Sans and JetBrains Mono.
- `library.js` imports `./style.css`, then `./library.css`, then calls `renderNavbar()`, so the
  site navbar looks the same as on the other pages. `library.css` is loaded after `style.css`,
  so its rules win on this page. Give `.navbar` its original font back, because the page font
  must not leak into it.
- **Don't change other pages' behavior, or any C++ or Python file.**
- Every widget must also be usable without a mouse, and every page must work on a phone:
  - **Phone width:** works at 375 px wide with no horizontal page scroll. Wide content (graphs,
    big tables, code) scrolls inside its own panel.
  - **Keyboard:** every control is a `<button>`, `<select>` or `<input>`. Clickable table cells
    get `tabindex="0"` and respond to Enter. Focus shows a visible 2 px accent outline.
  - **Reduced motion:** honor `prefers-reduced-motion` by turning off transitions. Play buttons
    still work, step by step.
- **Code organization:** `library.js` is one file. Each page is one IIFE (immediately invoked
  function), under a banner comment, in page order. Shared helpers sit at the top.

## Writing style for the page text

- Plain, short sentences. Define each term the first time it appears, such as stride, leaf,
  im2col or CORS.
- Explain **why** as well as **what**. For example: "transpose copies because the library has
  no strides-based views", and "SGD must write in place or the layer keeps its old weights".
- Use real names from the code: `record()`, `grad_slot`, `register_module`, `image_to_pixels`.
- No marketing words. American English.

---

## Page shell

### Layout

- **Desktop:** a two-column grid, with a 230 px **sidebar** and a main column; at most 1240 px
  wide and centered.
- **Sidebar contents:**
  - a brand link, "mllib", that goes to the overview
  - one link per view, in the order of the views table below
  - a small footer line: "Every number on these pages is computed live with the same math as
    the C++ code."
- **Below 900 px:** the sidebar becomes a horizontally scrolling bar at the top, and two-column
  layouts inside sections stack vertically.

### Routing

Routing is hash-based, so everything lives in a single HTML file.

- **Views,** in order:

  | Hash | Sidebar label |
  |---|---|
  | `overview` | Overview |
  | `tensor` | Tensor and Storage |
  | `ops` | Ops and gradients |
  | `autograd` | Autograd engine |
  | `layers` | Layers and Module |
  | `optim` | Optimizers |
  | `conv` | Conv2d and im2col |
  | `training` | Training loop |
  | `app` | Saving and the app |
  | `request` | One prediction, end to end |

- **Sections:** each view is a `<section id="v-NAME" data-view hidden>`. The `v-` prefix
  matters. If an element's id equaled the hash, the browser would jump down to it on load and
  hide the navbar above it. Add a code comment saying so.
- **Hash changes:** show the matching section and hide the others. An unknown or empty hash
  shows `overview`. The active sidebar link gets class `on`. When the view changes, scroll to
  the top.
- **Op links:** any element with `data-op="NAME"`, anywhere on the page, opens the Ops page
  with that op selected. The Layers page uses this to link Embedding and LayerNorm to their
  gradient checks.

### Shared helpers (top of library.js)

| Helper | Does |
|---|---|
| `$(id)` | `document.getElementById` |
| `esc(s)` | escapes `& < >` before inserting text as HTML |
| `fmt(v)` | integers as they are; values with `abs < 5e-4` as `"0"`; others to 3 decimals |
| `codeBlock(lines, hl, mark)` | renders a code listing with the listed line indexes highlighted. Text after the comment mark is dimmed: `//` by default (but not when preceded by `:`, so `http://` survives), or `#` for Python. |
| `mx(data, o)` | renders a 2-D array as a matrix table. `o` holds `title`, `shape`, optional row and column headers, and a `kind`: output (blue), gradient (green) or clickable. It also takes `dim(i,j)` and `lit(i,j)` predicates for fading and highlighting cells. |
| `leBytes(n, size)` | the little-endian hex bytes of an integer, the way x86 stores it |
| `CNN_PARAMS` | the demo CNN's parameters in `parameters()` order: name, which tensor and shape. Several pages use it. |

### Visual design

Define every color as a CSS custom property on `:root`, and use the same meaning everywhere:

| Token | Use |
|---|---|
| `--paper`, `--surface`, `--ink`, `--ink-2`, `--ink-3`, `--rule` | page background, panels, text in three strengths, borders |
| `--accent` (blue) and `--accent-soft` | links, buttons in focus, **op outputs** (tensors with a `grad_fn`) |
| `--amber` and `--amber-soft` | **parameters** (`requires_grad = true`) |
| `--green` and `--green-soft` | **"has a gradient"**, and gradient matrices |
| `--red` | errors |
| dashed `--ink-3` border | plain data (`requires_grad = false`) |

- **Background:** a faint 24 px grid behind a semi-opaque paper layer, so it reads as graph
  paper without getting noisy.
- **Fonts:** IBM Plex Sans for text and JetBrains Mono for code, numbers, shapes and matrices.
- **Reusable components:**
  - `.panel`: a white card holding a widget
  - `.note`: a side remark with an accent left border
  - `.explain`: the text under a widget that changes as you interact; `.live` once it shows
    your own data
  - `.formula`: monospace math
  - `.rail`: a row of numbered step pills; the current one is filled
  - `.code` with `.hl` lines
  - `.mx`: matrix tables
  - `.files`: plain data tables
  - `.card`: class cards
  - `.flow`: boxes joined by arrows
- **Class names:** must not collide with `style.css`. Check it before naming anything. Short
  names like `.c` and `.g` are taken.

---

## The ten views

Each view below lists what it must contain, what the user can do, and the facts it must get
right. Headings inside a view are `<h2>`. Every view opens with an `<h1>` and a one-paragraph
lede.

### 1. Overview (`#overview`)

- **Title:** "mllib, explained".
- **Lede:**
  - it's a tensor library with automatic differentiation, written from scratch in C++
  - it trains a 784-128-10 MLP on MNIST and a small CNN; give their current test accuracies
  - the CNN answers the **digit demo**, linked to `/showcase.html`
- **"How the pieces stack":** five levels joined by "↓ calls" arrows. Each level is a row of
  buttons, one per piece, showing its name and a one-line role. Clicking a button opens that
  piece's view.

  | Level | Pieces |
  |---|---|
  | Programs | mnist_mlp, mnist_cnn, xor, web app |
  | Models and training | Module, Sequential, SGD, Adam, data |
  | Layers | Linear, Conv2d, Embedding, LayerNorm, ReLU |
  | Ops and autograd | Function, Autograd |
  | Core | Tensor, Storage |

- **"The classes, and what points at what":** one card per class. The classes are Storage,
  Tensor, GradSlot, Function, Autograd, Module, Sequential, Linear, Conv2d, Embedding,
  LayerNorm, SGD, Adam and TextDataset.
  - Each card shows its file, every field with a one-line note, and its methods.
  - Fields that are `shared_ptr`s to another class are blue and clickable. Clicking one
    highlights the target card and scrolls it into view.
  - Under the cards, add a note on `grad_slot`. Every copy of a Tensor shares one GradSlot. So
    when backward writes a gradient through the copy that `record()` saved, the layer's weight
    and the optimizer's copy both see it.
- **"Where things live":** a table of every file in `src/`, plus `attention.h`,
  `app/cnn_api.cpp` and `app/server.py`. Columns: the file, what's in it, and its main piece.
- **"Coming next":**
  - the character-level GPT
  - `TextDataset` already serves batches
  - Embedding and LayerNorm already have backward passes
  - attention's plan is written in its header
  - which ops are declared but not written yet

### 2. Tensor and Storage (`#tensor`)

- **Lede:** a Storage is a flat block of bytes. A Tensor is a way of reading those bytes: a
  shape, a dtype and a shared pointer to the bytes.
- **"A shape is a rule for reading flat memory":**
  - Show the same 12 floats (0 to 11) under five shapes, chosen with buttons:
    `reshape(a, {12})`, `{3, 4}`, `{4, 3}`, `{2, 6}` and `{2, 3, 2}`. Draw 3-D tensors as
    labeled blocks.
  - Below the tensor, show the storage strip: 12 cells labeled with byte offsets 0, 4, …, 44.
  - Hovering or focusing an element highlights its storage cell and spells out the arithmetic,
    for example `[1][2] → 1·4 + 2·1 = 6 → byte 24`.
  - Show the strides for the current shape, and explain that the last dimension always has
    stride 1 (row-major order).
- **"reshape shares the bytes, transpose copies them":**
  - Show `a` (2×3), `r = reshape(a, {3, 2})` and `t = transpose(a, 0, 1)`, labeled with the
    storage each points at: S1 for `a` and `r`, S2 for `t`.
  - A button "Write into a's storage: a[0][1] −= 0.5" does what `SGD::step` does. `a` and `r`
    change and `t` doesn't. There's also a Reset button.
  - The text explains why: transpose allocates a new Storage and copies, because the library
    has no strided views.
- **"Copies share the bytes and the gradient":** a diagram of two Tensor copies whose three
  `shared_ptr`s (`data`, `grad_slot`, `grad_fn`) point at the same three objects.
- **"dtype sizes":** a table of each dtype, its byte size and what we use it for:
  - FLOAT32 for weights and activations
  - FLOAT64 for gradient checks
  - INT64 for MNIST labels
  - UINT8 for TextDataset ids
  - INT32, INT16 and INT8, supported by the element-wise ops and matmul
  - BOOL, which exists but is rejected by the math ops

### 3. Ops and gradients (`#ops`)

- **Lede:** every op computes its output and calls `record()`, and every op has a branch in
  `Function::backward`. Embedding and LayerNorm compute their own forward pass but add backward
  branches too, so they're listed here as well.
- **Layout:** an op list on the left and the selected op's details on the right. On a phone,
  the list sits on top as a row of buttons.
- **Ops:** add, sub, mul, div, matmul, sum, mean, relu, reshape, transpose, cross_entropy,
  embedding and layernorm.
- **For the selected op, show:**
  1. Its C++ signature, quoted from `function.h`, with the shape rule in a comment.
  2. What it does, in one or two sentences, including its restrictions. For example, add has
     no broadcasting, and that's why Linear builds its bias with `ones @ bias`.
  3. **Forward:** the input matrices, the op symbol and the output, using small fixed inputs.
     Include negatives and non-integers, and use non-square matrices for matmul. Hovering an
     output cell shows how it's computed, such as `1×1 + 2×2 + 0×0`.
  4. **Backward:** an incoming gradient `g` drawn from a fixed pattern of uneven values, such as
     `1, 0.5, -1, 2, 0.25, -0.5, 1.5, -2`. If every `g` were 1, a rule that ignored `g` would
     look right. Show the gradient matrices for the inputs in green.
  5. **Gradient check:** clicking any input number nudges it by a small `h`, recomputes the
     forward pass, and compares `Δ(Σ g·out) / h` with the green value. Show both numbers.
  6. **"The rule"** in plain words, such as "Nudge a by 1 and the output moves by b".
  7. **The op's branch of `Function::backward`,** quoted from `src/function.cpp`.
- **What each op's rule must say:**

  | Op | Rule |
  |---|---|
  | add | `{g, g}` |
  | sub | `{g, −g}` |
  | mul | `{g·b, g·a}` |
  | div | `{g/b, −g·a/b²}` |
  | matmul | `{g @ bᵀ, aᵀ @ g}`, and why the transposes make the shapes match. Also mention the i-k-j loop order in the kernel. |
  | sum | each element gets `g`. The forward pass accumulates in double. |
  | mean | each element gets `g / N`. Floats only. |
  | relu | `g` where `x > 0`, else 0, **including at exactly 0** |
  | reshape | the gradient reshaped back |
  | transpose | the gradient transposed with the same dims |
  | cross_entropy | `(softmax − one_hot) / batch_size`. Show the softmax row and the one-hot row. |
  | embedding | each output row's gradient is **added** into the table row it came from. Ids `[2, 0, 2]` show token 2 collecting two gradients. |
  | layernorm | gradients for x, gamma and beta. Backward recomputes the mean, `std = sqrt(var + eps)` with eps 1e-5, and `x̂`. |

- **Note:** the ops declared in `function.h` but not written yet, and that attention needs
  `softmax` first.
- **"How record() builds the graph":** `record(out, name, inputs)` runs only when the output
  needs a gradient and grad mode is on. It stores a `Function` on the output that holds the op
  name and **copies** of the inputs. The copies share storage and grad slot with the
  originals, so the graph costs a few pointers per op. Quote `record()`.

### 4. Autograd engine (`#autograd`)

- **Lede:** this is one training step of the MNIST MLP as autograd sees it. Forward records a
  graph, and `loss.backward()` sorts the graph and walks it from the loss back to the weights.
- **Graph:** an SVG computation graph of the MLP step:

  ```
  x @ W1 → + ones @ b1 → relu → @ W2 → + ones @ b2 → cross_entropy(·, y) → loss
  ```

  Node styles follow the legend:
  - data: dashed
  - parameters: amber
  - op outputs: blue
  - has a gradient: green fill
- **Controls:** Previous, Next and Play, plus a step counter. A phase banner names the current
  phase, and a text line explains the current step. The three phases are:
  1. **Forward: record() builds the graph.** A code listing of the forward lines, with the
     current line highlighted. Each step adds one node and its edges.
  2. **topological_sort.** A depth-first `visit()` from the loss, animated. Two boxes show the
     **call stack** and the **order** list as it grows. A node is added to order after all its
     inputs, and a node already visited is skipped. Quote `visit()`.
  3. **Backward walk.** Each step pops the next node in reverse topological order and calls its
     rule; the gradients flow along the edges, and nodes turn green as they receive one. The
     parameters get theirs last. Quote the backward loop and explain each line:
     - `NoGrad` turns grad mode off so the gradient math doesn't build a graph
     - every grad in order is cleared
     - the root is seeded with 1
     - gradients are **accumulated** with add, for tensors used twice
- **Explain why the order matters:** a tensor used twice must receive every contribution before
  it passes its gradient on. Mention the test that checks this.

### 5. Layers and Module (`#layers`)

- **"Module":**
  - A layer with weights overrides `parameters()`. A model calls `register_module(layer)` once
    per layer, Module keeps copies of the parameters, and `model(x)` calls `forward(x)`.
  - **Stepper** on the demo CNN class from `examples/mnist_cnn_model.h`, with the steps
    "members built", `register_module(conv1)`, `register_module(conv2)`,
    `register_module(fc1)`, `register_module(fc2)` and "use the model".
  - Show the class code with the relevant lines highlighted, and a table of `Module::params`
    that grows at each step: layer, tensor, shape, element count, and a running total.
  - **Note:** C++ builds members before the constructor body runs, so the layers already have
    their weights when they're registered. A layer that's never registered still runs in
    `forward`, but the optimizer never sees it, so it never learns.
- **"Sequential and ReLU":** `add` registers each layer, and `forward` runs them in order.
  `ReLU` is relu wrapped as a Module with no parameters. Quote both.
- **"Linear":**
  - The weight is `(in, out)` and the bias is `(1, out)`. Show a worked example:
    `x @ W`, then `ones @ bias`, then their sum.
  - Explain the bias trick: add needs equal shapes, so the bias is copied into every row with a
    matmul. That matmul also gives the bias its correct gradient, `onesᵀ @ g`, the column sum.
- **"Embedding":**
  - A 6-token × 4-dim table with fixed values. Token id buttons build the output row by row,
    one `memcpy` per token.
  - **Note:** backward is the copy in reverse, and a repeated id collects two gradients. Link
    to the Ops page with `data-op="embedding"`.
- **"LayerNorm":**
  - Sliders for gamma (0.25 to 2) and beta (−1 to 1).
  - A live table for two rows of input, with very different scales: x, mean, std, `x̂`,
    and `y = gamma·x̂ + beta`.
  - **Note:** LayerNorm records one `layernorm` node with inputs `{x, gamma, beta}`. Link with
    `data-op="layernorm"`. Every transformer block uses LayerNorm twice.

### 6. Optimizers (`#optim`)

- **"SGD":**
  - `step()` writes `p −= lr × p.grad` **in place** through each parameter's copy. A new tensor
    from `sub` would leave the layer holding its old weights.
  - `zero_grad()` clears the grad slots.
  - Quote both.
- **"Adam":** explain why it exists. SGD moves each weight in proportion to its gradient, so a
  weight with a 10,000× smaller gradient learns 10,000× slower. Show a four-row formula grid
  with a plain-words column:

  | Formula | In plain words |
  |---|---|
  | `m = beta1·m + (1 − beta1)·grad` | the average gradient: which way to go |
  | `v = beta2·v + (1 − beta2)·grad²` | the average squared gradient: how big it usually is |
  | `m̂ = m / (1 − beta1ᵗ)`, `v̂ = v / (1 − beta2ᵗ)` | m and v start at 0, and this undoes that early on |
  | `param −= lr·m̂ / (√v̂ + eps)` | the step |

- **"Two weights, very different gradients":**
  - The loss is `L = 50·a² + 0.005·b²`, so `∂L/∂a = 100a` and `∂L/∂b = 0.01b`. Both weights
    start at 1, and the best value for both is 0.
  - SGD uses `lr = 0.009`. Above 0.02, `a` diverges; say so.
  - Adam uses `lr = 0.1` and the default betas and eps.
  - Buttons: Step, 10 steps and Reset. A table shows the step number, then `a`, `b` and the loss
    for each optimizer. The explanation updates as the user steps.
  - Expected after step 1:
    - SGD: `a = 0.1` and `b = 0.99991`
    - Adam: `a = 0.9` and `b = 0.9`, because both weights move about `lr` whatever the size of
      their gradient. That's the point of the demo.
- **Note:** Adam's `m` and `v` persist between steps, so Adam must be created once, before
  training. `mnist_cnn` creates a new SGD every epoch to halve the learning rate. That only
  works because SGD keeps no state.
- Quote `Adam::step`.

### 7. Conv2d and im2col (`#conv`)

- **Lede:** Conv2d never computes a convolution directly. `im2col` copies every window into a
  row, one matmul applies every kernel to every window, and reshapes fold the result back.
- **Two sub-tabs.**

  **Tab 1, "Conv2d forward":** a 7-step rail. Previous and Next buttons work, and so do the
  left and right arrow keys.
  - **Example:** `x` is 3×3 with values 1 to 9, shape `(1, 1, 3, 3)`. There are two 2×2 kernels:
    `K0 = [[1, 0], [0, 1]]` and `K1 = [[1, 1], [1, 1]]`, so the weight is `(2, 1, 2, 2)`. The
    bias is `[10, 20]`, the stride is 1 and the padding is 0.
  - **Steps:**
    1. Setup.
    2. Output size: `H_out = (H + 2·padding − kernel) / stride + 1 = 2`.
    3. im2col: four windows become a `(4, 4)` matrix. The rows are window positions and the
       columns are kernel offsets.
    4. Flatten kernels: `reshape(weight, {2, −1})` and then transpose, giving `(4, 2)`.
    5. Matmul: `(4×4) @ (4×2)`.
    6. Bias: `ones (4×1) @ reshape(bias, {1, 2})`.
    7. Reshape: `(1, 4, 2)`, then `transpose(1, 2)`, then `(1, 2, 2, 2)`.
  - Each step shows the formula line, the matrices involved and hover explanations, such as
    "row (0,1) = window at row 0, col 1 = [2, 3, 5, 6]".
  - **Correct final output:** channel 0 is `[[16, 18], [22, 24]]` and channel 1 is
    `[[32, 36], [44, 48]]`.

  **Tab 2, "im2col loops":** a loop visualizer.
  - **Controls:** Mode (im2col forward / col2im backward), kernel 2 or 3, stride 1 or 2,
    padding 0 or 1, and channels 1 or 2. Buttons: Step, Play, Finish and Reset.
  - **Loop state:** show the current values of `n`, `c`, `ki`, `kj`, `oh` and `ow`, the
    `cols` row and column being filled, and the source pixel (or "padding → 0").
  - Show the image grid with the current window and pixel highlighted, and the `cols` table
    filling one cell at a time.
  - **col2im:** values are **added** back into the image, so overlapping windows accumulate,
    and the grid shows how many times each pixel was hit. Padding cells are skipped.
  - Changing a control rebuilds the run.

### 8. Training loop (`#training`)

- **Lede:** `examples/mnist_mlp.cpp`, one step at a time, with the code on the left and what it
  does to the data on the right.
- **Steps (rail + Previous and Next):** each step highlights its lines in the code listing,
  which is quoted and trimmed from `mnist_mlp.cpp`, and shows a visual:

  | Step | Visual |
  |---|---|
  | Load data | the IDX format: magic number, big-endian 4-byte sizes, then raw bytes. Show the header of the training image file as bytes. |
  | Build the model | the four parameters with their shapes, and the initialization (He for weights, zeros for biases) |
  | Shuffle | `std::iota`, then a shuffle every epoch, with an example order |
  | Pick a batch | `select_rows` copies the chosen rows; show example indices and their labels |
  | Forward | the shapes flowing through: `x (64, 784) @ W1 …` to `logits (64, 10)` |
  | Loss | cross_entropy: softmax, `−log p(correct)`, averaged over the batch, with one worked row |
  | zero_grad | every grad set back to none, and why: gradients accumulate |
  | backward | each parameter gets a gradient of its own shape |
  | step | a worked `data[i] −= lr·g[i]` for three numbers |
  | Evaluate | grad off, argmax of 10 example scores, and the accuracy formula |

- **Note:** how `mnist_cnn.cpp` differs:
  - it uses a Module: `F.cross_entropy(model(x), y)`
  - pixels are normalized to mean 0 and spread 1
  - the learning rate halves every epoch
  - it calls `model.save("cnn.bin")` at the end

  Link to `#app`.

### 9. Saving and the web app (`#app`)

- **"What save() writes":** read `Module::save` and `Module::load` in `src/module.cpp` for the
  exact format.
  - Show the header as hex byte groups: the 4 magic bytes, then the tensor count as
    little-endian bytes.
  - A table of `CNN_PARAMS` in order, with columns for the tensor, its shape, element count,
    byte offset in the file and byte size. Clicking a row highlights that tensor's bytes and
    explains its layout: rank, dims, then raw floats.
  - Explain that the file holds only numbers. `load()` needs a model built by the same code,
    and it checks the magic bytes, the tensor count and every shape before reading. That's why
    training and the server both build the model from `mnist_cnn_model.h`.
  - Quote the save code.
- **"From your drawing to a prediction":** a clickable flow of eight boxes:

  ```
  canvas → POST /predict → image_to_pixels → ctypes → cnn_predict → Cnn::forward → softmax → JSON
  ```

  Each box explains its part:
  - the file field named `file`
  - FastAPI matching the form field to `predict(file: UploadFile)`
  - Pillow and numpy preprocessing
  - `ctypes.CDLL` loading `cnn_api.dll` on Windows or `libcnn_api.so` on Linux, with declared
    argument and return types
  - `extern "C"`
  - grad mode off during inference
  - softmax in numpy
  - the JSON shape

  Link to `#request`.
- **"Making a drawing look like MNIST":** a table of the `image_to_pixels` steps, each with why
  it's needed:
  1. lay the image on white, because transparent pixels have a color, usually black
  2. convert to grayscale, and invert if mostly light
  3. crop to the ink (the bounding box of pixels above 50)
  4. fit in 20×20, keeping the aspect ratio
  5. center in 28×28 by center of mass
  6. normalize with `(p − 0.1307) / 0.3081` inside the DLL, the same `normalize()` that
     training used

### 10. One prediction, end to end (`#request`)

This is the most important page. It must leave **zero open questions** about how a prediction
works.

- **Lede:** everything that runs between pressing **Classify image** on the demo page and the
  bars appearing: which function, in which file, on which side, and what it does to the data.
- **Drawing pad:**
  - A 280×280 canvas with a white background and a thick black round stroke. Use pointer
    events, so mouse, touch and pen all work, and set `touch-action: none`.
  - Buttons: **Classify image** and **Clear**.
  - A status line that says to draw first, then shows "Sending…", the result or the error.
- **Classify sends a real request,** exactly as `showcase.js` does: `canvas.toBlob` makes a PNG,
  which goes into `FormData` under the field `file`, sent by `fetch(API_URL, { method: 'POST' })`.
  Don't fake it.
- **Showing the steps:** the page **also** repeats `image_to_pixels` in the browser (grayscale,
  invert, bounding box, fit, center of mass) only so it can show the images in between. The
  prediction shown is always the server's answer.
- **Before the first classification,** each step's visual shows: "Draw a digit above and press
  Classify image to see your own numbers here." The code and explanation are visible from the
  start.
- **Steps:** a rail with Previous and Next. Each step shows four things:
  - **where** it runs: *browser*, *server · Python* or *server · C++*, marked *once* or *per
    request*
  - the file and function
  - a quoted code listing with the key lines highlighted
  - a visual filled with the user's own data

| # | Step | Where | Visual must show |
|---|---|---|---|
| 1 | Server starts | server · Python, once | Module-level code runs at import: `DigitModel` is created once, the model loads once, and the CORS middleware is set up |
| 2 | cnn_load | server · C++, once | `new Cnn`, then `load("cnn.bin")`, with the handle returned to Python. On failure it returns null, and `cnn_last_error` explains why. |
| 3 | Click | browser | the click handler in `showcase.js` and what it calls |
| 4 | Canvas to PNG | browser | raw canvas size (`280·280·4` bytes) vs the user's actual PNG size, and the PNG itself |
| 5 | Send it | browser | the actual multipart HTTP request as text: method, path, the **real host**, the boundary, the part header for `file` and the blob size. The CORS paragraph depends on the address (see below the table). |
| 6 | FastAPI | server · Python | routing to `predict`, `UploadFile`, `await file.read()`, and that a missing field gives 422 before the code runs |
| 7 | Decode | server · Python | the grayscale image, its mean brightness, and whether it was inverted |
| 8 | Crop, fit, center | server · Python | the bounding-box crop, the 20×20 fit and the 28×28 result, with the center of mass marked |
| 9 | Into C++ | server · Python | the 784 floats as a `ctypes` array, and the declared `argtypes`/`restype` |
| 10 | cnn_predict | server · C++ | copying into a `(1, 784)` Tensor, `normalize` with 0.1307/0.3081, and the forward pass with grad off. Returns 0 or −1. |
| 11 | Cnn::forward | server · C++ | the shape flow, from `mnist_cnn_model.h`: `(1, 784)` → `(1, 1, 28, 28)` → conv 3×3 stride 2 → `(1, 8, 14, 14)` → relu → conv 3×3 stride 2 → `(1, 16, 7, 7)` → relu → flatten `(1, 784)` → `(1, 128)` → relu → `(1, 10)` logits |
| 12 | Inside a conv | server · C++ | `Conv2d::forward` for conv1 on this image: the im2col matrix size, the weight matrix size and the matmul shapes. Link to `#conv`. |
| 13 | Softmax | server · Python | the user's 10 real logits → `exp(l − max) / sum` → probabilities that add up to 1 |
| 14 | Response | server · Python | the actual JSON returned |
| 15 | Read the answer | browser | `response.json()`, then the `toRanked` sort, then the ranked list |
| 16 | Draw the bars | browser | `renderResults`, and the bars drawn from the user's own result |

For step 5, compare `new URL(API_URL, location.href).origin` with `location.origin`:

- **Same origin (deployed):** FastAPI serves both the page and the API, so the browser applies
  no CORS rules. Explain that this differs during development: Vite on 5173 and uvicorn on
  8000.
- **Different origin (development):** a different port is a different origin. A POST of form
  data is a "simple" request, so there's no preflight. The browser sends it, and lets the page
  read the response only if it carries `Access-Control-Allow-Origin`.

- **"When something goes wrong":** a table with columns for what happened, where it stops and
  what the page shows:

  | What happened | Where it stops | What the page shows |
  |---|---|---|
  | blank canvas | `getbbox()` finds no ink → `ValueError` → 400 | "no digit found in the image" |
  | a file that isn't an image | `Image.open` fails → 400 | "the upload is not an image" |
  | the form field isn't named `file` | FastAPI answers 422 before `predict` runs | "Request failed: 422" |
  | the server isn't running | `fetch` throws | "Failed to fetch" |
  | a Python bug, or `cnn_predict` returns −1 | unhandled exception → 500 **without the CORS header** | "Failed to fetch", because the browser won't let the page read the response |

  Check the messages against `digit_model.py` and `showcase.js`.

---

## Build order

Work in phases. After each one, run `npm run build` in `web/` and check the page in
`npm run dev`.

1. **Shell:** `library.html` with all ten empty sections, `library.css` with tokens and layout,
   routing, the navbar, the `vite.config.js` entry and the navbar link.
   *Check:* every sidebar link switches views. Reloading on `#conv` opens Conv with the navbar
   visible.
2. Overview and Tensor.
3. Ops, with the gradient check on every op.
4. Autograd.
5. Layers and Optimizers.
6. Conv, both tabs.
7. Training and the App page.
8. **The request walkthrough.** It needs the backend:
   1. Build `cnn_api` and train `cnn.bin`.
   2. Start the API: `cd app` and run `python -m uvicorn server:app --port 8000`.
   3. Start the site: `npm run dev` in `web/`.
9. **Polish:** phone width, keyboard, reduced motion, and one full read-through of all the text
   for accuracy against the code.

## Acceptance checks

- `npm run build` succeeds, and `web/dist/library.html` exists.
- No console errors on any view. Check in a phone-width viewport too.
- At 375 px wide, no view scrolls horizontally.
- Every widget works with the keyboard alone.
- **Number checks:**
  - Conv tab 1 ends with `[[16, 18], [22, 24]]` and `[[32, 36], [44, 48]]`.
  - On the Ops page, the gradient check agrees with the green value for every op.
  - The embedding backward with ids `[2, 0, 2]` gives row 2 twice the gradient of row 0.
  - Adam vs SGD after step 1: SGD `a = 0.1, b = 0.99991`; Adam `a = 0.9, b = 0.9`.
  - LayerNorm with gamma 1 and beta 0 gives rows with mean 0 and spread about 1.
- **Request walkthrough:**
  - With the server running, drawing a digit and pressing Classify fills all 16 steps with the
    user's data, and the prediction matches the demo page for the same drawing.
  - With the server stopped, the status line shows the error and the page stays usable.
- **Code excerpts:** every one matches its source file, apart from marked trims.
- **Final report:** list every place where the code disagreed with this spec, and how you
  resolved it.
