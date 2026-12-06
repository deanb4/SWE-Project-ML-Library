# Conventions for every test file

Every spec in this folder follows these rules. Read this file before implementing any of them.

## Framework

- Use **GoogleTest 1.17.0** only. Don't add a second test framework, a homemade assert macro
  or a `main()`. `GTest::gtest_main` provides `main`.
- All three test files compile into **one executable, `test_function`**. Each file defines its
  own helpers inside an **anonymous namespace** (`namespace { ... }`). Several files define
  functions with the same name (`make_tensor`, `to_vector`, `grad_of`), and without the
  anonymous namespace they would collide at link time.
- Files include `<gtest/gtest.h>` first, then standard headers, then `"mllib/..."` headers.

## Test names

- Name tests `Suite.TestName`, both in UpperCamelCase. The suite is the op or class under test,
  for example `Add`, `Matmul`, `Backward`, `GradCheck` or `EmbeddingTest`.
- The test name says what behavior is checked, such as `IntegerDivisionTruncatesTowardZero`
  or `TokenIdEqualToVocabSizeThrowsOutOfRange`. Never `Test1` or `Works`.
- Use exactly the suite and test names in the specs. The definition of done checks them.

## Expected values

- **Work out every expected value by hand.** Never compute one by calling the code under test.
  When the arithmetic isn't obvious, write it in a comment above the check.
- Choose inputs so that results are exact in floating point: small integers, halves and
  quarters. Then whole results can be compared exactly.
- Choose inputs that expose likely mistakes:
  - non-square matrices, so swapped dimensions fail
  - `b - a` as well as `a - b`, so swapped operands fail
  - distinct weights per position, so each gradient element can be told apart
  - a non-integer mean, so integer truncation fails
- When a check deliberately leaves a case out, say why in a comment. For example, integer
  division by zero isn't tested, as the `Div` section of `test_function.md` explains.

## Assertions

| Situation | Assertion |
|---|---|
| A whole result whose values are exactly representable | `EXPECT_EQ(to_vector<T>(out), (std::vector<T>{...}))` |
| One float result that isn't exact, such as `2.0f / 6.0f` or `1 - 0.1*3` | `EXPECT_FLOAT_EQ(actual, expected)` |
| Approximate math (square roots, epsilons, finite differences, long sums) | `EXPECT_NEAR(actual, expected, tol)` with the tolerance the spec gives |
| A size or count that later lines index into | `ASSERT_EQ`, so a wrong size stops the test before it reads past the end |
| An expected error | `EXPECT_THROW(expr, ExactType)` with the type the spec names |
| An error whose type depends on the platform | `EXPECT_ANY_THROW(expr)`, only where the spec says so |
| The same check repeated over several dtypes | A templated helper that starts with `SCOPED_TRACE(name)`, so a failure says which dtype |

Wrap a braced vector in parentheses inside a macro: `EXPECT_EQ(v, (std::vector<float>{1, 2}))`.
The commas inside braces would otherwise split the macro arguments.

## Library API the tests use

All of this is declared in `include/mllib/`. Tests only call it. They never change it.

```cpp
// types.h
enum class Device { CPU, GPU };
enum class Dtype  { FLOAT64, FLOAT32, INT64, INT32, INT16, INT8, UINT8, BOOL };
size_t dtype_size(Dtype);            // BOOL is 1 byte, so tests build BOOL tensors from uint8_t

// storage.h
Storage(size_t nbytes, Device device = Device::CPU);
void* Storage::get_ptr() const;

// tensor.h
Tensor(std::shared_ptr<Storage> data, std::vector<int64_t> shape,
       Device device = Device::CPU, bool requires_grad = false, Dtype dtype = Dtype::FLOAT32);
const std::vector<int64_t>& get_shape() const;   // {} is a 0-dimensional (scalar) tensor
Dtype  get_dtype() const;        Device get_device() const;
bool   get_requires_grad() const;
std::shared_ptr<Storage>  get_data() const;      // copies of a Tensor share this
std::shared_ptr<Tensor>   get_grad() const;      // nullptr until backward reaches it
std::shared_ptr<Function> get_grad_fn() const;   // nullptr for leaves, or when grad is disabled
size_t num_elements() const;
void   backward();                               // the tensor must hold exactly one element

// function.h: the ops are NON-static members, so a test needs an instance:
//     Function F{"test", {}, nullptr};
Tensor add(a, b);  sub(a, b);  mul(a, b);  div(a, b);   // element-wise, same shape and dtype
Tensor matmul(a, b);                                     // 2-D only, (M,K) @ (K,N) -> (M,N)
Tensor sum(a);  mean(a);                                 // reduce everything, result shape {1}
Tensor relu(a);
Tensor reshape(a, std::vector<int64_t> shape);           // one dimension may be -1
Tensor transpose(a, int dim0, int dim1);                 // negative dims count from the end

// autograd.h
static bool Autograd::is_grad_enabled();
static void Autograd::set_grad_enabled(bool);

// Layers (each derives from Module; parameters() returns Tensors that share the layer's storage)
Embedding(size_t vocab_size, size_t embed_dim);                         // params: {table}
Conv2d(size_t in_channels, size_t out_channels, size_t kernel_size,
       int stride, int padding);                                        // params: {weight, bias}
LayerNorm(size_t dim, double eps = 1e-5);                               // params: {gamma, beta}
Linear(size_t in_features, size_t out_features);                        // params: {weight, bias}
Sequential::add(std::shared_ptr<Module>);
Tensor Module::forward(const Tensor&) const;
std::vector<Tensor> Module::parameters() const;

// optimizer.h
SGD(std::vector<Tensor> params, float lr);  void step();  void zero_grad();

// data.h
explicit TextDataset(const std::string& path);
size_t vocab_size() const;  const std::string& vocabulary() const;
Tensor encode(const std::string&) const;  std::string decode(const Tensor&) const;
std::pair<Tensor, Tensor> get_batch(size_t batch_size, size_t block_size) const;
```

Which exception to expect:

- `Function` ops throw `std::runtime_error`, and so does `Tensor::backward`.
- Layers and `TextDataset` throw:
  - `std::invalid_argument` for a bad constructor argument or a bad input shape or dtype
  - `std::out_of_range` for an id or character that isn't in the table

## Shared helpers

Every test file defines these inside its anonymous namespace.

**`make_tensor<T>(values, shape, dtype, requires_grad = false) -> Tensor`**

Allocates `Storage(values.size() * sizeof(T), Device::CPU)` and copies the values in with
`memcpy`, skipping the copy when there are none. It returns
`Tensor(storage, std::move(shape), Device::CPU, requires_grad, dtype)`.

The copy in `test_function.cpp` also validates its arguments, so that a typo in a test fails
loudly instead of reading garbage. It computes `n` as the product of the shape, which is 1 for
`{}`, and allocates `n * sizeof(T)`. It throws `std::invalid_argument` in two cases:

- `"make_tensor: number of values does not match shape"` when `values.size() != n`
- `"make_tensor: C++ type does not match dtype"` when `sizeof(T) != dtype_size(dtype)`

`test_autograd.cpp` and `test_nn.cpp` use the short version without these checks.

**`to_vector<T>(const Tensor& t) -> std::vector<T>`**

Copies `t.num_elements()` values of type `T` out of `t.get_data()->get_ptr()`, so a whole result
can be compared in one `EXPECT_EQ`.

**`grad_of(const Tensor& t) -> std::vector<float>`**

Returns `to_vector<float>(*t.get_grad())`. It throws
`std::runtime_error("grad_of: tensor has no grad")` when the grad is `nullptr`, so the test
fails cleanly instead of crashing. `test_autograd.cpp` and `test_nn.cpp` define it.
`test_function.cpp` has its own variant, `embedding_grad`.

**Calling ops**

`test_function.cpp` calls ops through a fixture member `F`. The other two files declare one
file-scope `Function F{"test", {}, nullptr};` inside the anonymous namespace.
