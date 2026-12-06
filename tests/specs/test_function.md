# Spec 2: tests/test_function.cpp

**Produces:** `tests/test_function.cpp`, which has **79 tests**.

**Covers:**

- the forward pass of the `Function` tensor ops: `add`, `sub`, `mul`, `div`, `matmul`, `sum`, `mean`
- the `Embedding`, `Conv2d` and `LayerNorm` layers
- `TextDataset`

Follow [conventions.md](conventions.md).

## File layout

1. A two-line header comment. It says what the file tests and that every expected value was
   worked out by hand, never by calling the code under test.
2. Includes:
   - `<gtest/gtest.h>`
   - `<cmath> <cstdint> <cstring> <numeric> <stdexcept> <string> <vector> <limits> <fstream> <type_traits>`
   - the mllib headers `function.h`, `embedding.h`, `conv2d.h`, `data.h`, `module.h`,
     `storage.h`, `tensor.h`, `layernorm.h` and `sequential.h`
3. Sections in this order, each under a banner comment (`// ----` line, title, `// ----` line):
   1. Helpers
   2. add, sub, mul, div
   3. matmul
   4. sum
   5. mean
   6. Embedding
   7. Conv2d
   8. LayerNorm
   9. TextDataset

   A section that needs its own helpers opens a new anonymous namespace just before its tests.

## Helpers (anonymous namespace at the top)

- **`make_tensor`**: the validating version described in conventions.md.
- **`to_vector`**: as in conventions.md.
- **`error_message(fn) -> std::string`**: runs `fn`, catches `std::runtime_error` and returns
  `e.what()`. If nothing is thrown it returns `""`. It's used to check exact error text.
- **The `FunctionTest` fixture**: derives from `::testing::Test` and has a protected member
  `Function F{"test", {}, nullptr};`. The ops are non-static members, so every test needs an
  instance to call them on.
- **Suite aliases**: `using Add = FunctionTest;`, and the same for `Sub`, `Mul`, `Div`,
  `Elementwise`, `Matmul`, `Sum` and `Mean`. They make ctest print `Add.Float32Values` rather
  than `FunctionTest.AddFloat32Values`. The tests in sections 2 to 5 use `TEST_F(<Alias>, Name)`.
- **Element-wise inputs**: `const std::vector<float> kA = {6, 8, 10, 12};` and
  `kB = {2, 4, 5, 3};`. They're chosen so that `a+b`, `a-b`, `a*b` and `a/b` are all exact.
- **Per-dtype helpers**: `expect_add_values<T>`, `expect_matmul_values<T>` and
  `expect_sum_values<T>`, each taking `(Function& F, Dtype dtype, const char* name)`. Each one
  starts with `SCOPED_TRACE(name)`, builds the inputs below as type `T`, and checks two things:
  `out.get_dtype() == dtype` and the exact values. Each call exercises one case of the op's
  dtype `switch`.
  - add: `{6,8,10,12} + {2,4,5,3}` gives `{8,12,15,15}`, both of shape `{2,2}`.
  - matmul: `[[1,2],[3,4]] @ [[5,6],[7,8]]` gives `[[19,22],[43,50]]`. The largest value, 50,
    fits in INT8.
  - sum: `{1,2,3,4}` of shape `{2,2}` gives `{10}`.

"Every dtype" below means these seven, in this order: FLOAT64 (`double`), FLOAT32 (`float`),
INT64, INT32, INT16, INT8 and UINT8. The `name` string is the dtype name, such as `"FLOAT64"`.

---

## add, sub, mul, div

Unless a test says otherwise, `a = kA` and `b = kB`, both of shape `{2,2}` and FLOAT32.

| Test | Input / call | Expected |
|---|---|---|
| `Add.Float32Values` | `F.add(a, b)` | shape `{2,2}`, FLOAT32, CPU, exactly `{8,12,15,15}` |
| `Sub.Float32Values` | `F.sub(a, b)` | `{4,4,5,9}` |
| `Sub.ArgumentOrderMatters` | `F.sub(b, a)` | `{-4,-4,-5,-9}`, which catches swapped operands |
| `Mul.Float32Values` | `F.mul(a, b)` | `{12,32,50,36}` |
| `Div.Float32Values` | `F.div(a, b)` | `{3,2,2,4}` |
| `Div.ArgumentOrderMatters` | `F.div(b, a)` | `ASSERT_EQ` size 4, then `EXPECT_FLOAT_EQ` for each value: `2.0f/6.0f`, `0.5f`, `0.5f`, `0.25f` |
| `Div.IntegerDivisionTruncatesTowardZero` | INT32 `{7,-7} / {2,2}`, shape `{2}` | `{3,-3}`. C++ truncates toward zero; floor division would give `-4`. |
| `Div.FloatDivisionByZeroGivesInfAndNaN` | FLOAT32 `{1,-1,0} / {0,0,0}`, shape `{3}` | `ASSERT_EQ` size 3, then `out[0]` is +inf (`std::isinf` and `> 0`), `out[1]` is -inf, and `out[2]` is NaN (`std::isnan`) |

After the `Div` tests, add a comment and **no test** for integer division by zero. It's a
hardware fault, not an exception, and it would crash the whole test run. Decide how `div` should
handle it first.

| Test | Input / call | Expected |
|---|---|---|
| `Add.EveryDtype` | `expect_add_values<T>` for every dtype | dtype preserved, `{8,12,15,15}` |
| `Add.ThreeDimensionalShapeIsPreserved` | `t` = 1, 2, …, 24 (use `std::iota`), shape `{2,3,4}`; `F.add(t, t)` | shape `{2,3,4}`, values `2, 4, …, 48` (element `i` is `2*(i+1)`) |
| `Add.ZeroDimensionalTensor` | `{5}` + `{3}`, both of shape `{}` | `get_shape().empty()`, values `{8}` |
| `Add.RequiresGradPropagates` | `tracked` = kA with `requires_grad = true`; `untracked` = kB with `false` | `add(tracked, untracked)` and `add(untracked, tracked)` require grad; `add(untracked, untracked)` doesn't |
| `Add.InputsAreNotModified` | `F.add(a, b)`, result ignored | `a` still equals `kA` and `b` still equals `kB` |
| `Elementwise.ShapeMismatchErrorNamesTheOp` | `a` = `{1,2,3,4}` shape `{2,2}`; `b` = the same values, shape `{4}` | `error_message` of add, sub, mul and div gives **exactly** `"add: shape mismatch"`, `"sub: shape mismatch"`, `"mul: shape mismatch"` and `"div: shape mismatch"` |
| `Elementwise.DtypeMismatchErrorNamesTheOp` | FLOAT32 `{1,2}` and FLOAT64 `{1,2}`, both shape `{2}` | exactly `"add: dtype mismatch"`, `"sub: dtype mismatch"`, `"mul: dtype mismatch"` and `"div: dtype mismatch"` |
| `Elementwise.BoolTensorsThrow` | BOOL `{1,0}` built from `uint8_t`, shape `{2}`; each op called on `(t, t)` | all four throw `std::runtime_error` |

## matmul

| Test | Input / call | Expected |
|---|---|---|
| `Matmul.NonSquareValuesAndShape` | `(2×3)` = 1 to 6 row-major, `@` `(3×4)` = 1 to 12 row-major | shape `{2,4}`, FLOAT32, `{38,44,50,56, 83,98,113,128}`. Inputs are non-square on purpose: a square test still passes when M and N are swapped. Row 0 is `1·1+2·5+3·9 = 38`, `1·2+2·6+3·10 = 44`, and so on. |
| `Matmul.IdentityLeavesMatrixUnchanged` | `(2×3)` = 1 to 6, `@` the 3×3 identity | shape `{2,3}`, the same values |
| `Matmul.OneByOne` | `{3}` @ `{4}`, both shape `{1,1}` | `{12}` |
| `Matmul.EveryDtype` | `expect_matmul_values<T>` for every dtype | dtype preserved, `{19,22,43,50}` |
| `Matmul.InnerDimensionMismatchThrows` | `(2×3) @ (2×3)` | `std::runtime_error` |
| `Matmul.NonMatrixInputThrows` | `vec` shape `{3}` @ `column` shape `{3,1}`; then `cube` shape `{2,2,2}` @ `cube` | both throw `std::runtime_error` |
| `Matmul.DtypeMismatchThrows` | FLOAT32 `(2×2)` @ FLOAT64 `(2×2)` | `std::runtime_error` |
| `Matmul.BoolTensorsThrow` | BOOL `{1,0,0,1}` shape `{2,2}`, `t @ t` | `std::runtime_error` |
| `Matmul.RequiresGradPropagates` | `{1,2,3,4}` `(2×2)`, one tracked and one untracked | same pattern as `Add.RequiresGradPropagates` |

## sum

`sum` reduces every element and returns shape `{1}`.

| Test | Input / call | Expected |
|---|---|---|
| `Sum.Float32Values` | `{1,2,3,4}` shape `{2,2}` | shape `{1}`, FLOAT32, `{10}` |
| `Sum.SingleElement` | `{5}` shape `{1}` | `{5}` |
| `Sum.NegativeValues` | `{-1,-2,3}` shape `{3}` | `{0}` |
| `Sum.ThreeDimensionalSumsEverything` | 1 to 24, shape `{2,3,4}` | `{300}` |
| `Sum.EveryDtype` | `expect_sum_values<T>` for every dtype | dtype preserved, `{10}` |
| `Sum.EmptyTensorThrows` | values `{}`, shape `{0}` | `std::runtime_error` |
| `Sum.BoolTensorThrows` | BOOL `{1,0}` | `std::runtime_error` |
| `Sum.RequiresGradPropagates` | `sum` of kA with `requires_grad` true, then false | `true`, then `false` |
| `Sum.Float32LargeInputStaysAccurate` | 10,000,000 copies of `0.1f`, shape `{10000000}` | `EXPECT_NEAR(result, 1'000'000.0f, 1.0f)` |

Comment on `Sum.Float32LargeInputStaysAccurate`: a float running total drifts far from 1,000,000,
because adding 0.1 to a large float loses digits. The implementation has to accumulate in
`double`.

## mean

`mean` reduces every element, returns shape `{1}`, and accepts floating-point dtypes only.

| Test | Input / call | Expected |
|---|---|---|
| `Mean.Float32Values` | `{1,2,3,4}` shape `{2,2}` | shape `{1}`, FLOAT32, `{2.5f}`. The answer is deliberately not a whole number, so integer truncation would be caught. |
| `Mean.Float64Values` | the same values as `double` | FLOAT64, `{2.5}` |
| `Mean.NegativeValues` | `{-3,-1}` | `{-2}` |
| `Mean.ThreeDimensionalAveragesEverything` | 1 to 24, shape `{2,3,4}` | `{12.5f}`, which is 300 / 24 |
| `Mean.IntegerDtypesThrow` | `{1,2}` shape `{2}` as INT64, INT32, INT16, INT8 and UINT8 | each throws `std::runtime_error` |
| `Mean.EmptyTensorThrows` | shape `{0}` | `std::runtime_error` |
| `Mean.BoolTensorThrows` | BOOL `{1,0}` | `std::runtime_error` |
| `Mean.RequiresGradPropagates` | as in `Sum.RequiresGradPropagates` | `true`, then `false` |
| `Mean.Float32LargeInputStaysAccurate` | 10,000,000 copies of `0.1f` | `EXPECT_NEAR(result, 0.1f, 1e-6f)`. With a float running total the result is about 0.1088. |

---

## Embedding

**Section helpers** (a new anonymous namespace):

- **`kEmbeddingWeights`**: a 4×3 table, row-major. Token `t` has the row `{10(t+1), 10(t+1)+1, 10(t+1)+2}`, so each output row shows which token produced it:
  ```
  token 0: 10, 11, 12
  token 1: 20, 21, 22
  token 2: 30, 31, 32
  token 3: 40, 41, 42
  ```
- **`set_embedding_weights(Embedding&, const std::vector<float>&)`**: the constructor fills the
  table with random values, so this helper copies known values in with `memcpy` through
  `parameters()[0]`'s storage. It throws
  `std::invalid_argument("set_embedding_weights: value count does not match table size")` unless
  there's exactly one parameter and the counts match.
- **`embedding_grad(const Tensor&) -> std::vector<float>`**: the same as `grad_of`. It throws
  `std::runtime_error("embedding_grad: tensor has no grad")` when the grad is `nullptr`.
- **An empty fixture `class EmbeddingTest : public ::testing::Test {};`**. Every test in this
  section is `TEST_F(EmbeddingTest, ...)`.

Every test uses `Embedding(/*vocab_size=*/4, /*embed_dim=*/3)`. Wherever values are checked,
`set_embedding_weights(embedding, kEmbeddingWeights)` comes first.

| Test | Input / call | Expected |
|---|---|---|
| `SequenceInputLooksUpRowsAndSupportsRepeatedIds` | INT64 ids `{2,0,2}` shape `{3}` | shape `{3,3}`, FLOAT32, CPU, `{30,31,32, 10,11,12, 30,31,32}`. Token 2 is repeated on purpose, and its row appears at both positions. |
| `BatchedInputHasShapeBatchTimeEmbeddingDim` | INT64 ids `{3,0,2,1}` shape `{2,2}` | shape `{2,2,3}`, FLOAT32, `{40,41,42, 10,11,12, 30,31,32, 20,21,22}` |
| `ParametersReturnsTheLearnableTable` | **Before setting any weights:** call `parameters()` twice | `ASSERT_EQ` size 1; shape `{4,3}`; `requires_grad` true; both calls return the same storage (`get_data().get()` equal). **Then** set the weights and look up INT64 id `{1}`, giving `{20,21,22}`, which proves writes through `parameters()` reach the layer. |
| `InheritsModule` | `std::is_base_of<Module, Embedding>::value`, then a `Sequential` with `add(std::make_shared<Embedding>(4, 3))` | true; `model.parameters()` has size 1 and shape `{4,3}` |
| `AcceptsSupportedIntegerTokenDtypes` | id `{1}` shape `{1}` as INT64, INT32, INT16, INT8 and UINT8 | each gives `{20,21,22}` |
| `RejectsBooleanTokenIds` | BOOL `{0,1}` | `std::invalid_argument` |
| `NegativeTokenIdThrowsOutOfRange` | INT64 `{-1}` | `std::out_of_range` |
| `TokenIdEqualToVocabSizeThrowsOutOfRange` | INT64 `{4}` | `std::out_of_range`, which tests the off-by-one boundary |
| `RejectsNonIntegerTokenIds` | FLOAT32 `{0,1}` | `std::invalid_argument` |
| `RejectsInputRankOtherThanOneOrTwo` | INT64 `{0,1}` shape `{1,1,2}` | `std::invalid_argument` |
| `BackwardAccumulatesRepeatedTokenRows` | Random weights are fine here. INT64 ids `{2,0,2}`; a local `Function F{"test", {}, nullptr};`; `F.sum(embedding.forward(ids)).backward()` | `embedding_grad(parameters()[0])` is `{1,1,1, 0,0,0, 2,2,2, 0,0,0}`. Token 2 is used twice, so its row gets 2. Backward must add with `+=`, not assign with `=`. |

## Conv2d

**Section helper:** an empty fixture `class Conv2dTest : public ::testing::Test {};` in a new
anonymous namespace. Every test is `TEST_F(Conv2dTest, ...)`.

The constructor is `Conv2d(in_channels, out_channels, kernel_size, stride, padding)`. Use
`/*name=*/` comments on the arguments in the shape tests. Write the constructor error checks as
`EXPECT_THROW((void)Conv2d(...), std::invalid_argument)`.

| Test | Input / call | Expected |
|---|---|---|
| `WeightAndBiasHaveExpectedShapes` | `Conv2d(10, 5, 3, 1, 0)` | `ASSERT_EQ` 2 params. Weight shape is `{5,10,3,3}` (out, in, k, k); bias shape is `{5}`. Both are FLOAT32, CPU and `requires_grad`. The bias is exactly `{0,0,0,0,0}`. |
| `ParameterCountMatchesFormula` | Each case in its own `{ }` block, with `ASSERT_EQ` 2 params first. Count = `out·in·k² + out`. | `Conv2d(3,5,3,1,0)`: `5·3·3·3 + 5 = 140`. `Conv2d(2,4,1,2,1)`: `4·2·1·1 + 4 = 12`. |
| `ParametersReturnsWeightAndBiasSharingTheirStorage` | `Conv2d(2,3,1,1,0)`, `parameters()` called twice (`first`, `second`) | Shapes are `{3,2,1,1}` and `{3}`. Weight storage pointers are equal, and so are bias storage pointers. Write `7.0f` into `first[1]`'s element 1 through `get_ptr()`; `to_vector<float>(second[1])[1]` is then `7.0f` (`EXPECT_FLOAT_EQ`). This shows the copies share the data rather than each holding a detached copy. |
| `RejectsZeroInputChannels` | `Conv2d(0,2,3,1,0)` | `std::invalid_argument` |
| `RejectsZeroOutputChannels` | `Conv2d(2,0,3,1,0)` | `std::invalid_argument` |
| `RejectsZeroKernelSize` | `Conv2d(2,3,0,1,0)` | `std::invalid_argument` |
| `RejectsNonPositiveStride` | stride `0`, then stride `-1` | both throw `std::invalid_argument` |
| `RejectsNegativePadding` | padding `-1` | `std::invalid_argument` |
| `RejectsUnrepresentableOrOverflowingDimensions` | `in_channels = std::numeric_limits<size_t>::max()` | `EXPECT_ANY_THROW` |

For the last test, add a comment explaining the `EXPECT_ANY_THROW`. Depending on the platform's
width, the error is `invalid_argument` (the dimension can't be represented) or `overflow_error`
(a size calculation overflows).

## LayerNorm

The tests are plain `TEST(LayerNormTest, ...)`, with no fixture. The constructor is
`LayerNorm(dim, eps = 1e-5)` and the parameters are `{gamma, beta}`. The layer normalizes the
last dimension using the **population** variance (dividing by N):
`y = gamma · (x - mean) / sqrt(var + eps) + beta`.

| Test | Input / call | Expected |
|---|---|---|
| `ParametersHaveCorrectShapesAndInitialValues` | `LayerNorm(3)` | `ASSERT_EQ` 2 params; both shape `{3}`; gamma exactly `{1,1,1}`; beta exactly `{0,0,0}`; both `requires_grad` |
| `NormalizesOneVector` | `LayerNorm(3)`, FLOAT32 `{1,2,3}` shape `{3}` | `ASSERT_EQ` shape `{3}` and size 3, then `EXPECT_NEAR` with tolerance 0.001 against `{-1.2247, 0, 1.2247}` |
| `NormalizesEachRowIndependently` | `LayerNorm(2)`, `{1,3, 2,6}` shape `{2,2}` | `ASSERT_EQ` shape and size 4. Each row is about `{-1, 1}` (tolerance 0.001). Row `[1,3]` has mean 2 and variance 1. Row `[2,6]` has mean 4, variance 4 and standard deviation 2. The two rows have different scales, which shows they're normalized separately. |
| `NormalizesLastDimensionOfThreeDimensionalInput` | `LayerNorm(2)`, `{1,3, 2,6, 4,8, 5,9}` shape `{2,2,2}` | shape `{2,2,2}`, `ASSERT_EQ` size 8; loop over the pairs, each about `{-1, 1}` (tolerance 0.001) |
| `SupportsFloat64Input` | `LayerNorm(3)`, `double` `{1,2,3}` | dtype FLOAT64; about `{-1.2247, 0, 1.2247}` (tolerance 0.001) |
| `ConstantInputDoesNotDivideByZero` | `LayerNorm(3)`, `{5,5,5}` | every value is `std::isfinite` and about 0 (tolerance 0.001). The variance is 0, and `eps` keeps the denominator nonzero. |
| `RejectsZeroDimension` | `LayerNorm(0)` | `std::invalid_argument` |
| `RejectsInvalidEpsilon` | `LayerNorm(3, 0.0)`, `LayerNorm(3, -0.1)`, `LayerNorm(3, quiet_NaN)` | each throws `std::invalid_argument` |
| `RejectsInputWithIncorrectLastDimension` | `LayerNorm(3)`, shape `{2,2}` | `std::invalid_argument` |
| `RejectsIntegerInput` | `LayerNorm(3)`, INT32 `{1,2,3}` | `std::invalid_argument` |
| `RejectsScalarInput` | `LayerNorm(1)`, `{5}` with shape `{}` | `std::invalid_argument` |
| `InheritsModule` | `std::is_base_of<Module, LayerNorm>`, then a `Sequential` with `LayerNorm(3)` | true; `model.parameters().size() == 2` |
| `BackwardGammaBetaAndInput` | see below | see below |

Working for `NormalizesOneVector`, to go in a comment: the mean is 2 and the variance is
`(1+0+1)/3 = 2/3`, so the standard deviation is `sqrt(2/3 + eps)`, about 0.8165. That makes the
output about `{-1.2247, 0, 1.2247}`.

**`BackwardGammaBetaAndInput`:**

- Setup:
  - `LayerNorm(3)`
  - `x` = FLOAT32 `{1,2,3}` with `requires_grad = true`
  - `w = {1,0,0}`
  - a local `Function F{"test", {}, nullptr}`
  - Run `F.sum(F.mul(layer.forward(x), w)).backward()`.
- Why the weights: `sum(LayerNorm(x))` doesn't depend on `x`, because the normalized values
  always sum to 0. A plain sum would give a zero gradient, and a broken backward would pass.
  With `w = {1,0,0}`, only the first normalized feature contributes.
- With `xhat` about `{-1.2247449, 0, 1.2247449}` and `dy = w`:
  - `dgamma = dy · xhat`, which is about `{-1.2247449, 0, 0}` (tolerance 0.001)
  - `dbeta = dy = {1, 0, 0}` (tolerance 1e-6)
  - `dx` is checked against a central finite difference. For each `i` in 0 to 2:
    1. Copy `base = {1,2,3}` and add `±h` to element `i`, with `h = 1e-3`.
    2. Compute the loss on fresh tensors that don't require grad.
    3. Check `EXPECT_NEAR(dx[i], (loss_plus - loss_minus) / (2h), 0.02)`. The tolerance is
       loose because this is FLOAT32.

## TextDataset

The tests are plain `TEST(TextDatasetTest, ...)`.

**Section helper:** `write_temp_text(const std::string& contents) -> std::string`, in a new
anonymous namespace. It writes the contents to `"mllib_textdataset_test.txt"` in the working
directory, opened with `std::ios::binary | std::ios::trunc`, and returns that path. If the file
can't be opened, it throws `std::runtime_error("could not write temp text dataset")`.

The vocabulary is the file's unique bytes **in byte order**, and the ids are `UINT8`.

| Test | Input / call | Expected |
|---|---|---|
| `BuildsCharVocabAndRoundTrips` | file `"aba"` | `vocab_size() == 2`; `vocabulary() == "ab"`; `encode("aba")` has shape `{3}`, is UINT8 and equals `{0,1,0}`; `decode(ids) == "aba"` |
| `BatchIsShiftedByOne` | file `"hello"`, `get_batch(2, 4)` | `x` and `y` both have shape `{2,4}`, and `x` is UINT8. With `full = encode("hello")`, for every `b` in 0..1 and `t` in 0..3: `x[b·4+t] == full[t]` and `y[b·4+t] == full[t+1]`. |
| `RejectsUnknownCharacterAndShortText` | file `"aa"` | `encode("b")` throws `std::out_of_range`. `get_batch(1, 2)` throws `std::invalid_argument`, because the text has length 2, which is less than T+1 = 3. `get_batch(0, 1)` throws `std::invalid_argument`, because the batch size is 0. |

Comment on `BatchIsShiftedByOne`: `"hello"` has length 5, and a window of T = 4 plus its one-step
shifted target needs 5 characters. So 0 is the only possible start, and the random batch comes
out the same every time.
