# Spec 4: tests/test_nn.cpp

**Produces:** `tests/test_nn.cpp`, which has **14 tests**.

**Covers:** the building blocks of a neural network: the `relu` op, the `Linear` layer and the
`SGD` optimizer.

Follow [conventions.md](conventions.md).

## File layout

1. A one-line header comment saying the file tests relu, the Linear layer and the SGD optimizer.
2. Includes:
   - `<gtest/gtest.h>`
   - `<cstring> <stdexcept> <vector>`
   - the mllib headers `function.h`, `linear.h`, `optimizer.h`, `storage.h` and `tensor.h`
3. One anonymous namespace holding the helpers, then three banner-separated sections: relu,
   Linear and SGD.
4. All tests are plain `TEST(Suite, Name)`. They call ops through the file-scope `F`.

## Helpers (anonymous namespace)

- `make_tensor` (the short version), `to_vector` and `grad_of`, as in conventions.md.
- **`set_values(const Tensor& t, const std::vector<float>& values)`** copies the floats into the
  tensor's storage with `memcpy`. It gives a `Linear` layer known weights. This works because
  `parameters()` returns tensors that share the layer's storage.
- `Function F{"test", {}, nullptr};`, at file scope.

## What the API does

- **`relu`:** `max(0, x)` element-wise, for floating-point dtypes only. Its gradient is 1 where
  the input is greater than 0, and **0 where the input is exactly 0**.
- **`Linear(in, out)`:**
  - `parameters()[0]` is the weight, with shape `{in, out}`.
  - `parameters()[1]` is the bias, with shape `{1, out}`, and it starts at zero.
  - `forward(x) = x @ W + b`, with `b` added to every row.
  - `x` must be 2-D.
- **`SGD(params, lr)`:**
  - `step()` does `w -= lr · grad` for every parameter that has a grad, and skips the rest.
  - `zero_grad()` sets every grad back to `nullptr`.

---

## relu

| Test | Input / call | Expected |
|---|---|---|
| `Relu.ZeroesNegativesAndKeepsPositives` | FLOAT32 `{-2, -0.5, 0, 0.5, 3}` | `{0, 0, 0, 0.5, 3}` |
| `Relu.KeepsShapeAndFloat64` | FLOAT64 `{-1, 2, -3, 4}` shape `{2,2}` | shape `{2,2}`, `{0, 2, 0, 4}` |
| `Relu.IntegerTensorThrows` | INT32 `{1, -1}` | `std::runtime_error` |
| `Relu.GradientPassesOnlyWhereInputWasPositive` | `a = {-2, 0, 1, 3}` rg; `w = {10, 20, 30, 40}`; `sum(relu(a) * w).backward()` | `grad_of(a) == {0, 0, 30, 40}`. The gradient at exactly 0 is 0. The weights are all different, so each position can be identified. |

## Linear

| Test | Input / call | Expected |
|---|---|---|
| `Linear.ParametersHaveExpectedShapes` | `Linear(2, 3)` | `ASSERT_EQ` 2 params; weight `{2,3}`, bias `{1,3}`; both `requires_grad` |
| `Linear.BiasStartsAtZero` | `Linear(4, 3)` | bias exactly `{0, 0, 0}` |
| `Linear.ForwardComputesInputTimesWeightPlusBias` | `Linear(2, 3)`; `W = {1,2,3, 4,5,6}`; `b = {0.5, -1, 2}` (set with `set_values`); `x` = the 2×2 identity | shape `{2,3}`, `{1.5, 1, 5, 4.5, 4, 8}`. The identity input picks out the rows of `W`, so each output row is a row of `W` plus `b`. |
| `Linear.BackwardGivesWeightAndBiasGradients` | `Linear(2, 3)` with its random initial weights; `x = {1,2, 3,4}` `(2×2)`, not rg; `sum(forward(x)).backward()` | weight grad `{4,4,4, 6,6,6}`; bias grad `{2,2,2}` |
| `Linear.NonMatrixInputThrows` | `Linear(2, 3)`, `x` shape `{2}` | `std::invalid_argument` |
| `Linear.ZeroSizeThrows` | `Linear(0, 3)`, then `Linear(2, 0)` | both throw `std::invalid_argument` |

Working for `Linear.BackwardGivesWeightAndBiasGradients`, to go in a comment: `dW = xᵀ @ ones`,
so `dW[i][j]` is the sum of column `i` of `x`, which is 4 and 6. `db[j]` is the number of rows,
which is 2. The weight values don't appear in either gradient, so random weights are fine.

## SGD

| Test | Setup | Expected |
|---|---|---|
| `SGD.StepMovesAgainstTheGradient` | `w = {1, 2}` rg; `c = {3, 4}`; `SGD({w}, 0.1f)`; `sum(w * c).backward()`; `step()` | The grad is `c`, so `w - 0.1·c = {0.7, 1.6}`. Check with `EXPECT_FLOAT_EQ`, because 0.7 and 1.6 aren't exact in float. |
| `SGD.ZeroGradClearsGrads` | `w = {1, 2}` rg; `SGD({w}, 0.1f)`; `sum(w * w).backward()` | `ASSERT_NE` grad `nullptr`; after `zero_grad()` the grad is `nullptr` |
| `SGD.ParameterWithoutGradIsUnchanged` | `w = {1, 2}` rg; `SGD({w}, 0.1f)`; `step()` with no backward | `w` is still exactly `{1, 2}`, and `step` didn't crash on the missing grad |
| `SGD.StepUpdatesTheLayersOwnWeights` | `Linear(2, 1)`; `W = {1, 1}`; `SGD(layer.parameters(), 0.5f)`; `x = {1, 2}` shape `{1,2}`; `sum(forward(x)).backward()`; `step()` | `W == {0.5, 0}` and `b == {-0.5}`, exactly |

Working for `SGD.StepUpdatesTheLayersOwnWeights`, to go in a comment: `dW = [[1],[2]]` and
`db = [[1]]`. So `W = {1 - 0.5·1, 1 - 0.5·2} = {0.5, 0}` and `b = 0 - 0.5·1 = -0.5`. This shows
that the copies SGD gets from `parameters()` write to the layer's real storage.
