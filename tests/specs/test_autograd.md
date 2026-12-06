# Spec 3: tests/test_autograd.cpp

**Produces:** `tests/test_autograd.cpp`, which has **37 tests**.

**Covers:**

- the forward pass of `reshape` (its `-1` dimension) and `transpose`
- each op's backward, checked against values worked out by hand
- the autograd engine
- numerical gradient checks of every differentiable op

Follow [conventions.md](conventions.md).

## File layout

1. A header comment. It says what the file covers, and that the
   `Transpose`/`Reshape`/`Backward`/`Autograd` tests check hand-worked values while the
   `GradCheck` tests compare backward against a numerical estimate.
2. Includes:
   - `<gtest/gtest.h>`
   - `<algorithm> <cmath> <cstdint> <cstring> <functional> <random> <stdexcept> <string> <vector>`
   - the mllib headers `autograd.h`, `function.h`, `storage.h` and `tensor.h`
3. One anonymous namespace holding all the helpers, then the tests. Banner comments separate
   these sections:
   1. reshape, transpose (forward)
   2. Backward of each op, worked out by hand
   3. Engine
   4. Gradient checks (FLOAT64)
4. All tests are plain `TEST(Suite, Name)`. They call ops through the file-scope `F`.

## Helpers (anonymous namespace)

- `make_tensor` (the short version), `to_vector` and `grad_of`, as in conventions.md.
- `Function F{"test", {}, nullptr};`, at file scope.
- **`kCube`**: shape `(2,2,3)` with `a[b][i][j] = 100b + 10i + j`. Each value spells out its own
  index, so a wrong permutation is easy to read in a failure message.
  ```
  {0, 1, 2, 10, 11, 12, 100, 101, 102, 110, 111, 112}
  ```

### Gradient check machinery

- **`random_tensor(shape, double lo, double hi, unsigned seed, bool requires_grad = true)`**
  returns a FLOAT64 tensor filled from `std::mt19937(seed)` through
  `std::uniform_real_distribution<double>(lo, hi)`. Fixed seeds make every run identical.
- **`using Op = std::function<Tensor(const std::vector<Tensor>&)>;`**
- **`loss_value(op, inputs, w) -> double`** computes `sum(op(inputs) * w)` and returns it as a
  `double`.
- **`expect_gradients_match(const Op& op, const std::vector<Tensor>& inputs)`**:
  1. Build `w = random_tensor(op(inputs).get_shape(), -1.0, 1.0, 1234, false)`.
  2. Run `F.sum(F.mul(op(inputs), w)).backward()` once.
  3. Set `h = 1e-6`. For each input `i`, start with `SCOPED_TRACE("input " + i)` and
     `ASSERT_NE(inputs[i].get_grad(), nullptr)`, then read its autograd gradient. For each
     element `j`:
     - write `orig + h` into the input's own storage through `get_ptr()` and compute the loss
     - write `orig - h` and compute the loss again
     - restore `orig`
     - check `EXPECT_NEAR(autograd[j], (loss_plus - loss_minus) / (2h), 1e-6 * max(1, |numeric|)) << "element " << j`

  Comments to include:

  - **Why `w`:** with a plain sum every incoming gradient would be 1, so a backward that
    ignored `grad_output` would still pass.
  - **Why FLOAT64:** inputs must be FLOAT64 for the numerical estimate to be accurate. In
    float32, a central difference with `h = 1e-6` is all rounding noise.
  - **Why in place:** the input tensors keep their identity, so `op` reads the perturbed value.

---

## reshape, transpose (forward)

All inputs are FLOAT32.

| Test | Input / call | Expected |
|---|---|---|
| `Reshape.InfersMinusOneDimension` | `{1..6}` shape `{2,3}`, `reshape(a, {3, -1})` | shape `{3,2}`, values `{1,2,3,4,5,6}` (order unchanged) |
| `Transpose.TwoDimensionalValuesAndShape` | `[[1,2,3],[4,5,6]]`, `transpose(a, 0, 1)` | shape `{3,2}`, `{1,4,2,5,3,6}` |
| `Transpose.LastTwoDimsWithNegativeIndices` | `kCube`, `transpose(a, -2, -1)` | shape `{2,3,2}`, `{0,10,1,11,2,12, 100,110,101,111,102,112}`. Here `out[b][j][i] = a[b][i][j]`, so each 2×3 matrix is transposed and the batch dimension is untouched. |
| `Transpose.OuterDimsOfThreeDimensionalTensor` | `kCube`, `transpose(a, 0, 2)` | shape `{3,2,2}`, `{0,100,10,110, 1,101,11,111, 2,102,12,112}`, where `out[j][i][b] = a[b][i][j]` |
| `Transpose.TransposingTwiceGivesTheOriginal` | `transpose(transpose(kCube, 0, 2), 0, 2)` | the original shape, and values equal to `kCube` |
| `Transpose.SameDimTwiceIsACopy` | `transpose(kCube, 1, 1)` | the same shape, and values equal to `kCube` |
| `Transpose.OutputDoesNotShareStorage` | `[[1,2,3],[4,5,6]]`, `transpose(a, 0, 1)` | `EXPECT_NE(out.get_data(), a.get_data())`. Transpose returns a new buffer, not a view. |
| `Transpose.EveryDtypeIsCopiedByteForByte` | `{1..6}` shape `{2,3}` as INT8, INT64 and FLOAT64, each `transpose(t, 0, 1)` | each gives `{1,4,2,5,3,6}`. This covers the smallest and largest element sizes. |
| `Transpose.DimOutOfRangeThrows` | `transpose(kCube, 0, 3)`, `transpose(kCube, -4, 0)`, and `transpose(scalar, 0, 0)` where `scalar` is `{5}` with shape `{}` | each throws `std::runtime_error` |
| `Transpose.RequiresGradPropagates` | `{1,2,3,4}` `(2×2)`, tracked and untracked, `transpose(·, 0, 1)` | `true`, then `false` |

## Backward of each op, worked out by hand

All inputs are FLOAT32 and every gradient is exact, so every check is `EXPECT_EQ` on
`grad_of(...)`. Inputs marked "rg" have `requires_grad = true`.

| Test | Setup | Expected gradients |
|---|---|---|
| `Backward.AddPassesGradientToBothInputs` | `a = {1,2,3,4}`, `b = {5,6,7,8}`, both `(2×2)` rg; `sum(a + b).backward()` | `a`: `{1,1,1,1}`; `b`: `{1,1,1,1}` |
| `Backward.SubNegatesTheSecondInput` | `a = {1,2}`, `b = {3,4}`, both rg; `sum(a - b)` | `a`: `{1,1}`; `b`: `{-1,-1}` |
| `Backward.MulGivesEachInputTheOther` | `a = {1,2}`, `b = {3,4}`, both rg; `sum(a * b)` | `a`: `{3,4}`; `b`: `{1,2}` |
| `Backward.Div` | `a = {6,8}`, `b = {2,4}`, both rg; `sum(a / b)` | `a`: `1/b = {0.5, 0.25}`; `b`: `-a/b² = {-6/4, -8/16} = {-1.5, -0.5}` |
| `Backward.Matmul` | `A = [[1,2],[3,4]]`, `B = [[5,6],[7,8]]`, both rg; `sum(A @ B)` | `A`: `{11,15,11,15}`; `B`: `{4,4,6,6}` |
| `Backward.MeanSpreadsGradientEvenly` | `x = {1,2,3,4}` `(2×2)` rg; `mean(x).backward()` | `{0.25, 0.25, 0.25, 0.25}` |
| `Backward.ReshapeAndTransposeRestoreTheInputShape` | `x = {1..6}` shape `{6}` rg; `w = {10,20,30,40,50,60}` shape `{3,2}`; `y = transpose(reshape(x, {2, -1}), 0, 1)`; `sum(y * w)` | `ASSERT_EQ` grad shape `{6}`; values `{10,30,50,20,40,60}` |

Working to go in comments:

- **`Backward.Matmul`:** `dA = ones @ Bᵀ`, so every row is the row sums of `B`, `{11, 15}`.
  `dB = Aᵀ @ ones`, so row `k` is the sum of column `k` of `A`: 4 and 6.
- **`Backward.ReshapeAndTransposeRestoreTheInputShape`:** `y` is `(3,2)` with
  `y[i][j] = x[j·3 + i]`, so `grad x[j·3 + i] = w[i][j]`.

## Engine

| Test | Setup | Expected |
|---|---|---|
| `Autograd.TensorUsedTwiceGetsBothGradients` | `x = {1,2}` rg; `sum(x*x + x)` | `2x + 1 = {3,5}` |
| `Autograd.SharedIntermediateGetsEveryUseBeforePassingItOn` | `x = {1,2}` rg; `c = {3,4}`, `d = {5,6}`, `e = {7,8}`; `h = x*c`; `sum(h*d + (h + e))` | `dloss/dh = d + 1 = {6,7}`, so `dx = c·(d+1) = {18,28}`. This catches an engine that sends `h`'s gradient on to `x` before both uses have added to it, which is why a topological order is needed. |
| `Autograd.CopiesOfATensorShareItsGrad` | `w = {1,2}` rg, `c = {3,4}`; `std::vector<Tensor> params = {w}` (a copy); `sum(w * c)` | `grad_of(params[0]) == {3,4}`. The optimizer relies on this, because `parameters()` returns copies. |
| `Autograd.SecondBackwardAddsToLeafGrads` | `x = {1,2}` rg, `c = {3,4}`; `loss = sum(x*c)`; `loss.backward()` twice | `{6,8}`. Leaf grads accumulate, and the graph can be run twice. |
| `Autograd.InputThatDoesNotRequireGradGetsNoGrad` | `a = {1,2}` rg, `b = {3,4}` not rg; `sum(a * b)` | `b.get_grad() == nullptr` |
| `Autograd.NoGraphIsBuiltWhileGradIsDisabled` | `x = {1,2}` rg; `Autograd::set_grad_enabled(false)`; `y = x + x`; `Autograd::set_grad_enabled(true)` | `y.get_grad_fn() == nullptr`; a fresh `F.add(x, x).get_grad_fn() != nullptr`. Re-enable grad before any assertion, so a failure can't leave it off for later tests. |
| `Autograd.BackwardLeavesGradTrackingOn` | `x = {1,2}` rg; `sum(x*x).backward()` | `Autograd::is_grad_enabled()` is true. Backward turns tracking off while it runs and must restore it. |
| `Autograd.BackwardOnNonScalarThrows` | `x = {1,2}` rg; `(x + x).backward()` | `std::runtime_error`, since the shape `{2}` isn't a scalar |
| `Autograd.BackwardWithoutRequiresGradThrows` | `x = {1,2}` not rg; `sum(x).backward()` | `std::runtime_error` |

## Gradient checks (FLOAT64)

Each test is a single call: `expect_gradients_match(<lambda>, {<inputs>})`. The lambda takes
`const std::vector<Tensor>& in` and calls ops through `F`. Inputs are
`random_tensor(shape, lo, hi, seed)`.

| Test | Op (lambda body) | Inputs: shape, range, seed |
|---|---|---|
| `GradCheck.Add` | `F.add(in[0], in[1])` | `{2,3}` [-2,2] seed 1; `{2,3}` [-2,2] seed 2 |
| `GradCheck.Sub` | `F.sub(in[0], in[1])` | `{2,3}` [-2,2] seeds 3 and 4 |
| `GradCheck.Mul` | `F.mul(in[0], in[1])` | `{2,3}` [-2,2] seeds 5 and 6 |
| `GradCheck.Div` | `F.div(in[0], in[1])` | `{2,3}` [-2,2] seed 7; `{2,3}` **[0.5,2]** seed 8, so the denominator stays away from zero |
| `GradCheck.Matmul` | `F.matmul(in[0], in[1])` | `{2,3}` [-2,2] seed 9; `{3,4}` [-2,2] seed 10 (non-square) |
| `GradCheck.Sum` | `F.sum(in[0])` | `{2,3}` [-2,2] seed 11 |
| `GradCheck.Mean` | `F.mean(in[0])` | `{2,3}` [-2,2] seed 12 |
| `GradCheck.Reshape` | `F.reshape(in[0], {3, -1})` | `{2,3}` [-2,2] seed 13 |
| `GradCheck.Transpose` | `F.transpose(in[0], -2, -1)` | `{2,3,4}` [-2,2] seed 14 |
| `GradCheck.ChainWithReusedIntermediate` | see below | `{6}` seed 15; `{3,2}` seed 16; `{2,2}` seed 17; all [-2,2] |
| `GradCheck.Relu` | `F.relu(in[0])` | `{2,3}` [-2,2] seed 18 |

The `ChainWithReusedIntermediate` lambda is:

```cpp
Tensor xt = F.transpose(F.reshape(in[0], {3, -1}), 0, 1); // (6) -> (3, 2) -> (2, 3)
Tensor h  = F.matmul(xt, in[1]);                          // (2, 2)
return F.mul(h, F.sub(h, in[2]));                         // h is used twice
```

It checks that gradients flow correctly through a chain of ops in which one intermediate result
is used twice.
