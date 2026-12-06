# mllib test specs

These specs define mllib's unit tests. A coding agent reads them and writes the test code.
Each spec produces one file. Every expected value in them was worked out by hand.

## Running the specs with an agent

Start the agent at the project root and give it this prompt:

> Read `tests/specs/README.md` and carry out the specs it lists, in order. Follow
> `tests/specs/conventions.md` in every file you write. Do not change anything under `src/`
> or `include/`. When a test fails, report it. Do not edit a test to make it pass.

To run one spec on its own:

> Read `tests/specs/conventions.md`, then implement `tests/specs/test_nn.md`.

## The specs

| # | Spec | Produces | Tests |
|---|------|----------|------:|
| 1 | [build_and_run.md](build_and_run.md) | Test target in `CMakeLists.txt`, `tests/HOW_TO_RUN_TESTS.txt` | |
| 2 | [test_function.md](test_function.md) | `tests/test_function.cpp`: tensor ops, Embedding, Conv2d, LayerNorm, TextDataset | 79 |
| 3 | [test_autograd.md](test_autograd.md) | `tests/test_autograd.cpp`: reshape, transpose, each op's backward, the autograd engine, gradient checks | 37 |
| 4 | [test_nn.md](test_nn.md) | `tests/test_nn.cpp`: relu, Linear, SGD | 14 |
| | | **Total** | **130** |

[conventions.md](conventions.md) isn't a task. It holds the rules, the library API reference
and the helper functions that the other specs refer to.

## Definition of done

1. `cmake -S . -B build` configures without errors.
2. `cmake --build build --config Debug` builds `test_function` without errors.
3. `ctest --test-dir build -C Debug --output-on-failure` runs **130** tests.
4. Every test listed in the specs appears in the ctest output under exactly the name given
   (`Suite.TestName`). No tests are missing and none are extra.
5. `git diff --stat src include` is empty, because writing tests never changes the library.

## When a test fails

The spec's expected values are authoritative because they were worked out by hand. A failing
test has one of two causes:

- **The library has a bug.** Report the failing check, the expected value and the actual value.
  Don't change the library unless you're asked to.
- **The spec has an arithmetic mistake.** Show the corrected working, and fix the spec first
  and then the test.

Never change an expected value just so it matches what the code returns. A test that agrees
with a bug is worse than no test.

## Adding tests later

Write the spec first. Add a section to the matching spec, or create a new spec file and add a
row to the table above, with the inputs and the hand-worked expected values. Then have the agent
implement that section.

Not covered yet, and good candidates for the next specs:

- `exp`, `log`, `sqrt`, `tanh`, `sigmoid`, `softmax`, `cross_entropy`, `im2col`
- `Conv2d::forward` and its backward
- the attention layer
- the `Adam` optimizer
- `Module::save` and `Module::load`
- `Sequential::forward`
- the `ReLU` module class
