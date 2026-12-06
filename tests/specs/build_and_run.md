# Spec 1: build wiring and run instructions

**Produces:**

- the test section of `CMakeLists.txt`
- `tests/HOW_TO_RUN_TESTS.txt`

## 1. CMake

Add a test section to `CMakeLists.txt`. Put it after `add_library(mllib ...)` and
`target_include_directories(mllib PUBLIC include)`, and before the example programs. Don't touch
the library target or the other targets.

Requirements:

1. Get GoogleTest with `FetchContent` from
   `https://github.com/google/googletest/archive/refs/tags/v1.17.0.zip`, using
   `DOWNLOAD_EXTRACT_TIMESTAMP TRUE`. Nobody installs GoogleTest by hand. It downloads the first
   time CMake configures.
2. Set `gtest_force_shared_crt` to `ON` as a `FORCE`d cache variable, with the comment
   `# use the same MSVC runtime as mllib`. Without it, GoogleTest builds against the static MSVC
   runtime while mllib uses the DLL runtime, and linking fails with LNK2038 (runtime library
   mismatch).
3. Set `INSTALL_GTEST` to `OFF` as a `FORCE`d cache variable, then call
   `FetchContent_MakeAvailable(googletest)`.
4. Call `enable_testing()`.
5. Build one executable named `test_function` from all three test files:
   `add_executable(test_function tests/test_function.cpp tests/test_autograd.cpp tests/test_nn.cpp)`.
   While the specs are still being implemented, list only the files that exist, and add each
   new file as it's created.
6. Link the executable with `target_link_libraries(test_function PRIVATE mllib GTest::gtest_main)`.
7. Add `include(GoogleTest)` and `gtest_discover_tests(test_function)`. This makes every
   `TEST` its own ctest entry, so ctest lists `Add.Float32Values` and the rest by name.

Start the section with the comment
`# Tests (GoogleTest is downloaded automatically at configure time)`.

## 2. tests/HOW_TO_RUN_TESTS.txt

A plain-text guide for teammates, of about 100 lines. Use underlined headings, not Markdown.
Include these sections, in order:

1. **Intro.** The tests are in `tests/test_function.cpp`, `tests/test_autograd.cpp` and
   `tests/test_nn.cpp`. They use GoogleTest, which CMake downloads automatically.
2. **Requirements.**
   - CMake 3.18 or newer
   - a C++17 compiler (we use Visual Studio Build Tools, "Desktop development with C++")
   - internet access the first time you configure
3. **First time only.** Run `cmake -S . -B build` from the project root. The first run takes
   about a minute while GoogleTest downloads.
4. **Every time you change code.**
   - build: `cmake --build build --config Debug`
   - run: `ctest --test-dir build -C Debug --output-on-failure`
   - both in one line, joined with `&&` so the tests only run if the build succeeds
   - on Linux and macOS, `--config Debug` and `-C Debug` can be dropped
5. **ctest does not rebuild.** It runs whatever test program already exists. If the build was
   skipped or failed, you're testing the old code.
6. **If tests crash after you pull.** A header changed and Visual Studio reused stale object
   files, so you see `SEH exception with code 0xc0000005`. Fix it by running
   `cmake --build build --config Debug --clean-first` once.
7. **Reading the results.**
   - Show a sample line: `1/130 Test  #1: Add.Float32Values ......   Passed    0.01 sec`
   - Show the final summary: `100% tests passed, 0 tests failed out of 130`
   - A failing test prints the file and line of the failed check, with expected and actual values.
   - The build message `'pwsh.exe' is not recognized ...` comes from Visual Studio's vcpkg
     integration and can be ignored.
8. **Running only some tests.** Run the executable directly with `--gtest_filter`:
   - `build\Debug\test_function.exe` runs everything
   - `--gtest_filter=Sum.*` runs one suite
   - `--gtest_filter=*Matmul*` runs every test whose name contains Matmul
9. **Adding tests.**
   - Write the spec first: add a section with hand-worked expected values to the matching file
     in `tests/specs/`, then have the coding agent implement it.
   - Check the agent's expected values by hand before trusting them. A model can get the math
     wrong, and a test with a wrong expected value is worse than no test.
   - Always use GoogleTest and the helpers in `tests/specs/conventions.md`.
   - Cover normal cases, edge cases (empty, single element, negatives) and error cases
     (`EXPECT_THROW`).
   - New tests are picked up automatically on the next build.

## Check

```
cmake -S . -B build
cmake --build build --config Debug
ctest --test-dir build -C Debug --output-on-failure
```

Once all four specs are implemented, ctest reports `100% tests passed, 0 tests failed out of 130`.
