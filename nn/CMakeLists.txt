# Native intelligence stack (roadmap M5). Depends on nothing but the C++ standard library so it can
# later build freestanding. Numerics follow cmake/Determinism.cmake: no FMA contraction, no fast-math.
add_library(aios_nn
  src/tensor.cpp
  src/reference_ops.cpp
  src/reduce.cpp
  src/mlp.cpp
  src/avx2_ops.cpp
  src/tokenizer.cpp
  src/attention.cpp
  src/attention_grad.cpp
  src/quant.cpp
  src/transformer.cpp
  src/transformer_grad.cpp
  src/trainer.cpp
  src/sampling.cpp
  src/graph.cpp
  src/model_file.cpp
  src/gguf.cpp
  src/gguf_transformer.cpp
  src/q8.cpp src/q4.cpp
  src/q8_transformer.cpp)
add_library(aios::nn ALIAS aios_nn)
target_include_directories(aios_nn PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
target_compile_features(aios_nn PUBLIC cxx_std_23)
aios_set_warnings(aios_nn)
# AVX2 kernels (M5.10) live in one file built with -mavx2 and never -mfma; everything else stays
# baseline x86-64 and dispatches at run time.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
  target_sources(aios_nn PRIVATE src/avx2_kernels.cpp)
  set_source_files_properties(src/avx2_kernels.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mno-fma")
  target_compile_definitions(aios_nn PRIVATE AIOS_NN_HAVE_AVX2=1)
endif()

# Judges built on the engine. Separate so the engine itself never depends on core.
add_library(aios_nn_judges src/intent_classifier.cpp src/command_completer.cpp src/slot_tagger.cpp src/intent_parser.cpp
            src/eval.cpp)
add_library(aios::nn_judges ALIAS aios_nn_judges)
target_link_libraries(aios_nn_judges PUBLIC aios::nn aios::core)
aios_set_warnings(aios_nn_judges)

# Benchmark harness (M5.22c): hosted only, so it stays out of the engine library.
add_library(aios_nn_bench src/bench.cpp)
add_library(aios::nn_bench ALIAS aios_nn_bench)
target_link_libraries(aios_nn_bench PUBLIC aios::nn aios::nn_judges)
aios_set_warnings(aios_nn_bench)

add_executable(aios-nn-bench app/nn_bench.cpp)
target_link_libraries(aios-nn-bench PRIVATE aios::nn_bench)
aios_set_warnings(aios-nn-bench)

# Writes nn/include/aios/nn/freestanding/intent_model.hpp (M5.24b); a test checks the file is current.
add_executable(aios-nn-export-intent app/export_intent.cpp)
target_link_libraries(aios-nn-export-intent PRIVATE aios::nn_judges)
aios_set_warnings(aios-nn-export-intent)
