# Test framework: doctest. Prefer a system package (the Docker image installs doctest-dev),
# fall back to a pinned download.
find_package(doctest 2.4 CONFIG QUIET)
if(NOT doctest_FOUND)
  include(FetchContent)
  FetchContent_Declare(doctest
    URL https://github.com/doctest/doctest/archive/refs/tags/v2.4.11.tar.gz
    URL_HASH SHA256=bed0a592eb3a63e0454e66e8f0ae81a568cca800a893f61cc8161c26dd9e6219
    DOWNLOAD_EXTRACT_TIMESTAMP ON)
  set(DOCTEST_NO_INSTALL ON CACHE BOOL "" FORCE)
  FetchContent_MakeAvailable(doctest)
endif()

add_library(aios_test_main OBJECT test_main.cpp)
target_link_libraries(aios_test_main PUBLIC doctest::doctest)

function(aios_add_test name)
  add_executable(${name} ${ARGN} $<TARGET_OBJECTS:aios_test_main>)
  target_link_libraries(${name} PRIVATE aios::sim aios::planning aios::shell aios::nn doctest::doctest)
  aios_set_warnings(${name})
  add_test(NAME ${name} COMMAND ${name})
endfunction()

aios_add_test(unit_tests
  unit/capability_test.cpp
  unit/label_test.cpp
  unit/audit_test.cpp
  unit/audit_window_test.cpp
  unit/content_hold_test.cpp
  unit/content_store_test.cpp
  unit/governor_test.cpp
  unit/fixed_text_test.cpp
  unit/event_queue_test.cpp
  unit/retention_sweeper_test.cpp
  unit/consolidation_sweep_test.cpp
  unit/forget_propagation_test.cpp
  unit/close_tree_runner_test.cpp
  unit/plan_runner_test.cpp
  unit/unshare_all_runner_test.cpp
  unit/share_review_test.cpp
  unit/scope_review_test.cpp
  unit/retention_review_test.cpp
  unit/review_inbox_test.cpp
  unit/review_test.cpp
  unit/goal_context_test.cpp
  unit/object_store_test.cpp
  unit/judge_test.cpp
  unit/service_contract_test.cpp
  unit/step_name_test.cpp
  unit/governor_rules_test.cpp
  unit/governor_check_test.cpp
  unit/sha256_test.cpp
  unit/sha512_test.cpp
  unit/ed25519_test.cpp
  unit/cap_table_test.cpp
  unit/effect_content_test.cpp
  unit/effect_set_test.cpp
  unit/executor_test.cpp
  unit/goal_test.cpp
  unit/plan_test.cpp
  unit/resume_test.cpp
  unit/planner_test.cpp
  unit/intent_resolver_test.cpp
  unit/planner_destination_test.cpp
  unit/shell_test.cpp
  unit/shell_say_test.cpp
  unit/shell_complete_test.cpp
  unit/shell_model_test.cpp
  unit/shell_shadow_test.cpp
  unit/intent_test.cpp
  unit/names_test.cpp
  unit/agent_test.cpp
  unit/agent_run_test.cpp
  unit/object_finder_test.cpp
  unit/budget_broker_test.cpp)

# Native numerics (roadmap M5), a separate binary so parallel tracks do not collide on one list.
aios_add_test(nn_tests
  unit/tensor_test.cpp
  unit/reduce_test.cpp
  unit/math_test.cpp
  unit/mlp_test.cpp
  unit/intent_classifier_test.cpp
  unit/avx2_test.cpp
  unit/tokenizer_test.cpp
  unit/attention_test.cpp
  unit/arena_test.cpp
  unit/quant_test.cpp
  unit/view_ops_test.cpp
  unit/transformer_test.cpp
  unit/kv_cache_test.cpp
  unit/graph_test.cpp
  unit/judge_router_test.cpp
  unit/tunable_test.cpp
  unit/model_registry_test.cpp
  unit/model_file_test.cpp
  unit/governed_tunable_test.cpp
  unit/governed_registry_test.cpp
  unit/slot_tagger_test.cpp
  unit/intent_parser_test.cpp
  unit/shadow_test.cpp
  unit/gguf_test.cpp
  unit/gguf_transformer_test.cpp
  unit/q8_test.cpp
  unit/q4_test.cpp
  unit/q4_transformer_test.cpp
  unit/q8_transformer_test.cpp
  unit/attention_grad_test.cpp
  unit/transformer_grad_test.cpp
  unit/trainer_test.cpp
  unit/sampling_test.cpp
  unit/command_completer_test.cpp
  unit/bench_test.cpp
  unit/nn_eval_test.cpp
  unit/freestanding_mlp_test.cpp
  unit/freestanding_intent_test.cpp
  unit/freestanding_slots_test.cpp
  unit/freestanding_transformer_test.cpp
  unit/freestanding_intent_service_test.cpp
  unit/freestanding_q8_test.cpp
  unit/freestanding_q8_step_test.cpp
  unit/freestanding_dot_test.cpp
  unit/freestanding_q4_test.cpp
  unit/freestanding_service_stats_test.cpp)
target_link_libraries(nn_tests PRIVATE aios::nn_judges aios::nn_bench)
add_test(NAME nn_bench_smoke COMMAND aios-nn-bench --quick)
add_test(NAME nn_bench_completer_prefix COMMAND aios-nn-bench --completer rem)
# M5.115: one run of --all replaces the --eval, --intent and --completer runs and checks all of:
# held-out accuracy of the default judges at or above its pinned floors (M5.39, exit code); both intent
# held-out scores with their times (M5.96) and the freestanding intent service's (M5.100); the kernel
# completer service and the hosted Q8_0 completer on the held-out lines (M5.111, M5.113); and every line
# naming the CPU it was measured on, as its last member (M5.114).
add_test(NAME nn_bench_all
         COMMAND sh -c "out=\$(\"$0\" --all) && test \$(printf '%s\\n' \"\$out\" | grep -c ',\"cpu\":\"[^\"]*\"}$') -eq 4 && printf '%s' \"\$out\" | grep -q '^{\"eval\":' && printf '%s' \"\$out\" | grep -q '\"model\":\"slot_tagger\",\"correct\":[0-9]*,\"total\":[0-9]*,\"floor\":[0-9]*,\"passes\":true,\"inputs\":20,\"worst_ns\":' && printf '%s' \"\$out\" | grep -q '\"model\":\"intent_service\",\"correct\":[0-9]*,\"total\":36,\"floor\":32,\"passes\":true,\"inputs\":36,' && printf '%s' \"\$out\" | grep -q '\"model\":\"intent_service_slots\",\"correct\":60,\"total\":60,\"floor\":60,\"passes\":true,\"inputs\":20,' && printf '%s' \"\$out\" | grep -q '\"model\":\"slot_spans\",\"correct\":60,\"total\":60,\"floor\":60,\"passes\":true,\"inputs\":20,' && printf '%s' \"\$out\" | grep -q '^{\"completer_eval\":\[{\"model\":\"command_completer\",.*{\"model\":\"completer_service\",\"correct\":[0-9]*,\"total\":21,\"floor\":20,\"passes\":true,\"inputs\":21,.*{\"model\":\"completer_q8\",\"correct\":[0-9]*,\"total\":21,\"floor\":20,\"passes\":true,\"inputs\":21,'"
                 $<TARGET_FILE:aios-nn-bench>)
# Each report still dispatches on its own flag (M5.115 review): --eval, --intent and --completer with no prefix
# exit 0 and print their first line.
add_test(NAME nn_bench_eval_dispatch
         COMMAND sh -c "out=\$(\"$0\" --eval) && printf '%s' \"\$out\" | grep -q '^{\"eval\":\\[{\"model\":'" $<TARGET_FILE:aios-nn-bench>)
add_test(NAME nn_bench_intent_dispatch
         COMMAND sh -c "out=\$(\"$0\" --intent) && printf '%s' \"\$out\" | grep -q '^{\"intent\":\\[{\"model\":'" $<TARGET_FILE:aios-nn-bench>)
add_test(NAME nn_bench_completer_dispatch
         COMMAND sh -c "out=\$(\"$0\" --completer) && printf '%s' \"\$out\" | grep -q '^{\"completions\":\\[{\"workload\":\"complete\",\"weights\":\"f32\"' && printf '%s' \"\$out\" | grep -q '^{\"completer_eval\":'"
                 $<TARGET_FILE:aios-nn-bench>)
# Every bench line names the CPU it was measured on, as its last member (M5.114).
add_test(NAME nn_bench_names_cpu
         COMMAND sh -c "out=\$(\"$0\" --eval) && printf '%s\\n' \"\$out\" | grep -q ',\"cpu\":\"[^\"]*\"}$'"
                 $<TARGET_FILE:aios-nn-bench>)
# A missing or non-completer candidate file is refused, not scored (M5.77).
# Each must exit exactly 2 (not 1, which means a completer that scored below the floor).
add_test(NAME nn_eval_file_refused
         COMMAND sh -c "$<TARGET_FILE:aios-nn-bench> --eval ${PROJECT_SOURCE_DIR}/README.md; test $? -eq 2")
add_test(NAME nn_eval_file_missing
         COMMAND sh -c "$<TARGET_FILE:aios-nn-bench> --eval ${PROJECT_SOURCE_DIR}/no-such-file; test $? -eq 2")
add_test(NAME nn_eval_file_directory
         COMMAND sh -c "$<TARGET_FILE:aios-nn-bench> --eval ${PROJECT_SOURCE_DIR}/docs; test $? -eq 2")
# A FIFO is refused at once (exit 2), not waited on for a writer (M5.77 review): the file is opened
# non-blocking and its type checked on that descriptor.
add_test(NAME nn_eval_file_fifo
         COMMAND sh -c "d=\$(mktemp -d) && mkfifo \$d/f && timeout 20 $<TARGET_FILE:aios-nn-bench> --eval \$d/f; rc=\$?; rm -rf \$d; test \$rc -eq 2")
# The baked freestanding slot tagger weights (M5.34) too.
add_test(NAME nn_slot_blob_current
         COMMAND sh -c "out=\$(mktemp) && $<TARGET_FILE:aios-nn-export-intent> slots > \$out && cmp \$out ${PROJECT_SOURCE_DIR}/nn/include/aios/nn/freestanding/slot_model.hpp; rc=\$?; rm -f \$out; exit \$rc")
# The baked freestanding command completer (M5.42b) too.
add_test(NAME nn_completer_blob_current
         COMMAND sh -c "out=\$(mktemp) && $<TARGET_FILE:aios-nn-export-intent> completer > \$out && cmp \$out ${PROJECT_SOURCE_DIR}/nn/include/aios/nn/freestanding/completer_model.hpp; rc=\$?; rm -f \$out; exit \$rc")
# And its Q8_0 matrices (M5.46c1).
add_test(NAME nn_completer_q8_blob_current
         COMMAND sh -c "out=\$(mktemp) && $<TARGET_FILE:aios-nn-export-intent> completer-q8 > \$out && cmp \$out ${PROJECT_SOURCE_DIR}/nn/include/aios/nn/freestanding/completer_q8_model.hpp; rc=\$?; rm -f \$out; exit \$rc")
# The baked freestanding intent weights (M5.24b) must be what the exporter writes today.
add_test(NAME nn_intent_blob_current
         COMMAND sh -c "out=\$(mktemp) && $<TARGET_FILE:aios-nn-export-intent> > \$out && cmp \$out ${PROJECT_SOURCE_DIR}/nn/include/aios/nn/freestanding/intent_model.hpp; rc=\$?; rm -f \$out; exit \$rc")
# A write error is a failed export, not a cut header with exit 0 (M5.46c1 review).
# M5.78: a GGUF Q8_0 completer file bakes to the same blob as the default (the default's own file
# shares completer_model.hpp's F32 arrays), and a file that is not a passing completer is refused, exit 2.
add_test(NAME nn_export_q8_file_round_trip
         COMMAND sh -c "d=\$(mktemp -d) && $<TARGET_FILE:aios-nn-export-intent> completer-gguf > \$d/c.gguf && $<TARGET_FILE:aios-nn-export-intent> completer-q8 \$d/c.gguf > \$d/c.hpp && cmp \$d/c.hpp ${PROJECT_SOURCE_DIR}/nn/include/aios/nn/freestanding/completer_q8_model.hpp; rc=\$?; rm -rf \$d; exit \$rc")
add_test(NAME nn_export_q8_file_refused
         COMMAND sh -c "out=\$(mktemp) && $<TARGET_FILE:aios-nn-export-intent> completer-q8 ${PROJECT_SOURCE_DIR}/README.md > \$out; rc=\$?; test -s \$out && rc=99; rm -f \$out; test \$rc -eq 2")
add_test(NAME nn_export_q8_file_missing
         COMMAND sh -c "out=\$(mktemp) && $<TARGET_FILE:aios-nn-export-intent> completer-q8 ${PROJECT_SOURCE_DIR}/no-such-file > \$out; rc=\$?; test -s \$out && rc=99; rm -f \$out; test \$rc -eq 2")
# The baked hash is the one the kernel recomputes from the weights (gguf_q8_file_hash), not the source
# file's bytes: a file with trailing bytes still bakes to the same blob (M5.78 review), apart from the
# provenance line kCompleterQ8SourceHash, which names those exact bytes and so must differ (M5.92).
# M5.92: a file with a trailing byte bakes the same header except kCompleterQ8SourceHash, which must be the
# exact fnv1a64 of that file (review). Paths go in as quoted positional arguments (spaces are fine).
add_executable(nn_fnv1a64_file fixtures/fnv1a64_file.cpp)
target_link_libraries(nn_fnv1a64_file PRIVATE aios::nn)
aios_set_warnings(nn_fnv1a64_file)
add_test(NAME nn_export_q8_file_trailing_bytes
         COMMAND sh -c "d=\$(mktemp -d) && \"$0\" completer-gguf > \"\$d/c.gguf\" && printf x >> \"\$d/c.gguf\" && \"$0\" completer-q8 \"\$d/c.gguf\" > \"\$d/c.hpp\" && grep -v kCompleterQ8SourceHash \"\$d/c.hpp\" > \"\$d/a\" && grep -v kCompleterQ8SourceHash \"$1\" > \"\$d/b\" && cmp \"\$d/a\" \"\$d/b\" && want=\$(\"$2\" < \"\$d/c.gguf\") && grep -q \"kCompleterQ8SourceHash = \$want;\" \"\$d/c.hpp\" && ! cmp -s \"\$d/c.hpp\" \"$1\"; rc=\$?; rm -rf \"\$d\"; exit \$rc"
                 $<TARGET_FILE:aios-nn-export-intent> ${PROJECT_SOURCE_DIR}/nn/include/aios/nn/freestanding/completer_q8_model.hpp
                 $<TARGET_FILE:nn_fnv1a64_file>)
# M5.87: the kernel completer service and client take any window whose replies fit kTopText, so a passing
# completer with a 25-position window bakes (and names its window), while a 26-position one is refused, exit 2.
# The fixture must succeed first, so its own failure cannot pass as the refusal (review); the refusal names the window.
add_executable(nn_window_completer_gguf fixtures/window_completer_gguf.cpp)
target_link_libraries(nn_window_completer_gguf PRIVATE aios::nn_judges)
aios_set_warnings(nn_window_completer_gguf)
add_test(NAME nn_export_q8_window_25
         COMMAND sh -c "d=\$(mktemp -d) && \"$0\" 25 > \"\$d/c.gguf\" && \"$1\" completer-q8 \"\$d/c.gguf\" > \"\$d/c.hpp\" && grep -q 'Q8TransformerRef{42, 32, 4, 32, 1, 25,' \"\$d/c.hpp\"; rc=\$?; rm -rf \"\$d\"; exit \$rc"
                 $<TARGET_FILE:nn_window_completer_gguf> $<TARGET_FILE:aios-nn-export-intent>)
add_test(NAME nn_export_q8_window_26_refused
         COMMAND sh -c "d=\$(mktemp -d) && \"$0\" 26 > \"\$d/c.gguf\" && test -s \"\$d/c.gguf\" || exit 98; \"$1\" completer-q8 \"\$d/c.gguf\" > \"\$d/c.hpp\" 2> \"\$d/err\"; rc=\$?; test -s \"\$d/c.hpp\" && rc=99; grep -q 'window is 26 positions' \"\$d/err\" || rc=97; rm -rf \"\$d\"; test \$rc -eq 2"
                 $<TARGET_FILE:nn_window_completer_gguf> $<TARGET_FILE:aios-nn-export-intent>)
add_test(NAME nn_export_write_error
         COMMAND sh -c "$<TARGET_FILE:aios-nn-export-intent> completer-q8 > /dev/full; test \$? -eq 1")
# M5.86: a passing completer whose position embedding differs from the F32 blob bakes a header with its own
# arrays; that header must compile, keep the changed floats (one is -0.0F) and carry the hashes the kernel
# recomputes. The header is generated at build time from tests/fixtures/variant_completer_gguf.cpp.
add_executable(nn_variant_completer_gguf fixtures/variant_completer_gguf.cpp)
target_link_libraries(nn_variant_completer_gguf PRIVATE aios::nn_judges)
aios_set_warnings(nn_variant_completer_gguf)
set(aios_variant_dir ${CMAKE_CURRENT_BINARY_DIR}/variant)
add_custom_command(
  OUTPUT ${aios_variant_dir}/completer_q8_variant.hpp
  COMMAND ${CMAKE_COMMAND} -E make_directory ${aios_variant_dir}
  # Paths go to sh as quoted positional arguments, so build directories with spaces work (M5.86 review).
  COMMAND sh -c "\"$0\" > \"$1\"" $<TARGET_FILE:nn_variant_completer_gguf> ${aios_variant_dir}/variant.gguf
  COMMAND sh -c "\"$0\" completer-q8 \"$1\" > \"$2\"" $<TARGET_FILE:aios-nn-export-intent>
          ${aios_variant_dir}/variant.gguf ${aios_variant_dir}/completer_q8_variant.hpp.tmp
  COMMAND ${CMAKE_COMMAND} -E rename ${aios_variant_dir}/completer_q8_variant.hpp.tmp ${aios_variant_dir}/completer_q8_variant.hpp
  DEPENDS nn_variant_completer_gguf aios-nn-export-intent
  COMMENT "Baking a variant Q8_0 completer header (M5.86)"
  VERBATIM)
add_executable(nn_variant_blob_check fixtures/variant_blob_check.cpp ${aios_variant_dir}/completer_q8_variant.hpp)
target_include_directories(nn_variant_blob_check PRIVATE ${PROJECT_SOURCE_DIR}/nn/include ${aios_variant_dir})
aios_set_warnings(nn_variant_blob_check)
add_test(NAME nn_variant_blob_check COMMAND nn_variant_blob_check)
# M5.91: --eval <file> also times the candidate beside the hosted default (a second JSON line). The
# variant passes its floor, so the run must exit 0 and print both the passing score and a candidate row.
# M5.102: the score line also names the variant's weight type, Q8_0.
add_test(NAME nn_eval_file_timing
         COMMAND sh -c "out=\$(\"$0\" --eval \"$1\") && printf '%s' \"\$out\" | grep -q '\"passes\":true' && printf '%s' \"\$out\" | grep -q '\"engine\":\"candidate\"' && printf '%s' \"\$out\" | grep -q '\"weights\":\"q8_0\"'"
                 $<TARGET_FILE:aios-nn-bench> ${aios_variant_dir}/variant.gguf)

# Freestanding link check (M5.24a): the NN inference header linked with no C or C++ runtime at all.
# Sanitizers need a runtime, so the ASan build skips it.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64" AND CMAKE_SYSTEM_NAME STREQUAL "Linux" AND NOT AIOS_ENABLE_SANITIZERS)
  add_executable(nn_freestanding_link_check freestanding/nn_link_check.cpp)
  target_include_directories(nn_freestanding_link_check PRIVATE ${PROJECT_SOURCE_DIR}/nn/include)
  target_compile_options(nn_freestanding_link_check PRIVATE -ffreestanding -fno-stack-protector -fno-pic -fno-pie -O2
                         $<$<CXX_COMPILER_ID:GNU>:-fno-tree-loop-distribute-patterns>)
  target_link_options(nn_freestanding_link_check PRIVATE -nostdlib -static -no-pie)
  aios_set_warnings(nn_freestanding_link_check)
  add_test(NAME nn_freestanding_link_check
           COMMAND sh -c "$<TARGET_FILE:nn_freestanding_link_check>; test $? -eq 10")
endif()

aios_add_test(nn_experiments experiments/e6_adaptation_test.cpp)
target_link_libraries(nn_experiments PRIVATE aios::nn_judges)
set_tests_properties(nn_experiments PROPERTIES LABELS "experiment")

# Kernel logic that does not touch hardware (memory management, ...) is tested hosted as well.
aios_add_test(kernel_unit_tests
  ../kernel/tests/frame_allocator_test.cpp
  ../kernel/tests/page_mapper_test.cpp
  ../kernel/tests/cap_table_test.cpp
  ../kernel/tests/ipc_test.cpp
  ../kernel/tests/sched_test.cpp
  ../kernel/tests/msix_test.cpp
  ../kernel/tests/acpi_test.cpp
  ../kernel/tests/acpi_power_test.cpp
  ../kernel/tests/acpi_reset_test.cpp
  ../kernel/tests/rtc_test.cpp
  ../kernel/tests/ps2_keyboard_test.cpp
  ../kernel/tests/tsc_test.cpp
  ../kernel/tests/ioapic_test.cpp
  ../kernel/tests/nvme_queue_test.cpp
  ../kernel/tests/nvme_controller_test.cpp
  ../kernel/tests/io_port_test.cpp
  ../kernel/tests/line_editor_test.cpp
  ../kernel/tests/clock_test.cpp
  ../kernel/tests/timeouts_test.cpp
  ../kernel/tests/pci_test.cpp
  ../kernel/tests/virtio_test.cpp
  ../kernel/tests/smp_test.cpp
  ../kernel/tests/spinlock_test.cpp
  ../kernel/tests/shared_tables_test.cpp
  ../kernel/tests/timer_math_test.cpp
  ../kernel/tests/cpu_sched_test.cpp
  ../kernel/tests/per_cpu_test.cpp
  ../kernel/tests/cpu_block_test.cpp)
target_include_directories(kernel_unit_tests PRIVATE ../kernel/include)

aios_add_test(experiments
  experiments/e1_authority_test.cpp
  experiments/e3_replay_test.cpp
  experiments/e4_rollback_test.cpp
  experiments/e2_l0_test.cpp
  experiments/e5_injection_test.cpp)
set_tests_properties(experiments PROPERTIES LABELS "experiment")

# Replaces global operator new, so it gets its own binary and is skipped under sanitizers.
if(NOT AIOS_ENABLE_SANITIZERS)
  aios_add_test(alloc_tests alloc/governor_alloc_test.cpp alloc/memory_share_alloc_test.cpp
  alloc/retention_sweeper_alloc_test.cpp alloc/review_restore_rollback_alloc_test.cpp
                alloc/review_snooze_alloc_test.cpp alloc/retention_restore_alloc_test.cpp
                alloc/candidate_timing_alloc_test.cpp)
  target_link_libraries(alloc_tests PRIVATE aios::nn_bench)
endif()

aios_add_test(services_tests
  unit/claim_log_test.cpp
  unit/knowledge_test.cpp
  unit/knowledge_scope_test.cpp
  unit/knowledge_schema_test.cpp
  unit/knowledge_audit_test.cpp
  unit/knowledge_path_test.cpp
  unit/knowledge_why_test.cpp
  unit/knowledge_retract_test.cpp
  unit/knowledge_close_scope_test.cpp
  unit/knowledge_close_tree_test.cpp
  unit/knowledge_retractions_test.cpp
  unit/knowledge_restore_test.cpp
  unit/knowledge_scope_quota_test.cpp
  unit/knowledge_promoted_from_test.cpp
  unit/knowledge_move_scope_test.cpp
  unit/knowledge_scope_tree_test.cpp
  unit/knowledge_export_test.cpp
  unit/context_path_test.cpp
  unit/context_topk_test.cpp
  unit/context_digest_test.cpp
  unit/context_kind_test.cpp
  unit/context_verify_test.cpp
  unit/context_stale_test.cpp
  unit/knowledge_list_scopes_test.cpp
  unit/memory_test.cpp
  unit/memory_quota_test.cpp
  unit/memory_kind_test.cpp
  unit/memory_export_test.cpp
  unit/memory_import_test.cpp
  unit/memory_import_shares_test.cpp
  unit/memory_unshare_all_test.cpp
  unit/memory_content_test.cpp
  unit/memory_share_until_test.cpp
  unit/memory_share_history_test.cpp
  unit/memory_page_test.cpp
  unit/memory_close_test.cpp
  unit/memory_semantic_test.cpp
  unit/memory_consolidation_test.cpp
  unit/consolidation_test.cpp
  unit/promotion_test.cpp
  unit/single_use_test.cpp
  unit/context_test.cpp
  unit/vector_index_test.cpp
  unit/semantic_test.cpp
  unit/token_embedder_test.cpp)
target_link_libraries(services_tests PRIVATE aios::services)

aios_add_test(services_experiments
  experiments/e5_context_test.cpp)
target_link_libraries(services_experiments PRIVATE aios::services)
set_tests_properties(services_experiments PROPERTIES LABELS "experiment")

add_test(NAME aios_sim_demo COMMAND aios-sim)
set_tests_properties(aios_sim_demo PROPERTIES LABELS "smoke")

# The shell reads a scripted session from stdin and must finish cleanly.
add_test(NAME aios_shell_smoke
  COMMAND sh -c "printf 'help\\nls\\ndo archive 1\\ndo mail 2\\napprove\\nexplain\\naudit\\nquit\\n' | $<TARGET_FILE:aios-shell>")
set_tests_properties(aios_shell_smoke PROPERTIES LABELS "smoke" PASS_REGULAR_EXPRESSION "chain verified")
