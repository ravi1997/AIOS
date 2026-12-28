add_library(aios_sim
  src/event_queue.cpp
  src/object_store.cpp
  src/executor.cpp
  src/names.cpp
  src/agent.cpp
  src/object_finder.cpp
  src/budget_broker.cpp
  src/consolidation_sweep.cpp
  src/close_tree_runner.cpp
  src/plan_runner.cpp
  src/unshare_all_runner.cpp
  src/share_review.cpp
  src/scope_review.cpp
  src/retention_review.cpp
  src/review_inbox.cpp
  src/forget_propagation.cpp
  src/retention_sweeper.cpp)
add_library(aios::sim ALIAS aios_sim)
target_include_directories(aios_sim PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
target_link_libraries(aios_sim PUBLIC aios::core aios::planning aios::services)
aios_set_warnings(aios_sim)

add_executable(aios-sim app/main.cpp)
target_link_libraries(aios-sim PRIVATE aios::sim)
aios_set_warnings(aios-sim)
