# Knowledge, Memory and Context services (roadmap M2). Three separate services that share the
# core Claim record; they run hosted in the simulator first and as user-mode servers later (M7).
add_library(aios_services
  src/claim_log.cpp
  src/consolidation.cpp
  src/context.cpp
  src/knowledge.cpp
  src/memory.cpp
  src/promotion.cpp
  src/token_embedder.cpp
  src/vector_index.cpp)
add_library(aios::services ALIAS aios_services)
target_include_directories(aios_services PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
target_link_libraries(aios_services PUBLIC aios::core aios::nn)
aios_set_warnings(aios_services)
