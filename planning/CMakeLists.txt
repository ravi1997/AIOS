# Planning: L0 rule planner and the ask-the-user fallback (roadmap M4.5).
add_library(aios_planning
  src/ask_user.cpp
  src/rule_planner.cpp
  src/intent_resolver.cpp)
add_library(aios::planning ALIAS aios_planning)

target_include_directories(aios_planning PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
target_link_libraries(aios_planning PUBLIC aios::core)
aios_set_warnings(aios_planning)
