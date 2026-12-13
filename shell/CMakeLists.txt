# The v0.1 text shell (roadmap M9.1a), over the simulator.
add_library(aios_shell src/shell.cpp)
add_library(aios::shell ALIAS aios_shell)
target_include_directories(aios_shell PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
target_link_libraries(aios_shell PUBLIC aios::sim aios::planning aios::services aios::nn_judges)
aios_set_warnings(aios_shell)

add_executable(aios-shell app/main.cpp)
target_link_libraries(aios-shell PRIVATE aios::shell)
aios_set_warnings(aios-shell)
