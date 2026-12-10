cmake_minimum_required(VERSION 3.24)

# La arquitectura de la GPU debe definirse ANTES de habilitar CUDA.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES native)
endif()

project(nbody
        VERSION 1.0.0
        DESCRIPTION "N-body All-Pairs con teselado (CUDA) frente a Barnes-Hut (CPU), analizado con el modelo PRAM"
        LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Sin optimización la comparación entre algoritmos no sería justa.
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

include(CTest)  # define BUILD_TESTING y habilita ctest

# CUDA es opcional: sin ella se compilan y prueban las partes de CPU.
include(CheckLanguage)
check_language(CUDA)
if(CMAKE_CUDA_COMPILER)
  enable_language(CUDA)
  set(CMAKE_CUDA_STANDARD 17)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
else()
  message(STATUS "CUDA no encontrada: solo se compilan las partes de CPU")
endif()

add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra>")

# Biblioteca de solo cabeceras (include/)
add_library(nbody INTERFACE)
target_include_directories(nbody INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)

# --- Herramientas y pruebas de CPU ---
add_executable(generar_dataset tools/generar_dataset.cpp)
target_link_libraries(generar_dataset PRIVATE nbody)

if(BUILD_TESTING)
  add_executable(test_ram_fisica test/test_ram_fisica.cpp)
  target_link_libraries(test_ram_fisica PRIVATE nbody)
  add_test(NAME ram_fisica COMMAND test_ram_fisica)

  add_executable(test_barnes_hut test/test_barnes_hut.cpp)
  target_link_libraries(test_barnes_hut PRIVATE nbody)
  add_test(NAME barnes_hut COMMAND test_barnes_hut)
endif()

# --- Programas y pruebas de GPU (solo si hay CUDA) ---
if(CMAKE_CUDA_COMPILER)
  add_executable(demo benchmarks/demo.cu)
  add_executable(speedup benchmarks/speedup.cu)
  add_executable(cruce benchmarks/cruce_bh.cu)
  add_executable(cruce_p benchmarks/cruce_p.cu)
  add_executable(stream src/stream.cu)
  foreach(destino demo speedup cruce cruce_p stream)
    target_link_libraries(${destino} PRIVATE nbody)
  endforeach()

  if(BUILD_TESTING)
    add_executable(test_verificacion_gpu test/test_verificacion_gpu.cu)
    target_link_libraries(test_verificacion_gpu PRIVATE nbody)
    add_test(NAME verificacion_gpu COMMAND test_verificacion_gpu)
  endif()
endif()
