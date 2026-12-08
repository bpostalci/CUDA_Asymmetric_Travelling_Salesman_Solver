cmake_minimum_required(VERSION 3.18)

project(CUDA_Asymmetric_Travelling_Salesman_Solver LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
	if(CMAKE_VERSION VERSION_GREATER_EQUAL "3.24")
		set(CMAKE_CUDA_ARCHITECTURES native)
	else()
		set(CMAKE_CUDA_ARCHITECTURES 75)
	endif()
endif()

set(SRC_DIR "${CMAKE_CURRENT_SOURCE_DIR}/Asymmetric_Traveling_Salesman_Problem_Solver")

add_executable(atsp_solver
	"${SRC_DIR}/CudaHelper.cu"
	"${SRC_DIR}/Graph.cu"
	"${SRC_DIR}/Solver.cu"
	"${SRC_DIR}/VectorHelper.cu"
	"${SRC_DIR}/kernel.cu"
)

target_include_directories(atsp_solver PRIVATE "${SRC_DIR}")

set_target_properties(atsp_solver PROPERTIES
	CUDA_SEPARABLE_COMPILATION ON
)
