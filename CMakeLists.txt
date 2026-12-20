cmake_minimum_required(VERSION 3.16)
project(ascendllm CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

add_compile_options(-Wall -Wextra -O3)

find_package(OpenMP)

# Ascend 310P ACL + toolkit (prefer CANN 9.3 when available)
set(ASCEND_HOME $ENV{ASCEND_HOME_PATH})
if(NOT ASCEND_HOME)
  if(EXISTS /usr/local/Ascend/cann-9.3.0-beta.2/include/acl/acl.h)
    set(ASCEND_HOME /usr/local/Ascend/cann-9.3.0-beta.2)
  else()
    set(ASCEND_HOME /usr/local/Ascend/ascend-toolkit/latest)
  endif()
endif()
# CANN ships the ACL runtime as libascendcl.so (there is no libacl.so); the
# old `acl` lookup never resolved, so PROTO_HAS_ASCEND was never defined.
find_library(ACL_LIB ascendcl HINTS ${ASCEND_HOME}/lib64 ${ASCEND_HOME}/lib /usr/local/Ascend/nnal/atb/latest/lib64)
find_library(OPAPI_LIB opapi HINTS ${ASCEND_HOME}/lib64 ${ASCEND_HOME}/lib)
find_library(NNOPBASE_LIB nnopbase HINTS ${ASCEND_HOME}/lib64 ${ASCEND_HOME}/lib)
find_library(HCCL_LIB hccl HINTS ${ASCEND_HOME}/lib64 ${ASCEND_HOME}/lib)
find_library(HCOMM_LIB hcomm HINTS ${ASCEND_HOME}/lib64 ${ASCEND_HOME}/lib)
find_path(ACL_INCLUDE acl/acl.h HINTS ${ASCEND_HOME}/include ${ASCEND_HOME}/include/acl)
if(NOT ACL_INCLUDE)
  message(WARNING "ACL headers not found; ascend backend will be disabled")
endif()
set(ASCEND_LINK_LIBS ${ACL_LIB})
if(OPAPI_LIB)
  list(APPEND ASCEND_LINK_LIBS ${OPAPI_LIB})
endif()
if(NNOPBASE_LIB)
  list(APPEND ASCEND_LINK_LIBS ${NNOPBASE_LIB})
endif()
set(ASCEND_COMPILE_DEFS PROTO_HAS_ASCEND=1)
if(HCCL_LIB AND HCOMM_LIB AND EXISTS "${ACL_INCLUDE}/hccl/hccl.h")
  list(APPEND ASCEND_LINK_LIBS ${HCCL_LIB} ${HCOMM_LIB})
  list(APPEND ASCEND_COMPILE_DEFS PROTO_HAS_HCCL=1)
endif()
if(EXISTS "${ACL_INCLUDE}/aclnnop/aclnn_quant_matmul_v4.h")
  list(APPEND ASCEND_COMPILE_DEFS PROTO_HAS_CANN93=1)
endif()
list(APPEND ASCEND_LINK_LIBS ${CMAKE_DL_LIBS})

# NEON for aarch64
if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
  add_compile_options(-march=armv8.2-a)
endif()

include_directories(
  ${CMAKE_SOURCE_DIR}/include
  ${CMAKE_SOURCE_DIR}/third_party
  ${ACL_INCLUDE}
)

file(GLOB_RECURSE PROTO_SOURCES src/*.cpp)

# Shared core static library (compiled once, linked by all full-engine binaries)
add_library(proto_core STATIC ${PROTO_SOURCES})
if(ACL_LIB AND ACL_INCLUDE)
  target_link_libraries(proto_core PUBLIC ${ASCEND_LINK_LIBS} pthread)
  target_compile_definitions(proto_core PUBLIC ${ASCEND_COMPILE_DEFS})
else()
  target_link_libraries(proto_core PUBLIC pthread)
endif()
if(OpenMP_CXX_FOUND)
  target_link_libraries(proto_core PUBLIC OpenMP::OpenMP_CXX)
endif()

add_executable(proto-serve apps/serve.cpp)
target_link_libraries(proto-serve PRIVATE proto_core)
target_compile_definitions(proto-serve PRIVATE PROTO_VERSION="0.1.0")

# gguf dump / inspect tool
add_executable(proto-gguf tools/gguf_dump.cpp src/artifact/gguf.cpp src/artifact/quants.cpp src/json.cpp)
target_link_libraries(proto-gguf PRIVATE pthread)

# standalone forward smoke test
add_executable(proto-fwd-test tools/fwd_test.cpp)
target_link_libraries(proto-fwd-test PRIVATE proto_core)

# Ascend ACL kernel smoke test (matmul / rmsnorm on NPU vs CPU reference)
add_executable(proto-acl-test tools/acl_test.cpp)
target_link_libraries(proto-acl-test PRIVATE proto_core)

# Ascend small-shape micro-benchmark (matmul_f16_a latency, upload_f16 bandwidth)
add_executable(proto-acl-bench tools/acl_bench.cpp)
target_link_libraries(proto-acl-bench PRIVATE proto_core)

# tokenizer check tool
add_executable(proto-tok-test tools/tok_test.cpp src/runtime/tokenizer.cpp
  src/artifact/gguf.cpp src/artifact/quants.cpp src/json.cpp src/tensor.cpp)
target_link_libraries(proto-tok-test PRIVATE pthread)

# fixed-workload baseline benchmark (prompt prefill + greedy decode, median of runs)
add_executable(proto-bench tools/bench.cpp)
target_link_libraries(proto-bench PRIVATE proto_core)

# tensor inspect tool (per-tensor type/shape/stats)
add_executable(proto-check-tensor tools/check_tensor.cpp
  src/artifact/gguf.cpp src/artifact/quants.cpp src/json.cpp src/tensor.cpp)
target_link_libraries(proto-check-tensor PRIVATE pthread)

# Ascend CANN 9.3 pure-device ops / HCCL / ACLGraph unit test
add_executable(proto-ops-test tools/ascend_ops_test.cpp)
target_link_libraries(proto-ops-test PRIVATE proto_core)

# Engine feature unit tests (output parser, chat template, sampling, KV codecs)
add_executable(proto-feat-test tools/engine_feat_test.cpp)
target_link_libraries(proto-feat-test PRIVATE proto_core)
