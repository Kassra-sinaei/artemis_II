cmake_minimum_required(VERSION 3.10)
project(ArtemisSim)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Find required packages
find_package(Eigen3 REQUIRED)
find_package(yaml-cpp REQUIRED)

configure_file(${CMAKE_CURRENT_SOURCE_DIR}/config.yaml 
               ${CMAKE_CURRENT_BINARY_DIR}/config.yaml COPYONLY)
               
# Create executable
add_executable(artemis_sim artemis_sim.cpp)

# Link libraries
target_link_libraries(artemis_sim PRIVATE Eigen3::Eigen yaml-cpp)