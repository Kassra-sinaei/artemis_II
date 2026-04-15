# Artemis II Earth-Moon Trajectory Simulation

A physics-based Artemis II mission simulator using a restricted three-body Earth-Moon model, numerical integration in C++, and Python visualization tools for plots and animation.

| | |
|---|--|
| ![Trajectory XY](out/trajectory_xy.png) | ![Distances](out/distances.png) |

## What This Project Does

1. Simulates spacecraft and Moon motion in Earth-centered inertial coordinates.
2. Applies scheduled burns from configuration.
3. Saves trajectory data to CSV.
4. Generates simulation plots.
5. Produces a cinematic animation.

![Demo GIF](out/artemis_dashboard_final.gif)

## Prerequisites

System tools and libraries:

1. CMake 3.10+
2. A C++17 compiler (GCC or Clang)
3. Eigen3
4. yaml-cpp
5. FFmpeg (required for video export)

Python:

1. Python 3.9+
2. pip/conda

## Python Libraries

Install required Python packages:

    python3 -m pip install numpy matplotlib pandas pyyaml

Notes:

- pyyaml enables burn schedule labels in plots.
- FFmpeg must be installed on your system path for video generation from frames.

## Build the Simulator

From the project root:

    mkdir -p build
    cd build
    cmake ..
    make -j

This produces the executable named artemis_sim in the build directory.

## Run the Simulation

From the root directory:

    ./build/artemis_sim 

The simulator writes simulation_output.csv in the build directory.

## Generate Static Plots

From the project root:

    mkdir -p out
    python3 plot_trajectory.py simulation_output.csv config.yaml


Expected outputs in out:

- trajectory_xy.png
- trajectory_xz.png
- distances.png
- trajectory_3d.png

## Generate Mission Animation

From the project root (where simulation_output.csv exists):

    python3 animate_trajectory.py

Expected output:

- artemis_dashboard_final.mp4


## Mission Configuration

Edit config.yaml to tune mission behavior:

1. Physical constants
2. Moon initial position and velocity
3. Spacecraft initial state and mass
4. Burn schedule entries
5. Simulation duration and time step

Burn schedule fields:

- name
- start_time_s
- duration_s
- T_magnitude_N
- direction (prograde or retrograde)
