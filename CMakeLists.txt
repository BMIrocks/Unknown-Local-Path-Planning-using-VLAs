cmake_minimum_required(VERSION 3.8)
project(local_planner)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# Dependencies
find_package(ament_cmake REQUIRED)
find_package(ament_cmake_python REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclpy REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(visualization_msgs REQUIRED)
find_package(tf2 REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(tf2_geometry_msgs REQUIRED)
find_package(Eigen3 REQUIRED)

# Include directories
include_directories(
  include
  ${EIGEN3_INCLUDE_DIRS}
)

set(COMMON_DEPS
  rclcpp
  geometry_msgs
  sensor_msgs
  nav_msgs
  std_msgs
  visualization_msgs
  tf2
  tf2_ros
  tf2_geometry_msgs
)

# ======== DWA Planner ========
add_executable(dwa_planner
  src/dwa_planner.cpp
  src/dwa_planner_node.cpp
)
ament_target_dependencies(dwa_planner ${COMMON_DEPS})
target_link_libraries(dwa_planner Eigen3::Eigen)

# ======== VFH Planner ========
add_executable(vfh_planner
  src/vfh_planner.cpp
  src/vfh_planner_node.cpp
)
ament_target_dependencies(vfh_planner ${COMMON_DEPS})
target_link_libraries(vfh_planner Eigen3::Eigen)

# Install executables
install(TARGETS dwa_planner vfh_planner
  DESTINATION lib/${PROJECT_NAME}
)

# Install Python scripts
install(PROGRAMS
  scripts/goal_marker_spawner.py
  DESTINATION lib/${PROJECT_NAME}
)

install(DIRECTORY launch config rviz worlds
  DESTINATION share/${PROJECT_NAME}
)

install(DIRECTORY include/
  DESTINATION include
)

ament_package()
