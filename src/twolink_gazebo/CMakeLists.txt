cmake_minimum_required(VERSION 3.8)
project(twolink_gazebo)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# Find Packages 
find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(trajectory_msgs REQUIRED)
find_package(rclpy REQUIRED)
find_package(action_msgs REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(gazebo_ros2_control REQUIRED)
find_package(visualization_msgs REQUIRED)
find_package(ignition-transport8 REQUIRED)
find_package(ignition-msgs5 REQUIRED)
find_package(ignition-math6 REQUIRED)

# camera -> marker line in Gazebo (see src/servo_line_gazebo.cpp)
add_executable(servo_line_gazebo src/servo_line_gazebo.cpp)
ament_target_dependencies(servo_line_gazebo rclcpp visualization_msgs)
target_link_libraries(servo_line_gazebo
  ignition-transport8::core ignition-msgs5::core ignition-math6::ignition-math6)
install(TARGETS servo_line_gazebo DESTINATION lib/${PROJECT_NAME})

install(DIRECTORY 
    launch
    urdf
    config
    meshes
    scripts
    twolink_gazebo
    worlds
    models
  DESTINATION share/${PROJECT_NAME}
)
install(PROGRAMS
  scripts/joint_publisher.py
  scripts/marker_visualizer.py
  DESTINATION lib/${PROJECT_NAME}
)

if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  set(ament_cmake_copyright_FOUND TRUE)
  set(ament_cmake_cpplint_FOUND TRUE)
  ament_lint_auto_find_test_dependencies()
endif()

ament_package()