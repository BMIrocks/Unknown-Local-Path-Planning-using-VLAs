import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription, SetEnvironmentVariable
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node


def generate_launch_description():
    pkg_local_planner = get_package_share_directory('local_planner')
    pkg_turtlebot3_gazebo = get_package_share_directory('turtlebot3_gazebo')

    model = os.environ.get('TURTLEBOT3_MODEL', 'burger')

    return LaunchDescription([
        SetEnvironmentVariable('TURTLEBOT3_MODEL', model),

        # TurtleBot3 in Gazebo world
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                os.path.join(pkg_turtlebot3_gazebo, 'launch', 'turtlebot3_world.launch.py')
            ),
        ),

        # Bridge /cmd_vel from ROS 2 to Gazebo Sim transport
        Node(
            package='ros_gz_bridge',
            executable='parameter_bridge',
            arguments=[
                '/cmd_vel@geometry_msgs/msg/Twist@gz.msgs.Twist',
            ],
            output='screen',
        ),

        # VFH Planner Node
        Node(
            package='local_planner',
            executable='vfh_planner',
            name='vfh_planner',
            output='screen',
            parameters=[
                os.path.join(pkg_local_planner, 'config', 'vfh_param.yaml'),
                {'use_sim_time': True},
            ],
        ),

        # Goal Marker Spawner (shows goal in Gazebo Sim)
        Node(
            package='local_planner',
            executable='goal_marker_spawner.py',
            name='goal_marker_spawner',
            output='screen',
            parameters=[
                {'use_sim_time': True},
                {'world_name': 'turtlebot3_world'},
            ],
        ),

        # RViz2
        Node(
            package='rviz2',
            executable='rviz2',
            name='rviz2',
            arguments=['-d', os.path.join(pkg_local_planner, 'rviz', 'vfh_demo.rviz')],
            parameters=[{'use_sim_time': True}],
            output='screen',
        ),
    ])
