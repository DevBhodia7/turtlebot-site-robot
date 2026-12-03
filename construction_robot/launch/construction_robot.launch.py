"""Starts the whole lab-PC side of the ECTE477 construction-site robot with one command:

    ros2 launch construction_robot construction_robot.launch.py

The robot driver and the camera run on the Raspberry Pi and are started there over SSH
(see README.md). This launch file starts Nav2 localisation (map server + AMCL with the saved
map), Nav2 navigation, RViz, the three vision nodes, the live dashboard and, in its own
terminal window because it reads the keyboard, the destination selector.
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    pkg = get_package_share_directory('construction_robot')
    nav2 = os.path.join(get_package_share_directory('nav2_bringup'), 'launch')

    map_yaml = LaunchConfiguration('map')
    params_file = LaunchConfiguration('params_file')
    zones_file = LaunchConfiguration('zones_file')
    model = LaunchConfiguration('model')
    vision_params = LaunchConfiguration('vision_params')
    use_rviz = LaunchConfiguration('use_rviz')
    terminal = LaunchConfiguration('selector_terminal')

    args = [
        DeclareLaunchArgument('map', default_value=os.path.join(pkg, 'maps', 'project_map_good.yaml'),
                              description='Saved occupancy map of the arena'),
        DeclareLaunchArgument('params_file', default_value=os.path.join(pkg, 'config', 'nav2_params.yaml'),
                              description='Nav2 parameter file tuned for the arena'),
        DeclareLaunchArgument('zones_file', default_value=os.path.join(pkg, 'config', 'zones.yaml'),
                              description='Goal pose of each zone'),
        DeclareLaunchArgument('model', default_value=os.path.join(pkg, 'models', 'bulbnet.onnx'),
                              description='BulbNet ONNX model (bulbnet.json must sit next to it)'),
        DeclareLaunchArgument('vision_params', default_value=os.path.join(pkg, 'config', 'vision_params.yaml'),
                              description='Parameters of the vision nodes'),
        DeclareLaunchArgument('use_rviz', default_value='true', description='Open RViz'),
        DeclareLaunchArgument('selector_terminal', default_value='xterm -e',
                              description='Terminal that hosts the keyboard-driven selector'),
    ]

    localisation = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(nav2, 'localization_launch.py')),
        launch_arguments={'map': map_yaml, 'params_file': params_file, 'use_sim_time': 'False'}.items())
    navigation = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(nav2, 'navigation_launch.py')),
        launch_arguments={'params_file': params_file, 'use_sim_time': 'False'}.items())
    rviz = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(nav2, 'rviz_launch.py')),
        condition=IfCondition(use_rviz))

    nodes = [
        Node(package='construction_robot', executable='sheet_detector',
             parameters=[vision_params], output='screen'),
        Node(package='construction_robot', executable='zone_inspector',
             parameters=[vision_params], output='screen'),
        Node(package='construction_robot', executable='bulb_counter',
             parameters=[vision_params, {'model': model}], output='screen'),
        Node(package='construction_robot', executable='live_view', output='screen'),
        Node(package='construction_robot', executable='destination_selector',
             parameters=[{'zones_file': zones_file}], prefix=terminal, output='screen', emulate_tty=True),
    ]

    return LaunchDescription(args + [localisation, navigation, rviz] + nodes)
