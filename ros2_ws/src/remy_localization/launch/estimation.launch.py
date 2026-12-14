"""Run the planar EKF with wheel and gyro inputs."""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    share = FindPackageShare("remy_localization")
    use_sim_time = LaunchConfiguration("use_sim_time")
    base_frame = LaunchConfiguration("base_frame")
    return LaunchDescription([
        DeclareLaunchArgument("input_params", default_value=PathJoinSubstitution(
            [share, "config", "estimator_inputs.yaml"])),
        DeclareLaunchArgument("use_sim_time", default_value="false"),
        DeclareLaunchArgument("base_frame", default_value="base_footprint"),
        DeclareLaunchArgument("ekf_params", default_value=PathJoinSubstitution([share, "config", "ekf.yaml"])),
        Node(package="remy_localization", executable="estimator_inputs",
             parameters=[LaunchConfiguration("input_params"),
                         {"use_sim_time": ParameterValue(use_sim_time, value_type=bool),
                          "base_frame": ParameterValue(base_frame, value_type=str)}],
             output="screen"),
        Node(package="robot_localization", executable="ekf_node", name="ekf_filter_node",
             parameters=[LaunchConfiguration("ekf_params"),
                         {"use_sim_time": ParameterValue(use_sim_time, value_type=bool),
                          "base_link_frame": ParameterValue(base_frame, value_type=str)}],
             remappings=[("odometry/filtered", "/odom")], output="screen"),
    ])
