import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    urdf_file = os.path.join(
        get_package_share_directory("omniwheel_mujoco_sim"), "urdf", "omniwheel_sim.urdf"
    )
    with open(urdf_file, "r", encoding="utf-8") as file:
        robot_description = file.read()

    return LaunchDescription(
        [
            Node(
                package="robot_state_publisher",
                executable="robot_state_publisher",
                name="robot_state_publisher",
                output="screen",
                parameters=[{"robot_description": robot_description, "use_sim_time": True}],
            ),
            Node(
                package="omniwheel_mujoco_sim",
                executable="omniwheel_mujoco_sim",
                name="omniwheel_mujoco_sim",
                output="screen",
                parameters=[{"use_sim_time": True}],
            ),
        ]
    )
