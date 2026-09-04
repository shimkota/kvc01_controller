#!/usr/bin/env python3

from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription([
        Node(
            package="kvc01_controller",
            executable="kvc01_modbus_master",
            name="kvc01_modbus_master",
            output="screen",
        ),

        Node(
            package="kvc01_controller",
            executable="kvc01_state",
            name="kvc01_state",
            output="screen",
            parameters=[
                {
                    "dry_run": True,
                }
            ],
        ),
    ])
