#!/usr/bin/env python3
# ============================================================================
# Copyright (c) 2025-2026 Yihao Cai - All rights reserved
# SPDX-License-Identifier: Apache-2.0
# ============================================================================

import os

from datetime import datetime
from launch import LaunchDescription
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, PythonExpression
from ament_index_python.packages import get_package_share_directory


def generate_launch_description():

    # ------------------------------------------------
    # Parameter file
    # ------------------------------------------------
    physical_model_file = os.path.join(
        get_package_share_directory("edge_phy_teacher"),
        "config",
        "physical_model.yaml"
    )

    # ------------------------------------------------
    # Launch arguments
    # ------------------------------------------------
    task_arg = DeclareLaunchArgument(
        "task",
        default_value="end2end",
        description="Training task: navigation or locomotion or end2end"
    )

    run_arg = DeclareLaunchArgument(
        "run",
        default_value="cognitive",
        description=(
            "Run mode: cognitive, dual, rlm, shielding, "
            "or truncated_geometric"
        )
    )

    sampling_strategy_arg = DeclareLaunchArgument(
        "sampling_strategy",
        default_value="truncated_geometric",
        description="Replay sampler: legacy or truncated_geometric",
    )
    tg_alpha_arg = DeclareLaunchArgument(
        "tg_alpha",
        default_value="10.0",
        description="Recency strength for truncated-geometric replay",
    )
    
    is_real_robot_arg = DeclareLaunchArgument(
        "is_real_robot",
        default_value="false",
        description="Whether to run on a real robot"
    )

    run = LaunchConfiguration("run")
    sampling_strategy = LaunchConfiguration("sampling_strategy")
    tg_alpha = LaunchConfiguration("tg_alpha")
    task = LaunchConfiguration("task")
    is_real_robot = LaunchConfiguration("is_real_robot")

    # ------------------------------------------------
    # Experiment naming
    # ------------------------------------------------
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    project_name = PythonExpression([
        "'drl_student_' + '", run, "' + '_", timestamp, "'"
    ])


    # ------------------------------------------------
    # Node
    # ------------------------------------------------
    drl_student_node = Node(
        package="edge_drl_student",
        executable="drl_student_node",
        name="drl_student",
        namespace="edge",
        output="screen",
        parameters=[
            physical_model_file,
            {
                "task": task,
                "run": run,
                "sampling_strategy": sampling_strategy,
                "tg_alpha": ParameterValue(tg_alpha, value_type=float),
                "project_name": project_name,
                "is_real_robot": is_real_robot,
            },
        ],
    )

    return LaunchDescription([
        run_arg,
        sampling_strategy_arg,
        tg_alpha_arg,
        task_arg,
        is_real_robot_arg,
        
        # DRL Student Node
        drl_student_node,
    ])