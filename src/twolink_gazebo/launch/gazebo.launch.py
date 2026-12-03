import os
import yaml
from launch import LaunchDescription
from launch_ros.actions import Node
from launch.substitutions import Command, FindExecutable, LaunchConfiguration, PythonExpression
from launch.conditions import IfCondition
from launch.actions import DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription, OpaqueFunction
from launch_ros.substitutions import FindPackageShare
from launch_ros.parameter_descriptions import ParameterValue
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import PathJoinSubstitution

def validate_control_mode(context):
    # Fail before starting nodes if live control lacks the required inputs.
    if LaunchConfiguration('enable_motion').perform(context).lower() == 'true':
        for arg in ('use_control', 'use_robot', 'use_camera'):
            if LaunchConfiguration(arg).perform(context).lower() != 'true':
                raise RuntimeError('enable_motion requires ' + arg + ':=true')
        # Check the same confirmation flags as the controller before any node starts.
        config_path = LaunchConfiguration('control_config').perform(context)
        with open(config_path, encoding='utf-8') as config_file:
            config = yaml.safe_load(config_file)
        params = config.get('visual_servoing', {}).get('ros__parameters', {}) if isinstance(config, dict) else {}
        for key in ('calibration_confirmed', 'hardware_stop_confirmed', 'require_detection'):
            if params.get(key) is not True:
                raise RuntimeError(
                    'Live launch refused: ' + key + ' is not verified in ' + config_path
                    + '. For non-actuating development, set enable_motion:=false.'
                )
    return []


def generate_launch_description():
    # Declare launch argument for use_gazebo
    use_gazebo_arg = DeclareLaunchArgument(
        'use_gazebo',
        default_value='true',
        description='Flag to enable or disable Gazebo'
    )
    
    use_gazebo = LaunchConfiguration('use_gazebo')

    # 실제 로봇 연결: use_robot:=true 이면 twolink_control serial_node도 실행
    use_robot_arg = DeclareLaunchArgument(
        'use_robot',
        default_value='true',
        description='Start twolink_control serial_node for the real robot'
    )
    port_arg = DeclareLaunchArgument(
        'port',
        default_value='/dev/ttyACM0',
        description='Serial port of the robot board'
    )

    # 마커 인식: use_camera:=true 이면 RealSense 카메라 + marker_detection 노드 실행
    # (Gazebo 안에는 카메라가 없으므로 실제 RealSense 영상을 사용)
    use_camera_arg = DeclareLaunchArgument(
        'use_camera',
        default_value='false',
        description='Start RealSense camera and ArUco marker detection'
    )
    image_topic_arg = DeclareLaunchArgument(
        'image_topic',
        default_value='/camera/camera/color/image_raw',
        description='Color image topic for marker detection'
    )
    # 마커가 덜 흔들리게 노출을 줄인 RealSense 설정. 기본 자동 노출: camera_config:="''"
    camera_config_arg = DeclareLaunchArgument(
        'camera_config',
        default_value=PathJoinSubstitution([
            FindPackageShare('twolink_gazebo'), 'config', 'realsense_marker.yaml'
        ]),
        description='RealSense parameter YAML (short exposure for marker tracking)'
    )
    camera_info_topic_arg = DeclareLaunchArgument(
        'camera_info_topic',
        default_value='/camera/camera/color/camera_info',
        description='CameraInfo topic for marker detection'
    )
    use_camera = LaunchConfiguration('use_camera')

    # Robot connected by default. Camera opt-in also requests live tracking.
    # Override enable_motion:=false for camera-only / non-actuating checks.
    # Live requests must pass the validation below.
    use_control_arg = DeclareLaunchArgument(
        'use_control',
        default_value='true',
        description='Start visual servoing controller',
        choices=['true', 'false']
    )

    enable_motion_arg = DeclareLaunchArgument(
        'enable_motion',
        default_value=LaunchConfiguration('use_camera'),
        choices=['true', 'false'],
        description='Defaults to use_camera; real commands require physical validation. Set false for preview only.'
    )
    control_config_arg = DeclareLaunchArgument(
        'control_config',
        default_value=PathJoinSubstitution([
            FindPackageShare('twolink_visual_control'), 'config', 'control.yaml'
        ]),
        description='Controller YAML; live mode requires verified calibration and hardware stop'
    )

    # Gazebo world configuration
    world_file_name = 'table_world.world'
    world_path = PathJoinSubstitution([
        FindPackageShare('twolink_gazebo'),
        'worlds',
        world_file_name
    ])

    gazebo_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource([
            PathJoinSubstitution([FindPackageShare('gazebo_ros'),
                                  'launch', 'gazebo.launch.py'])
        ]),
        launch_arguments={'world': world_path}.items(),
        condition=IfCondition(use_gazebo)  # Execute only if use_gazebo is true
    )

    # Robot description
    # Humble은 Command 결과를 YAML로 파싱하려다 실패하므로 str로 명시
    robot_description = ParameterValue(Command([
        FindExecutable(name='xacro'), ' ',
        PathJoinSubstitution([
            FindPackageShare('twolink_gazebo'), 'urdf', 'twolinkbot.urdf.xacro'
        ])
    ]), value_type=str)

    # Nodes
    robot_state_publisher_node = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        parameters=[{'robot_description': robot_description}],
        output='screen',
    )

    robot_spawn_node = Node(
        package='gazebo_ros', 
        executable='spawn_entity.py',
        arguments=['-topic', 'robot_description',
                   '-entity', 'twolinkbotO',
                    '-x', '0.4',
                    '-y', '0.05',
                    '-z', '1.015'],
        output='screen',
        condition=IfCondition(use_gazebo)  # Execute only if use_gazebo is true
    )

    load_joint_trajectory_controller = ExecuteProcess(
        cmd=['ros2', 'control', 'load_controller', '--set-state', 'active',
             'joint_trajectory_controller'],
        output='screen',
        condition=IfCondition(use_gazebo)  # Execute only if use_gazebo is true
    )

    # 패키지의 RViz 설정(RobotModel, TF, Fixed Frame=base_link)을 불러옴
    rviz_config = PathJoinSubstitution([
        FindPackageShare('twolink_gazebo'), 'config', 'rviz.rviz'
    ])

    rviz_node = Node(
        package='rviz2',
        executable='rviz2',
        name='rviz2',
        arguments=['-d', rviz_config],
        output='screen'
    )

    # /robot_state -> /joint_states + Gazebo trajectory.
    # /robot_state가 오기 전에는 0 rad를 발행하므로 RViz TF가 항상 존재함.
    # 10 ms마다 INFO 로그를 찍으므로 warn 이상만 출력.
    joint_publisher_node = Node(
        package='twolink_gazebo',
        executable='joint_publisher.py',
        name='joint_publisher',
        ros_arguments=['--log-level', 'warn'],
        output='screen'
    )

    # 실제 로봇 상태를 /robot_state로 발행. /des_value를 받기 전에는
    # 관절 목표를 보내지 않으므로 켜기만 해서는 로봇이 움직이지 않음.
    serial_node = Node(
        package='twolink_control',
        executable='serial_node',
        parameters=[{'port': LaunchConfiguration('port')}],
        output='screen',
        condition=IfCondition(LaunchConfiguration('use_robot'))
    )

    realsense_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource([
            PathJoinSubstitution([FindPackageShare('realsense2_camera'),
                                  'launch', 'rs_launch.py'])
        ]),
        launch_arguments={'config_file': LaunchConfiguration('camera_config')}.items(),
        condition=IfCondition(use_camera)
    )

    # /marker/pose, /marker/detected, /marker/image 발행
    # 마커 꼭짓점/모서리가 화면 밖으로 잘려도 잠깐(0.7 s) 추적해서 위치를 계속 계산
    track_clipped_arg = DeclareLaunchArgument(
        'track_clipped_marker',
        default_value='false',
        choices=['true', 'false'],
        description='Keep tracking the marker for a short time when its corners leave the image'
    )

    marker_detection_node = Node(
        package='marker_detection',
        executable='detection_realsense',
        parameters=[{
            'image_topic': LaunchConfiguration('image_topic'),
            'camera_info_topic': LaunchConfiguration('camera_info_topic'),
            'test_mode': False,
            'track_clipped': ParameterValue(LaunchConfiguration('track_clipped_marker'), value_type=bool),
        }],
        output='screen',
        condition=IfCondition(use_camera)
    )

    # 인식된 마커를 Gazebo(aruco_marker 모델)와 RViz(/marker/visualization)에 표시.
    # 로봇 명령은 보내지 않음. 끄려면 use_marker_viz:=false
    use_marker_viz_arg = DeclareLaunchArgument(
        'use_marker_viz',
        default_value='true',
        choices=['true', 'false'],
        description='Show the detected ArUco marker in Gazebo and RViz'
    )
    marker_visualizer_node = Node(
        package='twolink_gazebo',
        executable='marker_visualizer.py',
        name='marker_visualizer',
        # spawn_entity.py 의 -x -y -z 와 같은 값이어야 마커가 제자리에 뜸
        parameters=[{'robot_spawn_xyz': [0.4, 0.05, 1.015]}],
        output='screen',
        condition=IfCondition(LaunchConfiguration('use_marker_viz'))
    )
    # marker_visualizer 가 그린 카메라-마커 선(초록: 정지, 빨강: 이동)을 Gazebo에도 그림
    servo_line_gazebo_node = Node(
        package='twolink_gazebo',
        executable='servo_line_gazebo',
        name='servo_line_gazebo',
        parameters=[{'robot_spawn_xyz': [0.4, 0.05, 1.015]}],
        output='screen',
        condition=IfCondition(PythonExpression([
            "'", LaunchConfiguration('use_marker_viz'), "' == 'true' and '",
            LaunchConfiguration('use_gazebo'), "' == 'true'"]))
    )

    # The controller checks calibration and hardware-stop confirmations from YAML.
    # Never override these confirmations from the launch file.
    visual_servoing_node = Node(
        package='twolink_visual_control',
        executable='visual_servoing',
        name='visual_servoing',
        parameters=[
            LaunchConfiguration('control_config'),
            {
                'enable_motion': ParameterValue(
                    LaunchConfiguration('enable_motion'), value_type=bool
                ),
            },
        ],
        output='screen',
        condition=IfCondition(LaunchConfiguration('use_control'))
    )

    # Return the LaunchDescription
    return LaunchDescription([
        use_gazebo_arg,
        use_robot_arg,
        port_arg,
        use_camera_arg,
        use_marker_viz_arg,
        use_control_arg,
        enable_motion_arg,
        control_config_arg,
        image_topic_arg,
        camera_info_topic_arg,
        camera_config_arg,
        track_clipped_arg,
        OpaqueFunction(function=validate_control_mode),
        realsense_launch,
        marker_detection_node,
        marker_visualizer_node,
        servo_line_gazebo_node,
        visual_servoing_node,
        gazebo_launch,
        robot_state_publisher_node,
        robot_spawn_node,
        load_joint_trajectory_controller,
        joint_publisher_node,
        serial_node,
        rviz_node
    ])
