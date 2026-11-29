# Two-link Visual Servoing V1.6 — 팀 연동용

ROS2 Humble / Python. Two-link 로봇의 FK, 해석적 IK, DLS 및 Hybrid 기반 마커 추종 제어와 시각화 인터페이스를 제공한다. V1.6의 실행 소스와 설정값은 그대로 유지한다. 개인 실험용 가상 로봇, 벤치마크, 테스트, 실험 결과는 이 배포본에서 제외했다.

## 설치

교수님 제공 `twolink_msgs`, 실제 로봇 연동 시 `twolink_control`을 별도로 준비한다. 팀의 `marker_detection`, `twolink_gazebo`를 수정하지 않는다. 같은 이름의 패키지를 `src` 안에 중복 설치하지 않는다. ROS2 Humble, rclpy, geometry_msgs, std_msgs, rcl_interfaces, NumPy, SciPy가 필요하다. NumPy/SciPy 호환 경고가 관찰되었으므로 팀 환경과 협의해 해결한다.

```bash
cd ~/ros2_ws
source /opt/ros/humble/setup.bash
colcon build --packages-up-to twolink_visual_control --symlink-install
source install/setup.bash
ros2 pkg executables twolink_visual_control
```

실행 파일: `visual_servoing`, `marker_pose_bridge`(선택).

## 팀 연동 — Dry Run

실제 로봇 구동은 기본 비활성이다. 팀 도메인 59에서 다른 실험과 중복되지 않도록 팀원과 조율한다. 실제 마커 Pose 및 실제 관절 피드백이 제공되면 다음 노드로 계산 결과를 확인할 수 있다. 관절 피드백이 없으면 WAITING 상태가 정상이다.

```bash
source ~/ros2_ws/install/setup.bash
export ROS_DOMAIN_ID=59
ros2 run twolink_visual_control visual_servoing --ros-args --params-file "$(ros2 pkg prefix --share twolink_visual_control)/config/control.yaml"
```

별도 터미널(동일 환경)에서:

```bash
ros2 topic echo /visual_servoing/status
# 별도 터미널에서
ros2 topic echo /visual_servoing/error
```

노트북 카메라 테스트는 `laptop_test.yaml` 사용. 팀 인식 노드를 `test_mode:=true`로 실행하고, 별도 `/test/robot_state`에 고정 관절 상태를 발행한다. 실제 로봇 전원 OFF, 모든 테스트 노드는 동일한 격리 도메인에서 실행한다. `/marker/test_pose`는 실기 사용 금지. 이 구성은 고정 관절 상태에서의 입출력 검사이며 폐루프 시뮬레이터가 아니다.

```bash
# 팀 인식 노드와 usb_cam이 실행 중인 별도 테스트 환경에서
ros2 topic pub -r 10 /test/robot_state twolink_msgs/msg/XYpos '{qpos1: 0.0, qpos2: 1.5707963}'
# 다른 터미널
ros2 run twolink_visual_control visual_servoing --ros-args --params-file "$(ros2 pkg prefix --share twolink_visual_control)/config/laptop_test.yaml"
```

## Topic 명세 (팀 기본 환경)

| 방향 | Topic | 타입 | 의미 |
|---|---|---|---|
| 입력 | /marker/pose | geometry_msgs/msg/Pose | RGB optical frame, m, quaternion xyzw |
| 입력 | /marker/detected | std_msgs/msg/Bool | 2D 검출 여부 |
| 입력 | /robot_state | twolink_msgs/msg/XYpos | qpos1/qpos2, rad |
| 출력 | /visual_servoing/preview_command | twolink_msgs/msg/CMD | Dry Run 관절 명령 q1des/q2des, rad |
| 출력 | /des_value | twolink_msgs/msg/CMD | 실기 모드에서만, 기본 비활성 |
| 출력 | /visual_servoing/error | std_msgs/msg/Float64MultiArray | [ex(m), ez(m), yaw(rad), ey(m), weighted_error] |
| 출력 | /visual_servoing/target_joint | std_msgs/msg/Float64MultiArray | [q1,q2], rad |
| 출력 | /visual_servoing/status | std_msgs/msg/String | TRACKING_DRY_RUN, TRACKING_LIVE, WAITING, FAULT_LATCHED |
| 출력 | /visual_servoing/current_camera | geometry_msgs/msg/PoseStamped | 현재 카메라 광학 자세 FK |
| 출력 | /visual_servoing/target_camera | geometry_msgs/msg/PoseStamped | 이상 목표 자세, 도달 가능 보장 없음 |
| 출력 | /visual_servoing/commanded_camera | geometry_msgs/msg/PoseStamped | 명령 관절각 FK 예측 |
| 출력 | /visual_servoing/target_distance | std_msgs/msg/Float64 | 목표 깊이 (m) |

세 카메라 PoseStamped는 base_link 기준 optical 자세, 계산 시각 stamp. TF 직접 발행 없음. error는 원본 관측 오차이며 필터 내부 잔차가 아니다. 깊이는 광축 z에서 목표 거리(기본 0.25m)를 뺀 값이며 유클리드 거리와 다르다. 대기 상태에서는 새로운 오차·목표 자세가 발행되지 않으므로 시각화에서 status와 수신 시간 확인. 2자유도에서 수평 중앙·거리·방향의 동시 만족은 항상 가능하지 않으며 수직 오차는 참고용이다.

노트북 테스트 출력은 `/test/visual_servoing/` 접두사를 사용한다. 원본 Pose에 센서 timestamp/marker ID가 없어 수신 시각 검사만 가능하다. 마커 한 개로 테스트한다.

시각화 코드가 `/aruco/pose` (PoseStamped)를 필요로 하는 경우에만 중복 발행자가 없는지 확인하고 실행한다.

```bash
ros2 run twolink_visual_control marker_pose_bridge
```

기본 frame은 camera_color_optical_frame이며 실제 TF 이름 확인이 필요하다. stamp는 수신 시각이다. 노트북 시험은 `-p test_mode:=true`로 `/aruco/test_pose`에 전달한다.

## 실물 검증 전 주의

- `control.yaml`의 `enable_motion`, `calibration_confirmed`, `hardware_stop_confirmed`는 모두 false로 유지한다. 실기 검증 전 활성화하지 않는다.
- 카메라 optical center, body RPY, 관절 원점/부호/제한, 실제 속도, 충돌 및 케이블 범위는 실측·검증 필요. 카메라 촬영 방향은 Link2 +X로 가정한다.
- 조교와 하드웨어 비상정지 및 통신 단절 동작을 검증하기 전 실제 명령 발행 금지. 실제 모드에서 오류가 latch되면 새 명령이 중단되지만 이것은 실제 로봇 정지를 보장하지 않는다. 별도 충돌 검출, 하드웨어 watchdog/E-stop 구현은 없다. 키보드 명령 노드와 동시 발행 금지.
- 원본 V1.6에서 ROS2 빌드, 정지/이동 마커의 가상 폐루프 및 가림 후 Dry Run 복구를 사용자 환경에서 확인했다. 팀 실물 통합과 실제 로봇 구동은 미검증. 이 배포본은 실험 기능만 제외한 것으로 ROS2 재빌드 및 팀 통합 검증 필요.
- 상세 252조합 모의 실험에서 damping 0.05가 후보로 선정되었지만 실제 로봇 설정에는 자동 반영하지 않았다. 기존 control.yaml 값 0.02 유지.
