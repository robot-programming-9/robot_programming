# robot_programming
robot_programming

## Gazebo + 마커 인식 같이 실행

### 1. 빌드

코드가 바뀌었을 때만 다시 빌드한다.

```bash
cd ~/ros2_ws
source /opt/ros/humble/setup.bash
colcon build --symlink-install
```

새 패키지를 처음 빌드했다면 새 터미널을 열거나 `source ~/ros2_ws/install/setup.bash`를 한 번 실행한다.

### 2. RealSense 연결 확인

RealSense를 USB 3.0 포트에 꽂고 인식되는지 확인한다.

```bash
rs-enumerate-devices | head
```

장치 정보가 나오면 연결된 것이다.

### 3. 한 번에 실행

```bash
ros2 launch twolink_gazebo gazebo.launch.py use_camera:=true
```

Gazebo, RViz, joint_publisher, RealSense, 마커 인식 노드가 함께 실행된다.

| 옵션 | 기본값 | 설명 |
|---|---|---|
| `use_camera` | `false` | RealSense + 마커 인식 노드 실행 |
| `use_gazebo` | `true` | `false`이면 Gazebo 없이 RViz만 실행 |
| `use_robot` | `false` | 실제 로봇 serial_node 실행 |
| `port` | `/dev/ttyACM0` | 로봇 시리얼 포트 |
| `image_topic` | `/camera/camera/color/image_raw` | 마커 인식용 영상 토픽 |
| `camera_info_topic` | `/camera/camera/color/camera_info` | 마커 인식용 CameraInfo 토픽 |

### 4. 확인

```bash
ros2 run rqt_image_view rqt_image_view   # /marker/image 선택
ros2 topic echo /marker/pose
```

- 마커: DICT_4X4_50, 한 변 6 cm
- Gazebo 안에는 카메라가 없으므로 마커 인식은 실제 RealSense 영상으로만 동작한다.
