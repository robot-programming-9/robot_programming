#!/usr/bin/env python3
"""인식된 ArUco 마커를 Gazebo와 RViz에 띄우는 노드.

/marker/pose (카메라 광학 좌표계 기준) 를 TF로 world 기준 자세로 바꾼 뒤
- Gazebo: aruco_marker 모델을 /gazebo/set_entity_state 로 그 자리로 옮긴다.
- RViz: /marker/visualization 에 visualization_msgs/Marker 를 발행한다.
마커가 lost_timeout 동안 보이지 않으면 Gazebo 모델을 바닥 아래로 숨긴다.
로봇 관절 명령은 절대 발행하지 않는다.
"""

import time

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.time import Time
from geometry_msgs.msg import Pose
from std_msgs.msg import Bool
from visualization_msgs.msg import Marker
from gazebo_msgs.srv import SetEntityState
from tf2_ros import Buffer, TransformListener, TransformException


def quat_to_matrix(x, y, z, w):
    n = np.sqrt(x * x + y * y + z * z + w * w)
    if n < 1e-9:
        raise ValueError('zero quaternion')
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def matrix_to_quat(R):
    t = np.trace(R)
    if t > 0:
        s = np.sqrt(t + 1.0) * 2
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    return x, y, z, w


def to_matrix(position, orientation):
    T = np.eye(4)
    T[:3, :3] = quat_to_matrix(orientation.x, orientation.y, orientation.z, orientation.w)
    T[:3, 3] = [position.x, position.y, position.z]
    return T


class MarkerVisualizer(Node):
    def __init__(self):
        super().__init__('marker_visualizer')

        self.declare_parameter('pose_topic', '/marker/pose')
        self.declare_parameter('detected_topic', '/marker/detected')
        self.declare_parameter('world_frame', 'world')
        self.declare_parameter('camera_frame', 'rs_color_optical_frame')
        self.declare_parameter('entity_name', 'aruco_marker')
        # spawn_entity.py 로 로봇을 놓은 위치 (gazebo.launch.py 의 -x -y -z 와 같아야 함)
        self.declare_parameter('robot_spawn_xyz', [0.4, 0.05, 1.015])
        self.declare_parameter('marker_size', 0.08)
        self.declare_parameter('lost_timeout', 0.5)
        self.declare_parameter('rate', 10.0)

        p = lambda name: self.get_parameter(name).value  # noqa: E731
        self.world_frame = p('world_frame')
        self.camera_frame = p('camera_frame')
        self.entity_name = p('entity_name')
        self.spawn_xyz = np.asarray(p('robot_spawn_xyz'), dtype=float)
        self.marker_size = float(p('marker_size'))
        self.lost_timeout = float(p('lost_timeout'))

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.create_subscription(Pose, p('pose_topic'), self.pose_cb, 10)
        self.create_subscription(Bool, p('detected_topic'), self.detected_cb, 10)
        self.viz_pub = self.create_publisher(Marker, '/marker/visualization', 10)

        self.set_state = self.create_client(SetEntityState, '/gazebo/set_entity_state')
        self.pending = None
        self.hidden = True

        self.last_pose = None
        self.last_pose_time = 0.0
        self.detected = False
        self.warned = set()

        self.create_timer(1.0 / float(p('rate')), self.tick)
        self.get_logger().info(
            f'marker_visualizer start: {p("pose_topic")} ({self.camera_frame}) '
            f'-> Gazebo "{self.entity_name}" + /marker/visualization')

    def warn_once(self, key, text):
        if key not in self.warned:
            self.warned.add(key)
            self.get_logger().warn(text)

    def pose_cb(self, msg):
        self.last_pose = msg
        self.last_pose_time = time.monotonic()

    def detected_cb(self, msg):
        self.detected = bool(msg.data)

    def visible(self):
        return (self.detected and self.last_pose is not None
                and time.monotonic() - self.last_pose_time < self.lost_timeout)

    def tick(self):
        if not self.visible():
            if not self.hidden:
                self.hide()
            return

        try:
            tf = self.tf_buffer.lookup_transform(self.world_frame, self.camera_frame, Time())
        except TransformException as e:
            self.warn_once('tf', f'TF {self.world_frame} -> {self.camera_frame} not available yet: {e}')
            return
        self.warned.discard('tf')

        try:
            T_world_cam = to_matrix(tf.transform.translation, tf.transform.rotation)
            T_cam_marker = to_matrix(self.last_pose.position, self.last_pose.orientation)
        except ValueError:
            return
        T_world_marker = T_world_cam @ T_cam_marker

        self.publish_rviz(self.last_pose)

        # URDF의 world 링크는 Gazebo 월드에서 로봇 spawn 위치에 있다.
        pos = T_world_marker[:3, 3] + self.spawn_xyz
        quat = matrix_to_quat(T_world_marker[:3, :3])
        self.move_entity(pos, quat)
        self.hidden = False

    def publish_rviz(self, pose):
        m = Marker()
        m.header.frame_id = self.camera_frame
        m.header.stamp = self.get_clock().now().to_msg()
        m.ns = 'aruco'
        m.id = 0
        m.type = Marker.CUBE
        m.action = Marker.ADD
        m.pose = pose
        m.scale.x = self.marker_size
        m.scale.y = self.marker_size
        m.scale.z = 0.003
        m.color.r, m.color.g, m.color.b, m.color.a = 0.1, 0.9, 0.1, 0.9
        m.lifetime.nanosec = int(self.lost_timeout * 1e9)
        self.viz_pub.publish(m)

    def hide(self):
        self.move_entity(np.array([0.0, 0.0, -1.0]), (0.0, 0.0, 0.0, 1.0), force=True)
        self.hidden = True

    def move_entity(self, pos, quat, force=False):
        if not self.set_state.service_is_ready():
            self.warn_once('srv', '/gazebo/set_entity_state not available '
                                  '(Gazebo off or gazebo_ros_state plugin missing); RViz only')
            return
        self.warned.discard('srv')
        if self.pending is not None and not self.pending.done() and not force:
            return  # 이전 요청이 끝나기 전에는 쌓지 않음

        req = SetEntityState.Request()
        req.state.name = self.entity_name
        req.state.reference_frame = 'world'
        req.state.pose.position.x = float(pos[0])
        req.state.pose.position.y = float(pos[1])
        req.state.pose.position.z = float(pos[2])
        (req.state.pose.orientation.x, req.state.pose.orientation.y,
         req.state.pose.orientation.z, req.state.pose.orientation.w) = (float(q) for q in quat)
        self.pending = self.set_state.call_async(req)


def main(args=None):
    rclpy.init(args=args)
    node = MarkerVisualizer()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
