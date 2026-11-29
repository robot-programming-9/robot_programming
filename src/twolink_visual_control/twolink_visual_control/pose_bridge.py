"""Optional visualization-only adapter: team Pose -> guide PoseStamped.
No TF or command publication; stamp is reception time, not image acquisition time.
"""
import time
from .core import marker_transform
from .runtime import DetectionGate


def bridge_topics(test_mode):
    return ('/marker/test_pose', '/aruco/test_pose') if test_mode else ('/marker/pose', '/aruco/pose')


def validated_pose(position, quaternion):
    from scipy.spatial.transform import Rotation
    t = marker_transform(position, quaternion)
    return t[:3, 3], Rotation.from_matrix(t[:3, :3]).as_quat()


def main(args=None):
    import rclpy
    from rclpy.node import Node
    from geometry_msgs.msg import Pose, PoseStamped
    from std_msgs.msg import Bool

    class Bridge(Node):
        def __init__(self):
            super().__init__('marker_pose_bridge')
            test = self.declare_parameter('test_mode', False).value
            self.frame = self.declare_parameter('optical_frame', 'camera_color_optical_frame').value
            if not self.frame or self.frame.startswith('/'):
                raise ValueError('invalid optical frame')
            source, output = bridge_topics(test)
            if any(self.resolve_topic_name(t) != t for t in (source, output, '/marker/detected')):
                raise ValueError('bridge topics must not be remapped')
            self.gate = DetectionGate()
            self.pub = self.create_publisher(PoseStamped, output, 10)
            self.det = self.create_subscription(Bool, '/marker/detected', self.on_detected, 10)
            self.sub = self.create_subscription(Pose, source, self.on_pose, 10)
            self.get_logger().info(f'Visualization only: {source} -> {output}; receipt timestamp')

        def on_detected(self, msg):
            self.gate.update(msg.data, time.monotonic())

        def on_pose(self, msg):
            now = time.monotonic()
            stamp = self.get_clock().now().to_msg()
            if not self.gate.ready(now, .35, now):
                return
            p, q = msg.position, msg.orientation
            try:
                pos, quat = validated_pose([p.x,p.y,p.z], [q.x,q.y,q.z,q.w])
            except ValueError:
                return
            out = PoseStamped()
            out.header.frame_id = self.frame
            out.header.stamp = stamp
            out.pose.position.x, out.pose.position.y, out.pose.position.z = map(float, pos)
            out.pose.orientation.x, out.pose.orientation.y, out.pose.orientation.z, out.pose.orientation.w = map(float, quat)
            self.pub.publish(out)

    rclpy.init(args=args)
    node = None
    try:
        node = Bridge()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
