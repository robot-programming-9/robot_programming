#!/usr/bin/env python3
"""Measure marker node output without changing the detector or controlling a robot."""
import argparse
import csv
import json
import math
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def ratio(n, d):
    return 100.0 * n / d if d else None


def pose_statistics(samples, truth_xyz=None, truth_quat=None):
    if not samples:
        return None
    data = np.asarray(samples, dtype=float)
    xyz = data[:, 1:4]
    rotations = Rotation.from_quat(data[:, 4:8])
    mean_rotation = rotations.mean()
    angles = (mean_rotation.inv() * rotations).magnitude() * 180 / np.pi
    center = xyz.mean(axis=0)
    result = {
        'position_mean_m': center.tolist(),
        'position_std_mm': (xyz.std(axis=0) * 1000).tolist() if len(xyz) > 1 else None,
        'position_jitter_rms_mm': float(np.sqrt(np.mean(np.sum((xyz-center)**2, axis=1))) * 1000) if len(xyz) > 1 else None,
        'orientation_mean_xyzw': mean_rotation.as_quat().tolist(),
        'orientation_jitter_rms_deg': float(np.sqrt(np.mean(angles**2))) if len(xyz) > 1 else None,
        'orientation_jitter_max_deg': float(angles.max()) if len(xyz) > 1 else None,
        'distance_mean_m': float(np.linalg.norm(xyz, axis=1).mean()),
    }
    if truth_xyz is not None:
        errors = np.linalg.norm(xyz - truth_xyz, axis=1) * 1000
        result['position_error_mean_mm'] = float(errors.mean())
        result['position_error_rmse_mm'] = float(np.sqrt(np.mean(errors**2)))
    if truth_quat is not None:
        reference = Rotation.from_quat(truth_quat)
        errors = (reference.inv() * rotations).magnitude() * 180 / np.pi
        result['orientation_error_mean_deg'] = float(errors.mean())
        result['orientation_error_rmse_deg'] = float(np.sqrt(np.mean(errors**2)))
    return result


def main():
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from rclpy.utilities import remove_ros_args
    from geometry_msgs.msg import Pose
    from sensor_msgs.msg import Image
    from std_msgs.msg import Bool

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--duration', type=float, default=30.0)
    parser.add_argument('--warmup', type=float, default=3.0)
    parser.add_argument('--test-mode', action='store_true')
    parser.add_argument('--image-topic', default='/image_raw')
    parser.add_argument('--label', default='measurement')
    parser.add_argument('--output-dir', default='marker_test_results')
    parser.add_argument('--truth-xyz', type=float, nargs=3, metavar=('X', 'Y', 'Z'), help='Ground truth position in camera optical frame, meters')
    parser.add_argument('--truth-quat', type=float, nargs=4, metavar=('X', 'Y', 'Z', 'W'), help='Ground truth orientation in camera optical frame, xyzw')
    args = parser.parse_args(remove_ros_args()[1:])
    if not math.isfinite(args.duration) or args.duration <= 0 or not math.isfinite(args.warmup) or args.warmup < 0:
        parser.error('duration must be positive and warmup must be non-negative')
    if args.truth_xyz is not None and not np.all(np.isfinite(args.truth_xyz)):
        parser.error('truth-xyz must be finite')
    if args.truth_quat is not None and (not np.all(np.isfinite(args.truth_quat)) or np.linalg.norm(args.truth_quat) < 1e-12):
        parser.error('truth-quat must be finite and nonzero')
    pose_topic = '/marker/test_pose' if args.test_mode else '/marker/pose'
    valid_topic = '/marker/test_pose_valid' if args.test_mode else '/marker/pose_valid'

    class PerformanceNode(Node):
        def __init__(self):
            super().__init__('marker_performance_test')
            self.start = None
            self.end = None
            self.raw_count = self.output_count = 0
            self.detected_count = self.detected_true = 0
            self.valid_count = self.valid_true = 0
            self.pose_count = self.bad_pose_count = 0
            self.samples = []
            image_qos = QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT)
            self.subscriptions_kept = [
                self.create_subscription(Image, args.image_topic, self.on_raw, image_qos),
                self.create_subscription(Image, '/marker/image', self.on_output, image_qos),
                self.create_subscription(Bool, '/marker/detected', self.on_detected, 10),
                self.create_subscription(Bool, valid_topic, self.on_valid, 10),
                self.create_subscription(Pose, pose_topic, self.on_pose, 10),
            ]

        def elapsed(self):
            now = time.monotonic()
            if self.start is not None and self.start <= now < self.end:
                return now - self.start
            return None

        def on_raw(self, msg):
            if self.elapsed() is not None:
                self.raw_count += 1

        def on_output(self, msg):
            if self.elapsed() is not None:
                self.output_count += 1

        def on_detected(self, msg):
            if self.elapsed() is not None:
                self.detected_count += 1
                self.detected_true += int(msg.data)

        def on_valid(self, msg):
            if self.elapsed() is not None:
                self.valid_count += 1
                self.valid_true += int(msg.data)

        def on_pose(self, msg):
            elapsed = self.elapsed()
            if elapsed is None:
                return
            self.pose_count += 1
            p, q = msg.position, msg.orientation
            values = np.array([p.x, p.y, p.z, q.x, q.y, q.z, q.w])
            if not np.all(np.isfinite(values)) or np.linalg.norm(values[3:]) < 1e-12:
                self.bad_pose_count += 1
                return
            values[3:] /= np.linalg.norm(values[3:])
            self.samples.append([elapsed, *values.tolist()])

    rclpy.init()
    node = PerformanceNode()
    try:
        print(f'Warmup {args.warmup:g}s; measuring {pose_topic} for {args.duration:g}s.')
        print('Keep the marker and camera still for jitter/accuracy measurements.')
        until = time.monotonic() + args.warmup
        while rclpy.ok() and time.monotonic() < until:
            rclpy.spin_once(node, timeout_sec=0.05)
        node.start = time.monotonic()
        node.end = node.start + args.duration
        print('Measurement started.', flush=True)
        while rclpy.ok() and time.monotonic() < node.end:
            rclpy.spin_once(node, timeout_sec=0.05)
        if not rclpy.ok() or time.monotonic() < node.end:
            print('Measurement interrupted; no complete result saved.')
            return
        report = {
            'label': args.label, 'duration_s': args.duration, 'warmup_s': args.warmup,
            'pose_topic': pose_topic, 'valid_topic': valid_topic, 'camera_image_topic': args.image_topic,
            'truth_xyz_m': args.truth_xyz, 'truth_quat_xyzw': args.truth_quat,
            'camera_images_received': node.raw_count, 'processed_images_received': node.output_count,
            'camera_input_fps_observed': node.raw_count / args.duration,
            'processed_output_fps_observed': node.output_count / args.duration,
            'pose_messages_received': node.pose_count, 'pose_output_hz_observed': node.pose_count / args.duration,
            'unusable_pose_messages': node.bad_pose_count, 'usable_pose_samples': len(node.samples),
            'detected_messages': node.detected_count, 'detected_true': node.detected_true,
            'detected_true_message_pct': ratio(node.detected_true, node.detected_count),
            'valid_messages': node.valid_count, 'valid_true': node.valid_true,
            'valid_true_message_pct': ratio(node.valid_true, node.valid_count),
            'pose_statistics': pose_statistics(node.samples, args.truth_xyz, args.truth_quat),
        }
        directory = Path(args.output_dir)
        directory.mkdir(parents=True, exist_ok=True)
        safe_label = ''.join(c if c.isalnum() or c in '-_' else '_' for c in args.label)
        prefix = directory / f'{safe_label}_{datetime.now():%Y%m%d_%H%M%S_%f}'
        csv_path = prefix.with_suffix('.csv')
        json_path = prefix.with_suffix('.json')
        with csv_path.open('w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['elapsed_s', 'x_m', 'y_m', 'z_m', 'qx', 'qy', 'qz', 'qw'])
            writer.writerows(node.samples)
        json_path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
        print(json.dumps(report, indent=2, allow_nan=False))
        if not node.samples:
            print('WARNING: No usable Pose received. Check marker, calibration, mode and topic connections.')
        if not node.valid_count:
            print('NOTE: No validity messages; validity rate is unavailable (normal for original detector).')
        print(f'CSV: {csv_path}\nJSON: {json_path}')
    except KeyboardInterrupt:
        print('Measurement interrupted; no complete result saved.')
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
