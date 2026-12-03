import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from std_msgs.msg import Bool

from sensor_msgs.msg import Image, CameraInfo
from geometry_msgs.msg import Pose
from cv_bridge import CvBridge

import time

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from .partial_marker import find_clipped_marker

class ArucoDetectorNode_Realsense(Node):
    # /marker/image 마커 테두리 색 (BGR, 밝은 형광색)
    BORDER_OK = (80, 255, 80)    # 중심 오프셋 기준 이하
    BORDER_FAR = (80, 80, 255)   # 기준 초과

    def __init__(self):
        super().__init__('aruco_detector_node_realsense')
        self.bridge = CvBridge()

        # 카메라 파라미터 저장
        self.camera_matrix = None
        self.dist_coeffs = None

        # 노트북 카메라 테스트 모드
        self.declare_parameter('test_mode', False)
        self.test_mode = self.get_parameter('test_mode').value
        self.using_test_calibration = False

        # 카메라 파라미터 경고 중복 방지
        self.calibration_warned = False

        # 테스트용 자세 정보 발행
        self.test_pose_pub = self.create_publisher(
            Pose,
            '/marker/test_pose',
            10
        )

        # 아루코 설정
        self.aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        self.aruco_params = cv2.aruco.DetectorParameters_create()
        self.marker_length = 0.06 # m

        # 잘린 마커 추적 (기본 OFF = 기존 동작 그대로)
        # 마커가 다 보일 때 마커 안쪽 특징점을 기록해 두고, 꼭짓점/모서리가 화면 밖으로 잘려
        # ArUco 검출이 실패하면 남은 특징점을 optical flow 로 따라가 네 꼭짓점 위치를 복원한다.
        # 마지막 정상 검출 후 track_timeout 초까지만 사용 (오래 추적하면 오차가 쌓임).
        self.declare_parameter('track_clipped', False)
        self.declare_parameter('track_timeout', 0.7)
        # 처음부터 잘린 채로 보이는 마커를 무늬로 확인할 때 찾는 ID (한 번 보였으면 그 ID 사용)
        self.declare_parameter('clipped_marker_id', 0)
        self.clipped_marker_id = int(self.get_parameter('clipped_marker_id').value)
        self.track_clipped = bool(self.get_parameter('track_clipped').value)
        self.track_timeout = float(self.get_parameter('track_timeout').value)
        # /marker/image 테두리 색 기준 (m): 광축에서 마커 중심이 이보다 멀면 빨강
        self.declare_parameter('center_offset_threshold', 0.03)
        self.center_offset_threshold = float(self.get_parameter('center_offset_threshold').value)
        self.declare_parameter('border_thickness', 5)
        self.border_thickness = max(1, int(self.get_parameter('border_thickness').value))
        self.track_min_points = 6
        self.edge_pad = 10            # px, 검출 전에 붙이는 흰 테두리
        self.prev_gray = None
        self.track_points = None      # 이전 영상에서의 특징점 (N,1,2)
        self.track_plane = None       # 같은 특징점의 마커 평면 좌표 (N,2), m
        self.track_id = None
        self.track_area = None
        self.last_detect_time = None
        half = self.marker_length / 2
        self.marker_plane_corners = np.array(
            [[-half, half], [half, half], [half, -half], [-half, -half]], dtype=np.float32)
        if self.track_clipped:
            # 화면 가장자리에 닿은 마커도 받기 (기본은 3 px 안쪽만)
            self.aruco_params.minDistanceToBorder = 0
            self.get_logger().info(
                f'Clipped-marker tracking ON (up to {self.track_timeout:.2f} s after last full detection)')

        # 카메라 토픽 설정
        self.declare_parameter('image_topic', '/image_raw')
        self.declare_parameter('camera_info_topic', '/camera_info')

        image_topic = self.get_parameter('image_topic').value
        camera_info_topic = self.get_parameter('camera_info_topic').value

        # Subscriber
        self.image_sub = self.create_subscription(
            Image,
            image_topic,
            self.image_callback,
            qos_profile_sensor_data
        )

        self.cam_info_sub = self.create_subscription(
            CameraInfo,
            camera_info_topic,
            self.camera_info_callback,
            qos_profile_sensor_data
        )

        # Publisher
        self.image_pub = self.create_publisher(
            Image,
            '/marker/image',
            10
        )

        self.pose_pub = self.create_publisher(
            Pose,
            '/marker/pose',
            10
        )

        self.detected_pub = self.create_publisher(
            Bool,
            '/marker/detected',
            10
        )

        self.get_logger().info('ArucoDetectorNode start ~~ (Realsense)')

    def camera_info_callback(self, msg):

        # 카메라 내부 파라미터
        K = np.array(msg.k, dtype=np.float64).reshape(3, 3)
        D = np.array(msg.d, dtype=np.float64)

        # 정상적인 카메라 파라미터가 있는 경우
        if (
            np.all(np.isfinite(K))
            and np.all(np.isfinite(D))
            and K[0, 0] > 0
            and K[1, 1] > 0
            and K[2, 2] == 1
        ):

            if self.camera_matrix is None or self.using_test_calibration:
                self.get_logger().info('CameraInfo OK ~~')

            self.camera_matrix = K
            self.dist_coeffs = D if D.size > 0 else np.zeros(5)
            self.using_test_calibration = False

        # 캘리브레이션 정보가 없는 경우
        else:

            if self.test_mode:

                width = msg.width
                height = msg.height

                # 테스트용 임시 카메라 파라미터
                self.camera_matrix = np.array([
                    [width, 0, width / 2],
                    [0, width, height / 2],
                    [0, 0, 1]
                ], dtype=np.float64)

                self.dist_coeffs = np.zeros(5, dtype=np.float64)
                self.using_test_calibration = True

                if not self.calibration_warned:
                    self.get_logger().warn(
                        'Using temporary camera calibration (TEST ONLY)'
                    )
                    self.calibration_warned = True

            else:
                self.camera_matrix = None
                self.dist_coeffs = None
                self.using_test_calibration = False

                if not self.calibration_warned:
                    self.get_logger().warn(
                        'Camera is not calibrated'
                    )
                    self.calibration_warned = True

    def image_callback(self, msg):

        # ROS Image -> OpenCV 이미지
        frame = self.bridge.imgmsg_to_cv2(
            msg, desired_encoding='bgr8'
        )

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        height, width = frame.shape[:2]

        # 영상 중심 좌표
        image_center_x = width // 2
        image_center_y = height // 2

        # 영상 중심 표시 (파란색)
        cv2.circle(
            frame,
            (image_center_x, image_center_y),
            5,
            (255, 0, 0),
            -1
        )

        # 아루코 마커 검출
        if self.track_clipped:
            # 화면 가장자리에 닿은 마커는 바깥 흰 여백이 없어 사각형으로 안 잡힌다.
            # 영상 둘레에 흰 테두리를 붙여 검출한 뒤 좌표를 원래 영상 기준으로 되돌린다.
            pad = self.edge_pad
            padded = cv2.copyMakeBorder(gray, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255)
            corners, ids, rejected = cv2.aruco.detectMarkers(
                padded, self.aruco_dict, parameters=self.aruco_params)
            corners = [c - pad for c in corners]
        else:
            corners, ids, rejected = cv2.aruco.detectMarkers(
                gray,
                self.aruco_dict,
                parameters=self.aruco_params
            )

        # 마커 검출 여부
        detected = ids is not None and len(ids) > 0

        # 잘린 마커 추적: 정상 검출이면 특징점 갱신, 실패하면 특징점으로 꼭짓점 복원
        tracking = False
        if self.track_clipped:
            touches_edge = detected and self.touches_edge(corners[0][0], gray.shape)
            if detected and not touches_edge:
                self.seed_tracker(gray, corners[0][0], int(ids[0][0]))
            else:
                # 검출 실패, 또는 가장자리에 걸쳐 잘린 쪽 꼭짓점이 실제보다 안쪽으로 잡힌 경우:
                # 1) 마지막으로 온전히 보였을 때부터 따라온 특징점으로 꼭짓점 복원
                # 2) 안 되면 보이는 부분의 무늬를 마커와 비교해 잘린 마커 전체 위치를 복원
                estimated = self.track_marker(gray)
                if estimated is None:
                    marker_id = self.track_id if self.track_id is not None else self.clipped_marker_id
                    estimated = find_clipped_marker(gray, marker_id)
                    if estimated is not None:
                        self.seed_tracker(gray, estimated, marker_id)
                        tracking = 'partial'
                elif not tracking:
                    tracking = 'flow'
                if estimated is not None:
                    corners = [estimated.reshape(1, 4, 2)]
                    ids = np.array([[self.track_id]], dtype=np.int32)
                    detected = True
            self.prev_gray = gray

        detected_msg = Bool()
        detected_msg.data = bool(detected)
        self.detected_pub.publish(detected_msg)

        if detected:

            # 마커 테두리 색: 카메라 광축에서 마커 중심이 떨어진 거리(깊이 제외)가
            # center_offset_threshold 이하면 초록, 넘으면 빨강. 자세를 못 구하면 초록(기존).
            border_color = self.BORDER_OK

            # 첫 번째 마커의 중심 좌표 계산
            marker_center = np.mean(corners[0][0], axis=0)

            marker_x = int(marker_center[0])
            marker_y = int(marker_center[1])

            # 마커 중심 표시 (빨간색)
            cv2.circle(
                frame,
                (marker_x, marker_y),
                5,
                (0, 0, 255),
                -1
            )

            # 영상 중심과 마커 중심 연결
            cv2.line(
                frame,
                (image_center_x, image_center_y),
                (marker_x, marker_y),
                (0, 255, 255),
                2
            )

            # 중심 오차 계산
            error_x = marker_x - image_center_x
            error_y = marker_y - image_center_y

            if tracking:
                cv2.putText(
                    frame,
                    'CLIPPED: pattern match' if tracking == 'partial' else 'CLIPPED: tracking',
                    (10, height - 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 165, 255),
                    2
                )

            cv2.putText(
                frame,
                f'ID: {ids[0][0]}',
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f'Error X: {error_x}, Y: {error_y}',
                (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

            # 카메라 파라미터가 있을 때만 위치 및 자세 추정
            if self.camera_matrix is not None and self.dist_coeffs is not None:

                result = self.my_estimatePoseSingleMarkers(corners, ids)

                if result is not None:

                    rvec, tvec, quaternion = result

                    # 마커 좌표축 표시
                    cv2.drawFrameAxes(
                        frame,
                        self.camera_matrix,
                        self.dist_coeffs,
                        rvec,
                        tvec,
                        self.marker_length * 0.5
                    )

                    tvec = tvec.flatten()

                    # 위치 및 자세 메시지
                    pose_msg = Pose()

                    pose_msg.position.x = float(tvec[0])
                    pose_msg.position.y = float(tvec[1])
                    pose_msg.position.z = float(tvec[2])

                    pose_msg.orientation.x = float(quaternion[0])
                    pose_msg.orientation.y = float(quaternion[1])
                    pose_msg.orientation.z = float(quaternion[2])
                    pose_msg.orientation.w = float(quaternion[3])

                    # 실제 파라미터와 테스트 파라미터 구분
                    if self.using_test_calibration or self.test_mode:
                        self.test_pose_pub.publish(pose_msg)
                    else:
                        self.pose_pub.publish(pose_msg)

                    # 카메라와 마커 사이 거리
                    distance = np.linalg.norm(tvec)

                    cv2.putText(
                        frame,
                        f'X: {tvec[0]:.3f} Y: {tvec[1]:.3f} Z: {tvec[2]:.3f}',
                        (10, 90),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (0, 255, 0),
                        2
                    )

                    cv2.putText(
                        frame,
                        f'Distance: {distance:.3f} m',
                        (10, 120),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 255, 0),
                        2
                    )

                    # 광축에서 마커 중심까지 옆으로 떨어진 거리 (카메라 x, y)
                    center_offset = float(np.hypot(tvec[0], tvec[1]))
                    if center_offset > self.center_offset_threshold:
                        border_color = self.BORDER_FAR
                    cv2.putText(
                        frame,
                        f'Center offset: {center_offset * 100:.1f} cm',
                        (10, 150),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        border_color,
                        2
                    )

            # 마커 테두리 및 ID 표시 (색은 위에서 정함). drawDetectedMarkers는 선 굵기를
            # 못 바꿔서 직접 그린다: 어두운 바탕선 위에 밝은 색 선.
            for i, c in enumerate(corners):
                pts = c.reshape(-1, 1, 2).astype(np.int32)
                cv2.polylines(frame, [pts], True, (0, 0, 0), self.border_thickness + 2, cv2.LINE_AA)
                cv2.polylines(frame, [pts], True, border_color, self.border_thickness, cv2.LINE_AA)
                if ids is not None and i < len(ids):
                    x0, y0 = pts[0, 0]
                    cv2.putText(frame, f'id={int(ids[i][0])}', (int(x0), int(y0) - 8),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, border_color, 2, cv2.LINE_AA)

        else:

            cv2.putText(
                frame,
                'Marker Not Detected',
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255),
                2
            )

        # 테스트 모드 표시
        if self.test_mode:

            cv2.putText(
                frame,
                'TEST MODE',
                (10, height - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 165, 255),
                2
            )

        # OpenCV -> ROS Image
        out_msg = self.bridge.cv2_to_imgmsg(
            frame, encoding='bgr8'
        )

        out_msg.header = msg.header

        # 결과 이미지 Publish
        self.image_pub.publish(out_msg)
    
    @staticmethod
    def touches_edge(corner, shape, margin=2.0):
        h, w = shape[:2]
        c = np.asarray(corner).reshape(4, 2)
        return bool(np.any(c[:, 0] < margin) or np.any(c[:, 0] > w - 1 - margin)
                    or np.any(c[:, 1] < margin) or np.any(c[:, 1] > h - 1 - margin))

    def seed_tracker(self, gray, corner, marker_id):
        # 정상 검출된 마커 안쪽에서 특징점을 뽑고, 각 점의 마커 평면 좌표를 기록
        corner = np.asarray(corner, dtype=np.float32).reshape(4, 2)
        mask = np.zeros(gray.shape, dtype=np.uint8)
        cv2.fillConvexPoly(mask, corner.astype(np.int32), 255)
        points = cv2.goodFeaturesToTrack(
            gray, maxCorners=80, qualityLevel=0.01, minDistance=5, mask=mask)
        points = corner.reshape(-1, 1, 2) if points is None else np.vstack(
            [points.astype(np.float32), corner.reshape(-1, 1, 2)])
        image_to_plane = cv2.getPerspectiveTransform(corner, self.marker_plane_corners)
        self.track_plane = cv2.perspectiveTransform(points, image_to_plane).reshape(-1, 2)
        self.track_points = points
        self.track_id = marker_id
        self.track_area = cv2.contourArea(corner)
        self.last_detect_time = time.monotonic()

    def track_marker(self, gray):
        # 이전 프레임의 특징점을 optical flow 로 따라가 마커 네 꼭짓점을 복원 (화면 밖이어도 됨)
        if (self.prev_gray is None or self.track_points is None
                or self.last_detect_time is None
                or time.monotonic() - self.last_detect_time > self.track_timeout):
            self.track_points = None
            return None
        next_points, status, _ = cv2.calcOpticalFlowPyrLK(
            self.prev_gray, gray, self.track_points, None,
            winSize=(21, 21), maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
        if next_points is None:
            self.track_points = None
            return None
        h, w = gray.shape
        xy = next_points.reshape(-1, 2)
        good = ((status.reshape(-1) == 1)
                & (xy[:, 0] >= 0) & (xy[:, 0] < w) & (xy[:, 1] >= 0) & (xy[:, 1] < h))
        if good.sum() < self.track_min_points:
            self.track_points = None
            return None
        plane = self.track_plane[good]
        image = next_points[good]
        plane_to_image, inliers = cv2.findHomography(
            plane.reshape(-1, 1, 2), image, cv2.RANSAC, 3.0)
        if plane_to_image is None or inliers is None or inliers.sum() < self.track_min_points:
            self.track_points = None
            return None
        estimated = cv2.perspectiveTransform(
            self.marker_plane_corners.reshape(-1, 1, 2), plane_to_image).reshape(4, 2)
        # 크기가 갑자기 크게 변하면 잘못 따라간 것으로 보고 포기
        area = cv2.contourArea(estimated.astype(np.float32))
        if not np.all(np.isfinite(estimated)) or not (0.5 < area / self.track_area < 2.0):
            self.track_points = None
            return None
        keep = inliers.reshape(-1) == 1
        self.track_points = image[keep]
        self.track_plane = plane[keep]
        return estimated.astype(np.float32)

    def my_estimatePoseSingleMarkers(self, corners, ids):

        # 마커 좌표
        object_points = np.array([
            [-self.marker_length / 2, self.marker_length / 2, 0],
            [self.marker_length / 2, self.marker_length / 2, 0],
            [self.marker_length / 2, -self.marker_length / 2, 0],
            [-self.marker_length / 2, -self.marker_length / 2, 0]
        ], dtype=np.float32)

        if ids is None or len(ids) == 0:
            return None

        # 첫 번째 마커 사용
        corner = corners[0][0]

        try:

            # solvePnP를 사용하여 3차원 위치 추정
            success, rvec, tvec = cv2.solvePnP(
                object_points,
                corner,
                self.camera_matrix,
                self.dist_coeffs
            )

            if not success:
                return None

            if not np.all(np.isfinite(rvec)):
                return None

            if not np.all(np.isfinite(tvec)):
                return None

            if tvec.flatten()[2] <= 0:
                return None

            # Quaternion 변환
            R = Rotation.from_rotvec(rvec.flatten())
            quaternion = R.as_quat()

            return rvec, tvec, quaternion

        except (cv2.error, ValueError) as e:

            self.get_logger().warn(
                f'Pose estimation failed: {e}'
            )

            return None

def main(args=None):
    rclpy.init(args=args)
    node = ArucoDetectorNode_Realsense()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()

