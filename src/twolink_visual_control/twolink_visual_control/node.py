"""ROS2 visual servo: dry-run by default, explicit motion gates and telemetry."""
import csv
from pathlib import Path
import time
import numpy as np
import rclpy
from rclpy.node import Node
from rcl_interfaces.msg import SetParametersResult
from geometry_msgs.msg import Pose, PoseStamped
from std_msgs.msg import Bool, Float64, Float64MultiArray, String
from scipy.spatial.transform import Rotation
from twolink_msgs.msg import CMD, XYpos
from .core import Model, marker_transform, step, residual, normal_toward_camera
from .runtime import DetectionGate, MarkerFilter, validate_tuning, limit_command, limit_accel
from .visualization import camera_poses


DEFAULTS = dict(marker_topic='/marker/pose', state_topic='/robot_state',
    detected_topic='/marker/detected', preview_topic='/visual_servoing/preview_command',
    telemetry_prefix='/visual_servoing', base_frame='base_link', enable_motion=False, calibration_confirmed=False,
    require_detection=True, hardware_stop_confirmed=False, detected_timeout=0.35,
    max_input_skew=0.15, min_marker_depth=0.05, max_marker_depth=1.0,
    filter_alpha=1.0, csv_path='', algorithm='hybrid',
    l1=0.143, h1=0.128, h2=0.052, camera_xyz=[0.100,0.,0.030], camera_rpy=[0.,0.,0.],
    joint_sign=[1.,1.], joint_offset=[0.,0.], joint_min=[-1.,0.2], joint_max=[1.,2.8],
    target_distance=0.25, control_hz=20., gain=0.35, damping=0.02,
    weights=[1.,1.,0.10], deadband=[0.003,0.005,0.035],
    max_joint_rate=0.15, marker_timeout=0.35, state_timeout=0.35,
    latch_on_marker_loss=True, joint_rate_scale=[1.,1.], max_joint_accel=[0.,0.],
    joint_range_tolerance=0.02)
TUNABLE = {'target_distance','gain','damping','weights','deadband','filter_alpha','max_joint_rate'}


class VisualServo(Node):
    def __init__(self):
        super().__init__('visual_servoing')
        for k,v in DEFAULTS.items(): self.declare_parameter(k,v)
        p = {k:self.get_parameter(k).value for k in DEFAULTS}
        self.p = p
        self.live = p['enable_motion']
        if p['algorithm'] not in ('ik','dls','hybrid'):
            raise ValueError('invalid algorithm')
        if self.live and p['algorithm'] != 'hybrid':
            raise ValueError('experimental IK/DLS modes are dry-run only in V1.5')
        if self.live and not (p['calibration_confirmed'] and p['require_detection'] and p['hardware_stop_confirmed']):
            raise ValueError('motion refused: calibration, verified hardware stop and detection gate required')
        if self.live and (p['marker_topic'],p['state_topic'],p['detected_topic']) != ('/marker/pose','/robot_state','/marker/detected'):
            raise ValueError('motion refused: live mode requires actual team input topics')
        # Check resolved name as well as requested names (ROS remapping).
        actual = tuple(self.resolve_topic_name(p[k]) for k in ('marker_topic','state_topic','detected_topic'))
        if self.live and actual != ('/marker/pose','/robot_state','/marker/detected'):
            raise ValueError('motion refused: input remap')
        self.topic = '/des_value' if self.live else p['preview_topic']
        resolved = self.resolve_topic_name(self.topic)
        if (self.live and resolved != '/des_value') or (not self.live and resolved not in ('/visual_servoing/preview_command','/sim/visual_servoing/preview_command','/test/visual_servoing/preview_command')):
            raise ValueError('unsafe command topic or remap')
        self.model = Model(p['l1'],p['h1'],p['h2'],p['camera_xyz'],p['camera_rpy'],p['joint_sign'],p['joint_offset'])
        self.lo,self.hi = np.asarray(p['joint_min']),np.asarray(p['joint_max'])
        if self.lo.shape != (2,) or self.hi.shape != (2,) or not np.all(np.isfinite(np.r_[self.lo,self.hi])) or np.any(self.lo>=self.hi):
            raise ValueError('invalid limits')
        validate_tuning(p)
        self.q=self.T=None; self.qt=self.mt=0.; self.last=None; self.last_time=None; self.last_vel=np.zeros(2)
        self.latched=False; self.last_log=0.; self.last_status=None
        self.gate=DetectionGate(); self.filter=MarkerFilter(); self.filtered_seq=None; self.seq=0
        self.sub_state=self.create_subscription(XYpos,p['state_topic'],self.state_cb,10)
        self.sub_marker=self.create_subscription(Pose,p['marker_topic'],self.marker_cb,10)
        self.sub_detected=self.create_subscription(Bool,p['detected_topic'],self.detected_cb,10)
        self.pub=self.create_publisher(CMD,self.topic,10)
        prefix=p['telemetry_prefix'].rstrip('/')
        self.error_pub=self.create_publisher(Float64MultiArray,prefix+'/error',10)
        self.target_pub=self.create_publisher(Float64MultiArray,prefix+'/target_joint',10)
        self.status_pub=self.create_publisher(String,prefix+'/status',10)
        if not p['base_frame'] or p['base_frame'].startswith('/'):
            raise ValueError('invalid base_frame')
        self.current_camera_pub=self.create_publisher(PoseStamped,prefix+'/current_camera',10)
        self.target_camera_pub=self.create_publisher(PoseStamped,prefix+'/target_camera',10)
        self.commanded_camera_pub=self.create_publisher(PoseStamped,prefix+'/commanded_camera',10)
        self.distance_pub=self.create_publisher(Float64,prefix+'/target_distance',10)
        self.csv_file=None; self.writer=None
        if p['csv_path']:
            path=Path(p['csv_path']).expanduser()
            path.parent.mkdir(parents=True,exist_ok=True)
            self.csv_file=path.open('x',newline='',encoding='utf-8')
            self.writer=csv.writer(self.csv_file)
            self.writer.writerow(['unix_time','status','q1_rad','q2_rad','cmd1_rad','cmd2_rad',
                                  'x_m','depth_error_m','yaw_rad','vertical_m','weighted_error'])
            self.csv_file.flush()
        self.add_on_set_parameters_callback(self.update_parameters)
        self.timer=self.create_timer(1./p['control_hz'],self.tick)
        self.get_logger().info('LIVE' if self.live else 'DRY RUN: no /des_value publication')

    def update_parameters(self, params):
        # Only dry-run tuning can change at runtime. All physical/safety/mode changes require restart.
        if self.live or any(x.name not in TUNABLE for x in params):
            return SetParametersResult(successful=False,reason='restart required; runtime tuning only in dry-run')
        new=dict(self.p); new.update({x.name:x.value for x in params})
        try: validate_tuning(new)
        except (ValueError,TypeError) as ex:
            return SetParametersResult(successful=False,reason=str(ex))
        if new['filter_alpha'] != self.p['filter_alpha']:
            self.filter.reset(); self.filtered_seq=None
        self.p=new
        return SetParametersResult(successful=True)

    def state_cb(self,msg):
        q=np.array([msg.qpos1,msg.qpos2],float)
        self.q=q if np.all(np.isfinite(q)) else None
        self.qt=time.monotonic()
        if self.q is None: self.fault('invalid robot_state')

    def marker_cb(self,msg):
        p,o=msg.position,msg.orientation
        try: self.T=marker_transform([p.x,p.y,p.z],[o.x,o.y,o.z,o.w])
        except ValueError: self.T=None
        self.mt=time.monotonic(); self.seq+=1
        if self.T is None: self.fault('invalid marker pose')

    def detected_cb(self,msg):
        self.gate.update(msg.data,time.monotonic())
        if not msg.data and self.p['require_detection']:
            self.T=None; self.filter.reset(); self.filtered_seq=None
            # Latch immediately, even if false/true arrives between timer ticks.
            self.fault('marker not detected',marker_loss=True)

    def report(self,s):
        now=time.monotonic()
        if now-self.last_log>1.:
            self.get_logger().info(s); self.last_log=now

    def telemetry(self,status,cmd=None,e=None,vertical=None):
        text=String(); text.data=status; self.status_pub.publish(text)
        self.distance_pub.publish(Float64(data=float(self.p['target_distance'])))
        error=None
        if e is not None:
            error=[*map(float,e),float(vertical),float(np.linalg.norm(np.asarray(self.p['weights'])*e))]
            msg=Float64MultiArray(); msg.data=error; self.error_pub.publish(msg)
        if cmd is not None:
            msg=Float64MultiArray(); msg.data=list(map(float,cmd)); self.target_pub.publish(msg)
        if self.writer is not None and (cmd is not None or status!=self.last_status):
            try:
                self.writer.writerow([time.time(),status,*(self.q if self.q is not None else ['','']),
                    *(cmd if cmd is not None else ['','']),*(error if error is not None else ['']*5)])
                self.csv_file.flush()
            except OSError as ex:
                self.get_logger().error('CSV recording disabled: '+str(ex)); self.writer=None
        self.last_status=status

    def publish_camera_poses(self, poses):
        # This is computation time, not the original camera acquisition timestamp.
        stamp=self.get_clock().now().to_msg()
        for pub,T in zip((self.current_camera_pub,self.target_camera_pub,self.commanded_camera_pub),poses):
            msg=PoseStamped(); msg.header.frame_id=self.p['base_frame']; msg.header.stamp=stamp
            p=T[:3,3]; q=Rotation.from_matrix(T[:3,:3]).as_quat()
            msg.pose.position.x,msg.pose.position.y,msg.pose.position.z=map(float,p)
            msg.pose.orientation.x,msg.pose.orientation.y,msg.pose.orientation.z,msg.pose.orientation.w=map(float,q)
            pub.publish(msg)

    def fault(self,s,marker_loss=False):
        # latch_on_marker_loss=False: losing the marker only pauses tracking (no new
        # commands, board holds the last target) and resumes when it is seen again.
        # Every other fault still latches.
        hold=marker_loss and not self.p['latch_on_marker_loss']
        if self.live and self.last is not None and not self.latched and not hold:
            self.latched=True
            self.get_logger().error('FAULT LATCHED: '+s+'; use verified hardware stop; restart only after inspection')
        else: self.report(s)
        self.filter.reset(); self.filtered_seq=None
        if not self.live: self.last=None; self.last_time=None
        prefix='FAULT_LATCHED: ' if self.latched else ('HOLD: ' if hold and self.last is not None else 'WAITING: ')
        self.telemetry(prefix+s)
        # Silence is NOT a verified hardware stop. Do not invent an emergency command.

    def tick(self):
        if self.latched:
            self.telemetry(self.last_status or 'FAULT_LATCHED'); return
        p=self.p; now=time.monotonic()
        if self.live and self.count_publishers('/des_value')>1:
            self.fault('another command publisher detected'); return
        if self.q is None or now-self.qt>p['state_timeout']:
            self.fault('waiting/stale robot_state'); return
        if self.T is None or now-self.mt>p['marker_timeout']:
            self.fault('waiting/stale marker pose',marker_loss=True); return
        if p['require_detection'] and not self.gate.ready(now,p['detected_timeout'],self.mt):
            self.fault('waiting/stale marker detection',marker_loss=True); return
        if abs(self.qt-self.mt)>p['max_input_skew']:
            self.fault('robot/marker receive-time mismatch'); return
        if not p['min_marker_depth']<=self.T[2,3]<=p['max_marker_depth']:
            self.fault('marker depth outside configured range',marker_loss=True); return
        # Per-joint speed cap: joint2 (camera link) usually has to move further than joint1.
        rate=p['max_joint_rate']*np.asarray(p['joint_rate_scale'],float)
        max_step=rate/p['control_hz']
        if self.last_time is not None:
            max_step=np.minimum(max_step,rate*max(0.,now-self.last_time))
        try:
            T_BC=self.model.fk(self.q)
            # Raw Pose has no header: use latest feedback, not guaranteed synchronized.
            if self.seq!=self.filtered_seq:
                self.filter.update(T_BC @ self.T,p['filter_alpha']); self.filtered_seq=self.seq
            # No filtering by default: keep original camera-relative input behavior.
            T_CM=self.T if p['filter_alpha']==1 else np.linalg.inv(T_BC) @ self.filter.T
            cmd,e,vertical=step(self.model,self.q,T_CM,p['target_distance'],p['weights'],p['damping'],p['gain'],max_step,self.lo,self.hi,p['deadband'],algorithm=p['algorithm'],range_tolerance=p['joint_range_tolerance'])
            # Feedback may sit up to joint_range_tolerance past a limit (motor overshoot);
            # bound the step around its in-range projection so commands stay inside the limits.
            q_ref=np.clip(self.q,self.lo,self.hi)
            cmd=limit_command(cmd,q_ref,self.last,self.lo,self.hi,max_step)
            # Ramp commanded speed (heavy joint1 jerks on abrupt speed changes). After a
            # pause (HOLD/wait) start again from rest. Safety bounds are re-applied after.
            if self.last_time is None or now-self.last_time>2.5/p['control_hz']: self.last_vel=np.zeros(2)
            cmd,vel=limit_accel(cmd,self.last,self.last_vel,1./p['control_hz'],p['max_joint_accel'])
            cmd=limit_command(cmd,q_ref,self.last,self.lo,self.hi,max_step)
            if self.last is not None: vel=(cmd-self.last)*p['control_hz']
            # Telemetry is raw observation, not filtered controller residual.
            T_BM=T_BC @ self.T
            e,raw_p=residual(self.model,self.q,T_BM,normal_toward_camera(T_BM,T_BC[:3,3]),p['target_distance'])
            vertical=raw_p[1]
        except (ValueError,np.linalg.LinAlgError) as ex:
            self.fault(str(ex)); return
        msg=CMD(); msg.q1des=float(cmd[0]); msg.q2des=float(cmd[1]); self.pub.publish(msg)
        self.last=cmd.copy(); self.last_time=now; self.last_vel=vel
        self.telemetry('TRACKING_LIVE' if self.live else 'TRACKING_DRY_RUN',cmd,e,vertical)
        # Visualization must not affect the controller's command selection.
        try:
            self.publish_camera_poses(camera_poses(self.model,self.q,cmd,T_CM,p['target_distance']))
        except (ValueError,np.linalg.LinAlgError) as ex:
            self.get_logger().warning('camera visualization unavailable: '+str(ex))
        self.report(f'error x={e[0]:+.4f}m z={e[1]:+.4f}m yaw={np.degrees(e[2]):+.1f}deg vertical={vertical:+.4f}m; q_cmd={cmd}')

    def destroy_node(self):
        if self.csv_file is not None: self.csv_file.close()
        return super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node=None
    try:
        node=VisualServo(); rclpy.spin(node)
    except KeyboardInterrupt: pass
    finally:
        if node is not None: node.destroy_node()
        if rclpy.ok(): rclpy.shutdown()
