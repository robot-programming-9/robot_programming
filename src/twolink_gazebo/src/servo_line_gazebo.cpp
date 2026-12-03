// Draws the camera -> marker line from marker_visualizer.py in Gazebo.
//
// marker_visualizer.py publishes the line on /marker/visualization (ns "servo_line",
// LINE_LIST in the URDF world frame). The `gz marker` CLI needs about a second per
// call, so this node keeps one ignition-transport connection open and redraws the
// line as a thin cylinder at the message rate. Visualization only: it never sends
// robot commands.

#include <array>
#include <cmath>
#include <vector>

#include <ignition/math/Pose3.hh>
#include <ignition/math/Quaternion.hh>
#include <ignition/math/Vector3.hh>
#include <ignition/msgs/marker.pb.h>
#include <ignition/msgs/Utility.hh>
#include <ignition/transport/Node.hh>
#include <rclcpp/rclcpp.hpp>
#include <visualization_msgs/msg/marker.hpp>

using visualization_msgs::msg::Marker;
using ignition::math::Quaterniond;
using ignition::math::Vector3d;

class ServoLineGazebo : public rclcpp::Node
{
public:
  ServoLineGazebo()
  : Node("servo_line_gazebo")
  {
    // Must match the spawn_entity.py -x -y -z in gazebo.launch.py, like marker_visualizer.
    const auto offset = declare_parameter<std::vector<double>>(
      "robot_spawn_xyz", {0.4, 0.05, 1.015});
    if (offset.size() == 3) {
      offset_ = Vector3d(offset[0], offset[1], offset[2]);
    }
    width_ = declare_parameter<double>("line_width", 0.006);
    ns_ = declare_parameter<std::string>("namespace", "servo_line");

    sub_ = create_subscription<Marker>(
      "/marker/visualization", 10,
      [this](const Marker::SharedPtr msg) {on_marker(*msg);});
    RCLCPP_INFO(get_logger(), "drawing /marker/visualization ns \"%s\" in Gazebo", ns_.c_str());
  }

  ~ServoLineGazebo() override
  {
    remove();
  }

private:
  void on_marker(const Marker & m)
  {
    if (m.ns != ns_) {
      return;
    }
    if (m.action != Marker::ADD || m.points.size() < 2) {
      remove();
      return;
    }
    const Vector3d a = Vector3d(m.points[0].x, m.points[0].y, m.points[0].z) + offset_;
    const Vector3d b = Vector3d(m.points[1].x, m.points[1].y, m.points[1].z) + offset_;
    const Vector3d d = b - a;
    const double length = d.Length();
    if (length < 1e-4) {
      remove();
      return;
    }

    // A Gazebo cylinder runs along its local z axis: rotate z onto the line direction.
    const Vector3d z = Vector3d::UnitZ;
    const Vector3d dir = d / length;
    Quaterniond q;
    const double c = z.Dot(dir);
    if (c < -0.999999) {
      q = Quaterniond(Vector3d::UnitX, M_PI);
    } else {
      const Vector3d axis = z.Cross(dir);
      q = Quaterniond(1.0 + c, axis.X(), axis.Y(), axis.Z());
      q.Normalize();
    }

    ignition::msgs::Marker g;
    g.set_ns(ns_);
    // Gazebo gives id 0 a new random id on every message, which would add a new
    // cylinder each update instead of moving the old one. Use a fixed non-zero id.
    g.set_id(static_cast<uint64_t>(m.id) + 1);
    g.set_action(ignition::msgs::Marker::ADD_MODIFY);
    g.set_type(ignition::msgs::Marker::CYLINDER);
    ignition::msgs::Set(g.mutable_pose(), ignition::math::Pose3d((a + b) * 0.5, q));
    ignition::msgs::Set(g.mutable_scale(), Vector3d(width_, width_, length));
    g.mutable_material()->mutable_script()->set_name(material(m));
    node_.Request("/marker", g);
    drawn_ = true;
  }

  static const char * material(const Marker & m)
  {
    if (m.color.g > 0.5 && m.color.r < 0.5) {
      return "Gazebo/Green";
    }
    if (m.color.r > 0.5 && m.color.g < 0.5) {
      return "Gazebo/Red";
    }
    return "Gazebo/Grey";
  }

  void remove()
  {
    if (!drawn_) {
      return;
    }
    ignition::msgs::Marker g;
    g.set_ns(ns_);
    g.set_action(ignition::msgs::Marker::DELETE_ALL);
    node_.Request("/marker", g);
    drawn_ = false;
  }

  ignition::transport::Node node_;
  rclcpp::Subscription<Marker>::SharedPtr sub_;
  Vector3d offset_{0.4, 0.05, 1.015};
  double width_{0.006};
  std::string ns_;
  bool drawn_{false};
};

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<ServoLineGazebo>());
  rclcpp::shutdown();
  return 0;
}
