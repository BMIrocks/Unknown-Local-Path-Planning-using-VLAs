#ifndef VFH_PLANNER_H
#define VFH_PLANNER_H

// VFH+ (Vector Field Histogram Plus) Local Planner
// VFH+ Enhancements over basic VFH:
//   1. Obstacle enlargement by robot radius + safety distance
//   2. Hysteresis thresholding (tau_high / tau_low) for stable binary histogram
//   3. Masked polar histogram — sectors unreachable due to turning radius are blocked
//   4. Three-component cost function (goal + heading + previous direction)
//   5. Wide/narrow valley distinction for candidate selection

#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <rclcpp/rclcpp.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <geometry_msgs/msg/twist.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <sensor_msgs/msg/laser_scan.hpp>
#include <std_msgs/msg/bool.hpp>
#include <visualization_msgs/msg/marker.hpp>
#include <visualization_msgs/msg/marker_array.hpp>

#include <tf2/utils.h>
#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_listener.h>
#include <tf2_geometry_msgs/tf2_geometry_msgs.hpp>

#include <Eigen/Dense>

class VFHPlanner : public rclcpp::Node
{
public:
    VFHPlanner();

private:
    // ---- Callbacks ----
    void goal_callback(const geometry_msgs::msg::PoseStamped::SharedPtr msg);
    void scan_callback(const sensor_msgs::msg::LaserScan::SharedPtr msg);
    void odom_callback(const nav_msgs::msg::Odometry::SharedPtr msg);
    void timer_callback();

    // ---- Core VFH+ algorithm ----
    geometry_msgs::msg::Twist calc_cmd_vel();
    bool can_move();

    // VFH+ pipeline stages
    std::vector<double> build_polar_histogram(
        const sensor_msgs::msg::LaserScan & scan);
    std::vector<double> smooth_histogram(const std::vector<double> & histogram);
    std::vector<bool> threshold_histogram_hysteresis(
        const std::vector<double> & histogram);
    std::vector<bool> mask_histogram(const std::vector<bool> & binary_hist,
                                     double current_speed);
    double select_best_direction(const std::vector<bool> & masked_hist,
                                 double goal_angle);


    // ---- Visualization ----
    void visualize_histogram(const std::vector<double> & smoothed_hist,
                             const std::vector<bool> & binary_hist,
                             const std::vector<bool> & masked_hist,
                             double chosen_angle);
    void visualize_direction(double angle, double speed);

    // ---- Parameters ----
    void load_params();

    // Utility
    static double normalize_angle(double angle);
    double sector_to_angle(int sector) const;
    int angle_to_sector(double angle) const;
    double angular_diff(double a, double b) const;
    double compute_max_steerable_angle(double speed, bool left) const;

    // Publishers
    rclcpp::Publisher<geometry_msgs::msg::Twist>::SharedPtr velocity_pub_;
    rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr histogram_pub_;
    rclcpp::Publisher<visualization_msgs::msg::Marker>::SharedPtr selected_trajectory_pub_;
    rclcpp::Publisher<std_msgs::msg::Bool>::SharedPtr finish_flag_pub_;

    // Subscribers
    rclcpp::Subscription<geometry_msgs::msg::PoseStamped>::SharedPtr goal_sub_;
    rclcpp::Subscription<sensor_msgs::msg::LaserScan>::SharedPtr scan_sub_;
    rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odom_sub_;

    // Timer
    rclcpp::TimerBase::SharedPtr timer_;

    // TF
    std::shared_ptr<tf2_ros::Buffer> tf_buffer_;
    std::shared_ptr<tf2_ros::TransformListener> tf_listener_;

    // State
    std::optional<geometry_msgs::msg::PoseStamped> goal_msg_;
    geometry_msgs::msg::Twist current_cmd_vel_;
    sensor_msgs::msg::LaserScan::SharedPtr latest_scan_;
    bool odom_updated_;
    bool scan_updated_;
    int odom_not_subscribe_count_;
    int scan_not_subscribe_count_;
    double prev_chosen_angle_;
    double current_robot_speed_;

    // Hysteresis state
    std::vector<bool> prev_binary_hist_;


    // -- VFH+ algorithm parameters --
    int num_sectors_;
    double threshold_high_;
    double threshold_low_;
    int smoothing_window_;
    int min_valley_width_;
    int wide_valley_threshold_;
    double max_obs_dist_;

    double robot_radius_;
    double safety_dist_;
    double min_turning_radius_;

    double mu1_;
    double mu2_;
    double mu3_;

    // -- Robot parameters --
    std::string robot_frame_;
    std::string global_frame_;
    double goal_threshold_;
    double max_linear_vel_;
    double max_angular_vel_;
    double angular_threshold_;

    // PID
    double pid_kp_;
    double pid_ki_;
    double pid_kd_;
    double prev_angular_error_;
    double integral_error_;

    // -- Viz / timing --
    double hz_;
    double v_path_width_;
    int subscribe_count_th_;

    // ========== Performance Metrics ==========
    double metric_path_length_;
    double metric_prev_x_;
    double metric_prev_y_;
    bool metric_has_prev_pos_;
    rclcpp::Time metric_start_time_;
    bool metric_timing_active_;
    double metric_smoothness_sum_;
    double metric_prev_cmd_angular_;
    bool metric_has_prev_cmd_;
    int metric_cmd_count_;
    double metric_stuck_x_;
    double metric_stuck_y_;
    rclcpp::Time metric_last_move_time_;
    int metric_stuck_count_;
    bool metric_logged_;
    static constexpr double STUCK_DIST_TH = 0.05;
    static constexpr double STUCK_TIME_TH = 3.0;
};

#endif // VFH_PLANNER_H
