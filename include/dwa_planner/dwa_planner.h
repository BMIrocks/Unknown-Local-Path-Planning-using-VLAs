// Copyright 2020 amsl
// ROS2 Humble conversion of amslabtech/dwa_planner

#ifndef DWA_PLANNER__DWA_PLANNER_H_
#define DWA_PLANNER__DWA_PLANNER_H_

#include <rclcpp/rclcpp.hpp>
#include <geometry_msgs/msg/twist.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <geometry_msgs/msg/pose_array.hpp>
#include <sensor_msgs/msg/laser_scan.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <nav_msgs/msg/path.hpp>
#include <std_msgs/msg/bool.hpp>
#include <std_msgs/msg/float64.hpp>
#include <std_msgs/msg/color_rgba.hpp>
#include <visualization_msgs/msg/marker.hpp>
#include <visualization_msgs/msg/marker_array.hpp>

#include <tf2_ros/transform_listener.h>
#include <tf2_ros/buffer.h>
#include <tf2_geometry_msgs/tf2_geometry_msgs.hpp>
#include <tf2/utils.h>

#include <Eigen/Dense>

#include <string>
#include <vector>
#include <utility>
#include <optional>
#include <algorithm>
#include <cmath>
#include <cfloat>

class DWAPlanner : public rclcpp::Node
{
public:
    DWAPlanner();

    class State
    {
    public:
        State();
        State(double x, double y, double yaw, double velocity, double yawrate);
        double x_, y_, yaw_, velocity_, yawrate_;
    };

    class Window
    {
    public:
        Window();
        void show(const rclcpp::Logger & logger);
        double min_velocity_, max_velocity_, min_yawrate_, max_yawrate_;
    };

    class Cost
    {
    public:
        Cost();
        Cost(float obs, float goal, float speed, float path, float total);
        void show(const rclcpp::Logger & logger);
        void calc_total_cost();
        float obs_cost_, to_goal_cost_, speed_cost_, path_cost_, total_cost_;
    };

private:
    void load_params();
    void print_params();

    // Callbacks
    void goal_callback(const geometry_msgs::msg::PoseStamped::SharedPtr msg);
    void scan_callback(const sensor_msgs::msg::LaserScan::SharedPtr msg);
    void odom_callback(const nav_msgs::msg::Odometry::SharedPtr msg);
    void target_velocity_callback(const geometry_msgs::msg::Twist::SharedPtr msg);
    void dist_to_goal_th_callback(const std_msgs::msg::Float64::SharedPtr msg);

    // Main timer callback
    void timer_callback();

    // Core DWA
    bool can_move();
    geometry_msgs::msg::Twist calc_cmd_vel();
    std::vector<State> dwa_planning(
        const Eigen::Vector3d & goal,
        std::vector<std::pair<std::vector<State>, bool>> & trajectories);
    Window calc_dynamic_window();
    std::vector<State> generate_trajectory(double velocity, double yawrate);
    std::vector<State> generate_trajectory(double yawrate, const Eigen::Vector3d & goal);
    Cost evaluate_trajectory(const std::vector<State> & trajectory, const Eigen::Vector3d & goal);
    void normalize_costs(std::vector<Cost> & costs);
    void motion(State & state, double velocity, double yawrate);

    // Cost functions
    float calc_obs_cost(const std::vector<State> & traj);
    float calc_to_goal_cost(const std::vector<State> & traj, const Eigen::Vector3d & goal);
    float calc_speed_cost(const std::vector<State> & traj);

    // Obstacle handling
    void create_obs_list(const sensor_msgs::msg::LaserScan & scan);

    // Direction adjustment
    bool can_adjust_robot_direction(const Eigen::Vector3d & goal);

    // Visualization
    visualization_msgs::msg::Marker create_marker_msg(
        int id, double scale,
        const std_msgs::msg::ColorRGBA & color,
        const std::vector<State> & trajectory);
    void visualize_trajectory(const std::vector<State> & trajectory);
    void visualize_trajectories(
        const std::vector<std::pair<std::vector<State>, bool>> & trajectories);

    // Parameters
    std::string robot_frame_;
    std::string global_frame_;
    double hz_;
    double target_velocity_;
    double max_velocity_;
    double min_velocity_;
    double max_yawrate_;
    double min_yawrate_;
    double max_in_place_yawrate_;
    double min_in_place_yawrate_;
    double max_acceleration_;
    double max_deceleration_;
    double max_d_yawrate_;
    double sim_period_;
    double angle_resolution_;
    double predict_time_;
    double sleep_time_after_finish_;
    double obs_cost_gain_;
    double to_goal_cost_gain_;
    double speed_cost_gain_;
    double dist_to_goal_th_;
    double turn_direction_th_;
    double angle_to_goal_th_;
    double sim_direction_;
    double slow_velocity_th_;
    double obs_range_;
    double robot_radius_;
    double footprint_padding_;
    double v_path_width_;
    bool use_speed_cost_;
    int velocity_samples_;
    int yawrate_samples_;
    int sim_time_samples_;
    int subscribe_count_th_;

    // State
    bool odom_updated_;
    bool scan_updated_;
    bool has_reached_;
    int odom_not_subscribe_count_;
    int scan_not_subscribe_count_;

    // ROS interfaces
    rclcpp::Publisher<geometry_msgs::msg::Twist>::SharedPtr velocity_pub_;
    rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr candidate_trajectories_pub_;
    rclcpp::Publisher<visualization_msgs::msg::Marker>::SharedPtr selected_trajectory_pub_;
    rclcpp::Publisher<std_msgs::msg::Bool>::SharedPtr finish_flag_pub_;

    rclcpp::Subscription<geometry_msgs::msg::PoseStamped>::SharedPtr goal_sub_;
    rclcpp::Subscription<sensor_msgs::msg::LaserScan>::SharedPtr scan_sub_;
    rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odom_sub_;
    rclcpp::Subscription<geometry_msgs::msg::Twist>::SharedPtr target_velocity_sub_;
    rclcpp::Subscription<std_msgs::msg::Float64>::SharedPtr dist_to_goal_th_sub_;

    rclcpp::TimerBase::SharedPtr timer_;

    // TF2
    std::shared_ptr<tf2_ros::Buffer> tf_buffer_;
    std::shared_ptr<tf2_ros::TransformListener> tf_listener_;

    // Data
    geometry_msgs::msg::Twist current_cmd_vel_;
    std::optional<geometry_msgs::msg::PoseStamped> goal_msg_;
    geometry_msgs::msg::PoseArray obs_list_;
    std_msgs::msg::Bool has_finished_;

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

#endif  // DWA_PLANNER__DWA_PLANNER_H_
