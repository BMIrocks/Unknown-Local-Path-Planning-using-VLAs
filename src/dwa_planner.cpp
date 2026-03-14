// Copyright 2020 amsl
// ROS2 Humble conversion of amslabtech/dwa_planner

#include <algorithm>
#include <string>
#include <utility>
#include <vector>

#include "dwa_planner/dwa_planner.h"

DWAPlanner::DWAPlanner()
    : Node("dwa_planner"),
      use_speed_cost_(false),
      odom_updated_(false),
      scan_updated_(false),
      has_reached_(false),
      odom_not_subscribe_count_(0),
      scan_not_subscribe_count_(0)
{
    load_params();
    print_params();

    // TF2
    tf_buffer_ = std::make_shared<tf2_ros::Buffer>(this->get_clock());
    tf_listener_ = std::make_shared<tf2_ros::TransformListener>(*tf_buffer_);

    // Publishers
    velocity_pub_ = this->create_publisher<geometry_msgs::msg::Twist>("/cmd_vel", 1);
    candidate_trajectories_pub_ =
        this->create_publisher<visualization_msgs::msg::MarkerArray>("~/candidate_trajectories", 1);
    selected_trajectory_pub_ =
        this->create_publisher<visualization_msgs::msg::Marker>("~/selected_trajectory", 1);
    finish_flag_pub_ = this->create_publisher<std_msgs::msg::Bool>("~/finish_flag", 1);

    // Subscribers
    goal_sub_ = this->create_subscription<geometry_msgs::msg::PoseStamped>(
        "/goal_pose", 1, std::bind(&DWAPlanner::goal_callback, this, std::placeholders::_1));
    odom_sub_ = this->create_subscription<nav_msgs::msg::Odometry>(
        "/odom", 1, std::bind(&DWAPlanner::odom_callback, this, std::placeholders::_1));
    scan_sub_ = this->create_subscription<sensor_msgs::msg::LaserScan>(
        "/scan", 1, std::bind(&DWAPlanner::scan_callback, this, std::placeholders::_1));
    target_velocity_sub_ = this->create_subscription<geometry_msgs::msg::Twist>(
        "/target_velocity", 1, std::bind(&DWAPlanner::target_velocity_callback, this, std::placeholders::_1));
    dist_to_goal_th_sub_ = this->create_subscription<std_msgs::msg::Float64>(
        "/dist_to_goal_th", 1, std::bind(&DWAPlanner::dist_to_goal_th_callback, this, std::placeholders::_1));

    // Timer
    auto period = std::chrono::duration<double>(1.0 / hz_);
    timer_ = this->create_wall_timer(
        std::chrono::duration_cast<std::chrono::milliseconds>(period),
        std::bind(&DWAPlanner::timer_callback, this));

    // Initialize metrics
    metric_path_length_ = 0.0;
    metric_prev_x_ = 0.0;
    metric_prev_y_ = 0.0;
    metric_has_prev_pos_ = false;
    metric_start_time_ = this->now();
    metric_timing_active_ = false;
    metric_smoothness_sum_ = 0.0;
    metric_prev_cmd_angular_ = 0.0;
    metric_has_prev_cmd_ = false;
    metric_cmd_count_ = 0;
    metric_stuck_x_ = 0.0;
    metric_stuck_y_ = 0.0;
    metric_last_move_time_ = this->now();
    metric_stuck_count_ = 0;
    metric_logged_ = false;

    RCLCPP_INFO(this->get_logger(), "=== DWA Planner (ROS2) initialized ===");
}

// ============ Inner classes ============

DWAPlanner::State::State()
    : x_(0.0), y_(0.0), yaw_(0.0), velocity_(0.0), yawrate_(0.0) {}

DWAPlanner::State::State(double x, double y, double yaw, double velocity, double yawrate)
    : x_(x), y_(y), yaw_(yaw), velocity_(velocity), yawrate_(yawrate) {}

DWAPlanner::Window::Window()
    : min_velocity_(0.0), max_velocity_(0.0), min_yawrate_(0.0), max_yawrate_(0.0) {}

void DWAPlanner::Window::show(const rclcpp::Logger & logger)
{
    RCLCPP_INFO(logger, "Window: vel=[%.3f, %.3f], yaw=[%.3f, %.3f]",
        min_velocity_, max_velocity_, min_yawrate_, max_yawrate_);
}

DWAPlanner::Cost::Cost()
    : obs_cost_(0.0), to_goal_cost_(0.0), speed_cost_(0.0), path_cost_(0.0), total_cost_(0.0) {}

DWAPlanner::Cost::Cost(float obs, float goal, float speed, float path, float total)
    : obs_cost_(obs), to_goal_cost_(goal), speed_cost_(speed), path_cost_(path), total_cost_(total) {}

void DWAPlanner::Cost::show(const rclcpp::Logger & logger)
{
    RCLCPP_INFO(logger, "Cost: total=%.3f (obs=%.3f, goal=%.3f, speed=%.3f, path=%.3f)",
        total_cost_, obs_cost_, to_goal_cost_, speed_cost_, path_cost_);
}

void DWAPlanner::Cost::calc_total_cost()
{
    total_cost_ = obs_cost_ + to_goal_cost_ + speed_cost_ + path_cost_;
}

// ============ Parameter loading ============

void DWAPlanner::load_params()
{
    // Planner parameters
    this->declare_parameter("TARGET_VELOCITY", 0.22);
    this->declare_parameter("PREDICT_TIME", 3.0);
    this->declare_parameter("SIM_TIME_SAMPLES", 10);
    this->declare_parameter("SIM_PERIOD", 0.1);
    this->declare_parameter("SIM_DIRECTION", 1.57);
    this->declare_parameter("SLOW_VELOCITY_TH", 0.1);
    this->declare_parameter("VELOCITY_SAMPLES", 3);
    this->declare_parameter("YAWRATE_SAMPLES", 20);
    this->declare_parameter("OBSTACLE_COST_GAIN", 1.0);
    this->declare_parameter("TO_GOAL_COST_GAIN", 0.8);
    this->declare_parameter("SPEED_COST_GAIN", 0.4);
    this->declare_parameter("PATH_COST_GAIN", 0.4);
    this->declare_parameter("ANGLE_RESOLUTION", 0.087);
    this->declare_parameter("OBS_RANGE", 3.5);
    this->declare_parameter("GOAL_THRESHOLD", 0.3);
    this->declare_parameter("TURN_DIRECTION_THRESHOLD", 0.1);
    this->declare_parameter("ANGLE_TO_GOAL_TH", 3.14159);

    // Robot parameters
    this->declare_parameter("ROBOT_FRAME", std::string("base_footprint"));
    this->declare_parameter("ROBOT_RADIUS", 0.18);
    this->declare_parameter("FOOTPRINT_PADDING", 0.03);
    this->declare_parameter("MAX_VELOCITY", 0.22);
    this->declare_parameter("MIN_VELOCITY", 0.0);
    this->declare_parameter("MAX_YAWRATE", 2.84);
    this->declare_parameter("MIN_YAWRATE", 0.05);
    this->declare_parameter("MAX_IN_PLACE_YAWRATE", 0.6);
    this->declare_parameter("MIN_IN_PLACE_YAWRATE", 0.3);
    this->declare_parameter("MAX_ACCELERATION", 0.5);
    this->declare_parameter("MAX_DECELERATION", 2.0);
    this->declare_parameter("MAX_D_YAWRATE", 3.2);

    // Other parameters
    this->declare_parameter("HZ", 20.0);
    this->declare_parameter("GLOBAL_FRAME", std::string("odom"));
    this->declare_parameter("SUBSCRIBE_COUNT_TH", 3);
    this->declare_parameter("SLEEP_TIME_AFTER_FINISH", 0.5);
    this->declare_parameter("V_PATH_WIDTH", 0.05);

    // Read parameters
    target_velocity_ = this->get_parameter("TARGET_VELOCITY").as_double();
    predict_time_ = this->get_parameter("PREDICT_TIME").as_double();
    sim_time_samples_ = this->get_parameter("SIM_TIME_SAMPLES").as_int();
    sim_period_ = this->get_parameter("SIM_PERIOD").as_double();
    sim_direction_ = this->get_parameter("SIM_DIRECTION").as_double();
    slow_velocity_th_ = this->get_parameter("SLOW_VELOCITY_TH").as_double();
    velocity_samples_ = this->get_parameter("VELOCITY_SAMPLES").as_int();
    yawrate_samples_ = this->get_parameter("YAWRATE_SAMPLES").as_int();
    obs_cost_gain_ = this->get_parameter("OBSTACLE_COST_GAIN").as_double();
    to_goal_cost_gain_ = this->get_parameter("TO_GOAL_COST_GAIN").as_double();
    speed_cost_gain_ = this->get_parameter("SPEED_COST_GAIN").as_double();
    angle_resolution_ = this->get_parameter("ANGLE_RESOLUTION").as_double();
    obs_range_ = this->get_parameter("OBS_RANGE").as_double();
    dist_to_goal_th_ = this->get_parameter("GOAL_THRESHOLD").as_double();
    turn_direction_th_ = this->get_parameter("TURN_DIRECTION_THRESHOLD").as_double();
    angle_to_goal_th_ = this->get_parameter("ANGLE_TO_GOAL_TH").as_double();

    robot_frame_ = this->get_parameter("ROBOT_FRAME").as_string();
    robot_radius_ = this->get_parameter("ROBOT_RADIUS").as_double();
    footprint_padding_ = this->get_parameter("FOOTPRINT_PADDING").as_double();
    max_velocity_ = this->get_parameter("MAX_VELOCITY").as_double();
    min_velocity_ = this->get_parameter("MIN_VELOCITY").as_double();
    max_yawrate_ = this->get_parameter("MAX_YAWRATE").as_double();
    min_yawrate_ = this->get_parameter("MIN_YAWRATE").as_double();
    max_in_place_yawrate_ = this->get_parameter("MAX_IN_PLACE_YAWRATE").as_double();
    min_in_place_yawrate_ = this->get_parameter("MIN_IN_PLACE_YAWRATE").as_double();
    max_acceleration_ = this->get_parameter("MAX_ACCELERATION").as_double();
    max_deceleration_ = this->get_parameter("MAX_DECELERATION").as_double();
    max_d_yawrate_ = this->get_parameter("MAX_D_YAWRATE").as_double();

    hz_ = this->get_parameter("HZ").as_double();
    global_frame_ = this->get_parameter("GLOBAL_FRAME").as_string();
    subscribe_count_th_ = this->get_parameter("SUBSCRIBE_COUNT_TH").as_int();
    sleep_time_after_finish_ = this->get_parameter("SLEEP_TIME_AFTER_FINISH").as_double();
    v_path_width_ = this->get_parameter("V_PATH_WIDTH").as_double();
}

void DWAPlanner::print_params()
{
    RCLCPP_INFO(this->get_logger(), "=== DWA Parameters ===");
    RCLCPP_INFO(this->get_logger(), "TARGET_VELOCITY: %.2f", target_velocity_);
    RCLCPP_INFO(this->get_logger(), "PREDICT_TIME: %.1f, SIM_TIME_SAMPLES: %d", predict_time_, sim_time_samples_);
    RCLCPP_INFO(this->get_logger(), "VELOCITY_SAMPLES: %d, YAWRATE_SAMPLES: %d", velocity_samples_, yawrate_samples_);
    RCLCPP_INFO(this->get_logger(), "OBS_COST_GAIN: %.2f, GOAL_COST_GAIN: %.2f, SPEED_COST_GAIN: %.2f",
        obs_cost_gain_, to_goal_cost_gain_, speed_cost_gain_);
    RCLCPP_INFO(this->get_logger(), "ROBOT_RADIUS: %.3f, OBS_RANGE: %.1f", robot_radius_, obs_range_);
    RCLCPP_INFO(this->get_logger(), "GLOBAL_FRAME: %s, ROBOT_FRAME: %s", global_frame_.c_str(), robot_frame_.c_str());
    RCLCPP_INFO(this->get_logger(), "MAX_VEL: %.2f, MAX_YAWRATE: %.2f, MAX_ACC: %.2f",
        max_velocity_, max_yawrate_, max_acceleration_);
}

// ============ Callbacks ============

void DWAPlanner::goal_callback(const geometry_msgs::msg::PoseStamped::SharedPtr msg)
{
    goal_msg_ = *msg;
    has_reached_ = false;
    RCLCPP_INFO(this->get_logger(), "Goal received: (%.2f, %.2f) in frame '%s'",
        msg->pose.position.x, msg->pose.position.y, msg->header.frame_id.c_str());
    // Reset metrics for new goal
    metric_path_length_ = 0.0;
    metric_has_prev_pos_ = false;
    metric_start_time_ = this->now();
    metric_timing_active_ = true;
    metric_smoothness_sum_ = 0.0;
    metric_has_prev_cmd_ = false;
    metric_cmd_count_ = 0;
    metric_stuck_count_ = 0;
    metric_last_move_time_ = this->now();
    metric_logged_ = false;

    if (goal_msg_.value().header.frame_id != global_frame_)
    {
        try
        {
            geometry_msgs::msg::PoseStamped goal_tmp = goal_msg_.value();
            goal_tmp.header.stamp = rclcpp::Time(0, 0, this->get_clock()->get_clock_type());
            geometry_msgs::msg::PoseStamped transformed;
            tf_buffer_->transform(goal_tmp, transformed, global_frame_,
                tf2::durationFromSec(1.0));
            goal_msg_ = transformed;
        }
        catch (tf2::TransformException & ex)
        {
            RCLCPP_ERROR(this->get_logger(), "Goal transform failed: %s", ex.what());
        }
    }
}

void DWAPlanner::scan_callback(const sensor_msgs::msg::LaserScan::SharedPtr msg)
{
    create_obs_list(*msg);
    scan_not_subscribe_count_ = 0;
    scan_updated_ = true;
}

void DWAPlanner::odom_callback(const nav_msgs::msg::Odometry::SharedPtr msg)
{
    current_cmd_vel_ = msg->twist.twist;
    odom_not_subscribe_count_ = 0;
    odom_updated_ = true;
    // --- Metrics: path length & stuck detection ---
    if (metric_timing_active_)
    {
        double x = msg->pose.pose.position.x;
        double y = msg->pose.pose.position.y;

        if (metric_has_prev_pos_)
        {
            double dx = x - metric_prev_x_;
            double dy = y - metric_prev_y_;
            metric_path_length_ += std::hypot(dx, dy);
        }
        else
        {
            metric_stuck_x_ = x;
            metric_stuck_y_ = y;
        }
        metric_prev_x_ = x;
        metric_prev_y_ = y;
        metric_has_prev_pos_ = true;

        double dist_moved = std::hypot(x - metric_stuck_x_, y - metric_stuck_y_);
        if (dist_moved > STUCK_DIST_TH)
        {
            metric_stuck_x_ = x;
            metric_stuck_y_ = y;
            metric_last_move_time_ = this->now();
        }
        else
        {
            double time_stuck = (this->now() - metric_last_move_time_).seconds();
            if (time_stuck > STUCK_TIME_TH)
            {
                metric_stuck_count_++;
                RCLCPP_WARN(this->get_logger(),
                    "[METRIC] Stuck detected! Count: %d (no movement > %.2f m in %.1f s)",
                    metric_stuck_count_, STUCK_DIST_TH, STUCK_TIME_TH);
                metric_last_move_time_ = this->now();
            }
        }
    }
}

void DWAPlanner::target_velocity_callback(const geometry_msgs::msg::Twist::SharedPtr msg)
{
    target_velocity_ = std::min(msg->linear.x, max_velocity_);
    RCLCPP_INFO_THROTTLE(this->get_logger(), *this->get_clock(), 1000,
        "Target velocity updated to %.2f m/s", target_velocity_);
}

void DWAPlanner::dist_to_goal_th_callback(const std_msgs::msg::Float64::SharedPtr msg)
{
    dist_to_goal_th_ = msg->data;
    RCLCPP_INFO_THROTTLE(this->get_logger(), *this->get_clock(), 1000,
        "Dist to goal threshold updated to %.2f m", dist_to_goal_th_);
}

// ============ Timer callback (main loop) ============

void DWAPlanner::timer_callback()
{
    geometry_msgs::msg::Twist cmd_vel;

    if (can_move())
        cmd_vel = calc_cmd_vel();

    velocity_pub_->publish(cmd_vel);
    finish_flag_pub_->publish(has_finished_);
    // --- Metrics: smoothness tracking ---
    if (metric_timing_active_)
    {
        double angular_z = cmd_vel.angular.z;
        if (metric_has_prev_cmd_)
        {
            double diff = angular_z - metric_prev_cmd_angular_;
            metric_smoothness_sum_ += diff * diff;
            metric_cmd_count_++;
        }
        metric_prev_cmd_angular_ = angular_z;
        metric_has_prev_cmd_ = true;
    }

    if (has_finished_.data)
    {
        if (!metric_logged_ && metric_timing_active_)
        {
            double elapsed = (this->now() - metric_start_time_).seconds();
            double smoothness = (metric_cmd_count_ > 0)
                ? metric_smoothness_sum_ / metric_cmd_count_ : 0.0;

            RCLCPP_INFO(this->get_logger(), " ");
            RCLCPP_INFO(this->get_logger(), "========== DWA METRICS ==========");
            RCLCPP_INFO(this->get_logger(), "  Path Length      : %.3f m", metric_path_length_);
            RCLCPP_INFO(this->get_logger(), "  Time to Goal     : %.2f s", elapsed);
            RCLCPP_INFO(this->get_logger(), "  Smoothness (MSE) : %.6f rad^2/s^2", smoothness);
            RCLCPP_INFO(this->get_logger(), "  Stuck Count      : %d", metric_stuck_count_);
            RCLCPP_INFO(this->get_logger(), "=================================");
            RCLCPP_INFO(this->get_logger(), " ");

            metric_timing_active_ = false;
            metric_logged_ = true;
        }

        RCLCPP_INFO_THROTTLE(this->get_logger(), *this->get_clock(), 2000, "Goal reached!");
    }

    scan_updated_ = false;
    odom_updated_ = false;
    has_finished_.data = false;
}

// ============ can_move check ============

bool DWAPlanner::can_move()
{
    if (!goal_msg_.has_value())
    {
        RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 3000,
            "Waiting for goal... Use '2D Goal Pose' in RViz");
        return false;
    }
    if (subscribe_count_th_ < odom_not_subscribe_count_)
        RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 2000, "Odom not updated");
    if (subscribe_count_th_ < scan_not_subscribe_count_)
        RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 2000, "Scan not updated");

    if (!odom_updated_)
        odom_not_subscribe_count_++;
    if (!scan_updated_)
        scan_not_subscribe_count_++;

    if (goal_msg_.has_value() &&
        odom_not_subscribe_count_ <= subscribe_count_th_ &&
        scan_not_subscribe_count_ <= subscribe_count_th_)
        return true;
    else
        return false;
}

// ============ Core command velocity calculation ============

geometry_msgs::msg::Twist DWAPlanner::calc_cmd_vel()
{
    geometry_msgs::msg::Twist cmd_vel;
    std::pair<std::vector<State>, bool> best_traj;
    std::vector<std::pair<std::vector<State>, bool>> trajectories;
    const size_t trajectories_size = velocity_samples_ * (yawrate_samples_ + 1);
    trajectories.reserve(trajectories_size);

    // Transform goal to robot frame
    geometry_msgs::msg::PoseStamped goal_in_robot;
    try
    {
        geometry_msgs::msg::PoseStamped goal_tmp = goal_msg_.value();
        goal_tmp.header.stamp = rclcpp::Time(0, 0, this->get_clock()->get_clock_type());
        tf_buffer_->transform(goal_tmp, goal_in_robot, robot_frame_,
            tf2::durationFromSec(1.0));
    }
    catch (tf2::TransformException & ex)
    {
        RCLCPP_ERROR_THROTTLE(this->get_logger(), *this->get_clock(), 1000,
            "TF error: %s", ex.what());
        return cmd_vel;
    }

    const Eigen::Vector3d goal(
        goal_in_robot.pose.position.x,
        goal_in_robot.pose.position.y,
        tf2::getYaw(goal_in_robot.pose.orientation));

    const double angle_to_goal = atan2(goal.y(), goal.x());
    if (M_PI / 4.0 < fabs(angle_to_goal))
        use_speed_cost_ = true;

    if (dist_to_goal_th_ < goal.segment(0, 2).norm() && !has_reached_)
    {
        if (can_adjust_robot_direction(goal))
        {
            // Turn in place toward goal
            cmd_vel.angular.z = angle_to_goal > 0
                ? std::min(angle_to_goal, max_in_place_yawrate_)
                : std::max(angle_to_goal, -max_in_place_yawrate_);
            cmd_vel.angular.z = cmd_vel.angular.z > 0
                ? std::max(cmd_vel.angular.z, min_in_place_yawrate_)
                : std::min(cmd_vel.angular.z, -min_in_place_yawrate_);
            best_traj.first = generate_trajectory(cmd_vel.angular.z, goal);
            trajectories.push_back(best_traj);
        }
        else
        {
            // DWA planning
            best_traj.first = dwa_planning(goal, trajectories);
            cmd_vel.linear.x = best_traj.first.front().velocity_;
            cmd_vel.angular.z = best_traj.first.front().yawrate_;
        }
    }
    else
    {
        // Near goal - final alignment
        has_reached_ = true;
        if (turn_direction_th_ < fabs(goal[2]))
        {
            cmd_vel.angular.z = goal[2] > 0
                ? std::min(goal[2], max_in_place_yawrate_)
                : std::max(goal[2], -max_in_place_yawrate_);
            cmd_vel.angular.z = cmd_vel.angular.z > 0
                ? std::max(cmd_vel.angular.z, min_in_place_yawrate_)
                : std::min(cmd_vel.angular.z, -min_in_place_yawrate_);
        }
        else
        {
            has_finished_.data = true;
            has_reached_ = false;
        }
        best_traj.first = generate_trajectory(cmd_vel.linear.x, cmd_vel.angular.z);
        trajectories.push_back(best_traj);
    }

    // Pad trajectories array for consistent visualization
    while (trajectories.size() < trajectories_size)
        trajectories.push_back(trajectories.front());

    visualize_trajectory(best_traj.first);
    visualize_trajectories(trajectories);

    use_speed_cost_ = false;
    return cmd_vel;
}

// ============ Direction adjustment ============

bool DWAPlanner::can_adjust_robot_direction(const Eigen::Vector3d & goal)
{
    const double angle_to_goal = atan2(goal.y(), goal.x());
    if (fabs(angle_to_goal) < angle_to_goal_th_)
        return false;

    // Check that turning in place won't hit obstacles
    const double yawrate = std::min(std::max(angle_to_goal, -max_in_place_yawrate_), max_in_place_yawrate_);
    std::vector<State> traj = generate_trajectory(yawrate, goal);

    // Simple collision check using robot radius
    for (const auto & state : traj)
    {
        for (const auto & obs : obs_list_.poses)
        {
            float dist = hypot(state.x_ - obs.position.x, state.y_ - obs.position.y)
                         - robot_radius_ - footprint_padding_;
            if (dist < DBL_EPSILON)
                return false;  // Would collide, can't turn in place
        }
    }
    return true;
}

// ============ Core DWA Planning ============

std::vector<DWAPlanner::State> DWAPlanner::dwa_planning(
    const Eigen::Vector3d & goal,
    std::vector<std::pair<std::vector<State>, bool>> & trajectories)
{
    Cost min_cost(0.0, 0.0, 0.0, 0.0, 1e6);
    const Window dynamic_window = calc_dynamic_window();
    std::vector<State> best_traj;
    best_traj.resize(sim_time_samples_);
    std::vector<Cost> costs;

    const size_t costs_size = velocity_samples_ * (yawrate_samples_ + 1);
    costs.reserve(costs_size);

    const double velocity_resolution =
        std::max((dynamic_window.max_velocity_ - dynamic_window.min_velocity_) /
        (velocity_samples_ - 1), DBL_EPSILON);
    const double yawrate_resolution =
        std::max((dynamic_window.max_yawrate_ - dynamic_window.min_yawrate_) /
        (yawrate_samples_ - 1), DBL_EPSILON);

    int available_traj_count = 0;

    for (int i = 0; i < velocity_samples_; i++)
    {
        const double v = dynamic_window.min_velocity_ + velocity_resolution * i;
        for (int j = 0; j < yawrate_samples_; j++)
        {
            std::pair<std::vector<State>, bool> traj;
            double y = dynamic_window.min_yawrate_ + yawrate_resolution * j;

            // For slow velocities, enforce minimum yawrate
            if (v < slow_velocity_th_)
                y = y > 0 ? std::max(y, min_yawrate_) : std::min(y, -min_yawrate_);

            traj.first = generate_trajectory(v, y);
            const Cost cost = evaluate_trajectory(traj.first, goal);
            costs.push_back(cost);

            if (cost.obs_cost_ == 1e6)
                traj.second = false;
            else
            {
                traj.second = true;
                available_traj_count++;
            }
            trajectories.push_back(traj);
        }

        // Also sample yawrate = 0 if it's within the window
        if (dynamic_window.min_yawrate_ < 0.0 && 0.0 < dynamic_window.max_yawrate_)
        {
            std::pair<std::vector<State>, bool> traj;
            traj.first = generate_trajectory(v, 0.0);
            const Cost cost = evaluate_trajectory(traj.first, goal);
            costs.push_back(cost);
            if (cost.obs_cost_ == 1e6)
                traj.second = false;
            else
            {
                traj.second = true;
                available_traj_count++;
            }
            trajectories.push_back(traj);
        }
    }

    if (available_traj_count == 0)
    {
        RCLCPP_ERROR_THROTTLE(this->get_logger(), *this->get_clock(), 1000,
            "No available trajectory!");
        best_traj = generate_trajectory(0.0, 0.0);
    }
    else
    {
        // Normalize costs then apply gains
        normalize_costs(costs);
        for (size_t i = 0; i < costs.size(); i++)
        {
            if (costs[i].obs_cost_ != 1e6)
            {
                costs[i].to_goal_cost_ *= to_goal_cost_gain_;
                costs[i].obs_cost_ *= obs_cost_gain_;
                costs[i].speed_cost_ *= speed_cost_gain_;
                costs[i].calc_total_cost();
                if (costs[i].total_cost_ < min_cost.total_cost_)
                {
                    min_cost = costs[i];
                    best_traj = trajectories[i].first;
                }
            }
        }
    }

    RCLCPP_INFO_THROTTLE(this->get_logger(), *this->get_clock(), 500,
        "(v, y) = (%.3f, %.3f) | cost=%.3f | available: %d/%zu",
        best_traj.front().velocity_, best_traj.front().yawrate_,
        min_cost.total_cost_, available_traj_count, trajectories.size());

    return best_traj;
}

// ============ Cost normalization ============

void DWAPlanner::normalize_costs(std::vector<Cost> & costs)
{
    Cost min_cost(1e6, 1e6, 1e6, 1e6, 1e6);
    Cost max_cost;

    for (const auto & cost : costs)
    {
        if (cost.obs_cost_ != 1e6)
        {
            min_cost.obs_cost_ = std::min(min_cost.obs_cost_, cost.obs_cost_);
            max_cost.obs_cost_ = std::max(max_cost.obs_cost_, cost.obs_cost_);
            min_cost.to_goal_cost_ = std::min(min_cost.to_goal_cost_, cost.to_goal_cost_);
            max_cost.to_goal_cost_ = std::max(max_cost.to_goal_cost_, cost.to_goal_cost_);
            if (use_speed_cost_)
            {
                min_cost.speed_cost_ = std::min(min_cost.speed_cost_, cost.speed_cost_);
                max_cost.speed_cost_ = std::max(max_cost.speed_cost_, cost.speed_cost_);
            }
        }
    }

    for (auto & cost : costs)
    {
        if (cost.obs_cost_ != 1e6)
        {
            cost.obs_cost_ = (cost.obs_cost_ - min_cost.obs_cost_) /
                (max_cost.obs_cost_ - min_cost.obs_cost_ + DBL_EPSILON);
            cost.to_goal_cost_ = (cost.to_goal_cost_ - min_cost.to_goal_cost_) /
                (max_cost.to_goal_cost_ - min_cost.to_goal_cost_ + DBL_EPSILON);
            if (use_speed_cost_)
                cost.speed_cost_ = (cost.speed_cost_ - min_cost.speed_cost_) /
                    (max_cost.speed_cost_ - min_cost.speed_cost_ + DBL_EPSILON);
        }
    }
}

// ============ Dynamic Window ============

DWAPlanner::Window DWAPlanner::calc_dynamic_window()
{
    Window window;
    window.min_velocity_ = std::max(
        current_cmd_vel_.linear.x - max_deceleration_ * sim_period_, min_velocity_);
    window.max_velocity_ = std::min(
        current_cmd_vel_.linear.x + max_acceleration_ * sim_period_, target_velocity_);
    window.min_yawrate_ = std::max(
        current_cmd_vel_.angular.z - max_d_yawrate_ * sim_period_, -max_yawrate_);
    window.max_yawrate_ = std::min(
        current_cmd_vel_.angular.z + max_d_yawrate_ * sim_period_, max_yawrate_);
    return window;
}

// ============ Trajectory generation ============

void DWAPlanner::motion(State & state, double velocity, double yawrate)
{
    const double dt = predict_time_ / static_cast<double>(sim_time_samples_);
    state.yaw_ += yawrate * dt;
    state.x_ += velocity * std::cos(state.yaw_) * dt;
    state.y_ += velocity * std::sin(state.yaw_) * dt;
    state.velocity_ = velocity;
    state.yawrate_ = yawrate;
}

std::vector<DWAPlanner::State> DWAPlanner::generate_trajectory(double velocity, double yawrate)
{
    std::vector<State> trajectory;
    trajectory.resize(sim_time_samples_);
    State state;
    for (int i = 0; i < sim_time_samples_; i++)
    {
        motion(state, velocity, yawrate);
        trajectory[i] = state;
    }
    return trajectory;
}

std::vector<DWAPlanner::State> DWAPlanner::generate_trajectory(
    double yawrate, const Eigen::Vector3d & goal)
{
    (void)goal;  // Direction is implicit in yawrate sign
    std::vector<State> trajectory;
    trajectory.resize(sim_time_samples_);
    State state;
    for (int i = 0; i < sim_time_samples_; i++)
    {
        motion(state, 0.0, yawrate);
        trajectory[i] = state;
    }
    return trajectory;
}

// ============ Cost functions ============

DWAPlanner::Cost DWAPlanner::evaluate_trajectory(
    const std::vector<State> & trajectory, const Eigen::Vector3d & goal)
{
    Cost cost;
    cost.to_goal_cost_ = calc_to_goal_cost(trajectory, goal);
    cost.obs_cost_ = calc_obs_cost(trajectory);
    cost.speed_cost_ = calc_speed_cost(trajectory);
    cost.calc_total_cost();
    return cost;
}

float DWAPlanner::calc_obs_cost(const std::vector<State> & traj)
{
    float min_dist = obs_range_;
    for (const auto & state : traj)
    {
        for (const auto & obs : obs_list_.poses)
        {
            float dist = hypot(state.x_ - obs.position.x, state.y_ - obs.position.y)
                         - robot_radius_ - footprint_padding_;
            if (dist < DBL_EPSILON)
                return 1e6;  // Collision
            min_dist = std::min(min_dist, dist);
        }
    }
    return obs_range_ - min_dist;
}

float DWAPlanner::calc_to_goal_cost(
    const std::vector<State> & traj, const Eigen::Vector3d & goal)
{
    Eigen::Vector3d last_position(traj.back().x_, traj.back().y_, traj.back().yaw_);
    return (last_position.segment(0, 2) - goal.segment(0, 2)).norm();
}

float DWAPlanner::calc_speed_cost(const std::vector<State> & traj)
{
    if (!use_speed_cost_)
        return 0.0;
    const Window dynamic_window = calc_dynamic_window();
    return dynamic_window.max_velocity_ - traj.front().velocity_;
}

// ============ Obstacle list from scan ============

void DWAPlanner::create_obs_list(const sensor_msgs::msg::LaserScan & scan)
{
    obs_list_.poses.clear();
    float angle = scan.angle_min;
    int angle_index_step = static_cast<int>(angle_resolution_ / scan.angle_increment);
    if (angle_index_step < 1) angle_index_step = 1;

    for (size_t i = 0; i < scan.ranges.size(); i++)
    {
        const float r = scan.ranges[i];
        if (r < scan.range_min || scan.range_max < r ||
            static_cast<int>(i) % angle_index_step != 0)
        {
            angle += scan.angle_increment;
            continue;
        }
        geometry_msgs::msg::Pose pose;
        pose.position.x = r * cos(angle);
        pose.position.y = r * sin(angle);
        obs_list_.poses.push_back(pose);
        angle += scan.angle_increment;
    }
}

// ============ Visualization ============

visualization_msgs::msg::Marker DWAPlanner::create_marker_msg(
    int id, double scale,
    const std_msgs::msg::ColorRGBA & color,
    const std::vector<State> & trajectory)
{
    visualization_msgs::msg::Marker marker;
    marker.header.frame_id = robot_frame_;
    marker.header.stamp = this->now();
    marker.id = id;
    marker.type = visualization_msgs::msg::Marker::LINE_STRIP;
    marker.action = visualization_msgs::msg::Marker::ADD;
    marker.pose.orientation.w = 1.0;
    marker.scale.x = scale;
    marker.color = color;
    marker.color.a = 0.8;
    marker.lifetime = rclcpp::Duration::from_seconds(1.0 / hz_);

    for (const auto & point : trajectory)
    {
        geometry_msgs::msg::Point p;
        p.x = point.x_;
        p.y = point.y_;
        marker.points.push_back(p);
    }
    return marker;
}

void DWAPlanner::visualize_trajectory(const std::vector<State> & trajectory)
{
    std_msgs::msg::ColorRGBA color;
    color.r = 1.0;
    color.a = 1.0;
    visualization_msgs::msg::Marker marker = create_marker_msg(0, v_path_width_, color, trajectory);
    selected_trajectory_pub_->publish(marker);
}

void DWAPlanner::visualize_trajectories(
    const std::vector<std::pair<std::vector<State>, bool>> & trajectories)
{
    visualization_msgs::msg::MarkerArray markers;
    for (size_t i = 0; i < trajectories.size(); i++)
    {
        std_msgs::msg::ColorRGBA color;
        if (trajectories[i].second)
        {
            color.g = 1.0;  // Valid = green
        }
        else
        {
            color.r = 0.5;  // Invalid = purple
            color.b = 0.5;
        }
        visualization_msgs::msg::Marker marker = create_marker_msg(
            static_cast<int>(i), v_path_width_ * 0.4, color, trajectories[i].first);
        markers.markers.push_back(marker);
    }
    candidate_trajectories_pub_->publish(markers);
}
