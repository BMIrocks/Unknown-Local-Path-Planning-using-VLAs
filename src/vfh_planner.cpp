#include <algorithm>
#include <cmath>
#include <functional>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

#include "vfh_planner/vfh_planner.h"

// ============ Utility ============

double VFHPlanner::normalize_angle(double angle)
{
    while (angle > M_PI) angle -= 2.0 * M_PI;
    while (angle < -M_PI) angle += 2.0 * M_PI;
    return angle;
}

double VFHPlanner::sector_to_angle(int sector) const
{
    double sector_width = 2.0 * M_PI / num_sectors_;
    return -M_PI + (static_cast<double>(sector) + 0.5) * sector_width;
}

int VFHPlanner::angle_to_sector(double angle) const
{
    double a = normalize_angle(angle);
    double sector_width = 2.0 * M_PI / num_sectors_;
    int sector = static_cast<int>((a + M_PI) / sector_width);
    if (sector < 0) sector = 0;
    if (sector >= num_sectors_) sector = num_sectors_ - 1;
    return sector;
}

double VFHPlanner::angular_diff(double a, double b) const
{
    return std::fabs(normalize_angle(a - b));
}

// ============ VFH+ Turning-radius helper ============

double VFHPlanner::compute_max_steerable_angle(double speed, bool left) const
{
    if (speed < 0.01)
    {
        return M_PI;
    }
    double r_min = speed / max_angular_vel_;
    double max_angle = std::atan2(max_obs_dist_, r_min);
    max_angle = std::min(max_angle, M_PI);
    (void)left;
    return max_angle;
}

// ============ Constructor ============

VFHPlanner::VFHPlanner()
    : Node("vfh_planner"),
      odom_updated_(false),
      scan_updated_(false),
      odom_not_subscribe_count_(0),
      scan_not_subscribe_count_(0),
      prev_chosen_angle_(0.0),
      current_robot_speed_(0.0),
      prev_angular_error_(0.0),
      integral_error_(0.0)
{
    load_params();

    // Initialize prev_binary_hist_ to all-free
    prev_binary_hist_.assign(num_sectors_, true);

    // TF2
    tf_buffer_ = std::make_shared<tf2_ros::Buffer>(this->get_clock());
    tf_listener_ = std::make_shared<tf2_ros::TransformListener>(*tf_buffer_);

    // Publishers
    velocity_pub_ = this->create_publisher<geometry_msgs::msg::Twist>("/cmd_vel", 1);
    histogram_pub_ =
        this->create_publisher<visualization_msgs::msg::MarkerArray>("~/histogram", 1);
    selected_trajectory_pub_ =
        this->create_publisher<visualization_msgs::msg::Marker>("~/selected_trajectory", 1);
    finish_flag_pub_ = this->create_publisher<std_msgs::msg::Bool>("~/finish_flag", 1);
    // Subscribers
    goal_sub_ = this->create_subscription<geometry_msgs::msg::PoseStamped>(
        "/goal_pose", 1, std::bind(&VFHPlanner::goal_callback, this, std::placeholders::_1));
    odom_sub_ = this->create_subscription<nav_msgs::msg::Odometry>(
        "/odom", 1, std::bind(&VFHPlanner::odom_callback, this, std::placeholders::_1));
    scan_sub_ = this->create_subscription<sensor_msgs::msg::LaserScan>(
        "/scan", 1, std::bind(&VFHPlanner::scan_callback, this, std::placeholders::_1));

    // Timer
    auto period = std::chrono::duration<double>(1.0 / hz_);
    timer_ = this->create_wall_timer(
        std::chrono::duration_cast<std::chrono::milliseconds>(period),
        std::bind(&VFHPlanner::timer_callback, this));

    RCLCPP_INFO(this->get_logger(), "=== VFH+ Local Planner ===");
    RCLCPP_INFO(this->get_logger(),
        "sectors=%d  tau_h=%.2f  tau_l=%.2f  smooth=%d  r_robot=%.3f  safety=%.3f",
        num_sectors_, threshold_high_, threshold_low_, smoothing_window_,
        robot_radius_, safety_dist_);
    RCLCPP_INFO(this->get_logger(),
        "mu1=%.1f  mu2=%.1f  mu3=%.1f  wide_th=%d  max_obs=%.2f  max_vel=%.2f",
        mu1_, mu2_, mu3_, wide_valley_threshold_, max_obs_dist_, max_linear_vel_);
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

}

// ============ Parameter loading ============

void VFHPlanner::load_params()
{
    // VFH+ algorithm parameters
    this->declare_parameter("num_sectors", 72);
    this->declare_parameter("threshold_high", 0.20);
    this->declare_parameter("threshold_low", 0.10);
    this->declare_parameter("smoothing_window", 5);
    this->declare_parameter("min_valley_width", 3);
    this->declare_parameter("wide_valley_threshold", 12);
    this->declare_parameter("max_obs_dist", 1.5);

    this->declare_parameter("robot_radius", 0.105);
    this->declare_parameter("safety_dist", 0.10);
    this->declare_parameter("min_turning_radius", 0.08);

    this->declare_parameter("mu1", 5.0);
    this->declare_parameter("mu2", 2.0);
    this->declare_parameter("mu3", 2.0);

    this->declare_parameter("ROBOT_FRAME", std::string("base_footprint"));
    this->declare_parameter("GLOBAL_FRAME", std::string("odom"));
    this->declare_parameter("goal_threshold", 0.3);
    this->declare_parameter("max_linear_vel", 0.22);
    this->declare_parameter("max_angular_vel", 2.84);
    this->declare_parameter("angular_threshold", 0.3);

    this->declare_parameter("pid_kp", 1.2);
    this->declare_parameter("pid_ki", 0.0);
    this->declare_parameter("pid_kd", 0.4);

    this->declare_parameter("HZ", 20.0);
    this->declare_parameter("V_PATH_WIDTH", 0.02);
    this->declare_parameter("SUBSCRIBE_COUNT_TH", 3);

    // Read all parameters
    num_sectors_ = this->get_parameter("num_sectors").as_int();
    threshold_high_ = this->get_parameter("threshold_high").as_double();
    threshold_low_ = this->get_parameter("threshold_low").as_double();
    smoothing_window_ = this->get_parameter("smoothing_window").as_int();
    min_valley_width_ = this->get_parameter("min_valley_width").as_int();
    wide_valley_threshold_ = this->get_parameter("wide_valley_threshold").as_int();
    max_obs_dist_ = this->get_parameter("max_obs_dist").as_double();

    robot_radius_ = this->get_parameter("robot_radius").as_double();
    safety_dist_ = this->get_parameter("safety_dist").as_double();
    min_turning_radius_ = this->get_parameter("min_turning_radius").as_double();

    mu1_ = this->get_parameter("mu1").as_double();
    mu2_ = this->get_parameter("mu2").as_double();
    mu3_ = this->get_parameter("mu3").as_double();

    robot_frame_ = this->get_parameter("ROBOT_FRAME").as_string();
    global_frame_ = this->get_parameter("GLOBAL_FRAME").as_string();
    goal_threshold_ = this->get_parameter("goal_threshold").as_double();
    max_linear_vel_ = this->get_parameter("max_linear_vel").as_double();
    max_angular_vel_ = this->get_parameter("max_angular_vel").as_double();
    angular_threshold_ = this->get_parameter("angular_threshold").as_double();

    pid_kp_ = this->get_parameter("pid_kp").as_double();
    pid_ki_ = this->get_parameter("pid_ki").as_double();
    pid_kd_ = this->get_parameter("pid_kd").as_double();

    hz_ = this->get_parameter("HZ").as_double();
    v_path_width_ = this->get_parameter("V_PATH_WIDTH").as_double();
    subscribe_count_th_ = this->get_parameter("SUBSCRIBE_COUNT_TH").as_int();

}

// ============ Callbacks ============

void VFHPlanner::goal_callback(const geometry_msgs::msg::PoseStamped::SharedPtr msg)
{
    goal_msg_ = *msg;
    prev_angular_error_ = 0.0;
    integral_error_ = 0.0;
    RCLCPP_INFO(this->get_logger(), "Goal received: (%.2f, %.2f) in frame '%s'",
        msg->pose.position.x, msg->pose.position.y, msg->header.frame_id.c_str());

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
}

void VFHPlanner::scan_callback(const sensor_msgs::msg::LaserScan::SharedPtr msg)
{
    latest_scan_ = msg;
    scan_not_subscribe_count_ = 0;
    scan_updated_ = true;
}

void VFHPlanner::odom_callback(const nav_msgs::msg::Odometry::SharedPtr msg)
{
    current_cmd_vel_ = msg->twist.twist;
    current_robot_speed_ = std::hypot(
        msg->twist.twist.linear.x, msg->twist.twist.linear.y);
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

// ============ Timer ============

void VFHPlanner::timer_callback()
{
    geometry_msgs::msg::Twist cmd_vel;
    std_msgs::msg::Bool finished;
    finished.data = false;

    if (can_move())
        cmd_vel = calc_cmd_vel();

    velocity_pub_->publish(cmd_vel);
    finish_flag_pub_->publish(finished);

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

    scan_updated_ = false;
    odom_updated_ = false;
}

bool VFHPlanner::can_move()
{
    if (!goal_msg_.has_value())
    {
        RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 3000,
            "Waiting for goal... Use '2D Goal Pose' in RViz");
        return false;
    }
    if (!odom_updated_) odom_not_subscribe_count_++;
    else odom_not_subscribe_count_ = 0;
    if (!scan_updated_) scan_not_subscribe_count_++;
    else scan_not_subscribe_count_ = 0;

    if (odom_not_subscribe_count_ > subscribe_count_th_)
    {
        RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 2000, "Odom not updated");
        return false;
    }
    if (scan_not_subscribe_count_ > subscribe_count_th_)
    {
        RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 2000, "Scan not updated");
        return false;
    }
    if (!latest_scan_)
    {
        RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 2000, "No scan data yet");
        return false;
    }
    return true;
}

// ============ Core VFH+: calc_cmd_vel ============

geometry_msgs::msg::Twist VFHPlanner::calc_cmd_vel()
{
    geometry_msgs::msg::Twist cmd_vel;

    // --- Transform goal to robot frame ---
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

    const double goal_x = goal_in_robot.pose.position.x;
    const double goal_y = goal_in_robot.pose.position.y;
    const double dist_to_goal = std::hypot(goal_x, goal_y);

    // --- Check if goal reached ---
    if (dist_to_goal < goal_threshold_)
    {
        if (!metric_logged_)
        {
            double elapsed = (this->now() - metric_start_time_).seconds();
            double smoothness = (metric_cmd_count_ > 0)
                ? metric_smoothness_sum_ / metric_cmd_count_ : 0.0;

            RCLCPP_INFO(this->get_logger(), " ");
            RCLCPP_INFO(this->get_logger(), "========== VFH+ METRICS ==========");
            RCLCPP_INFO(this->get_logger(), "  Path Length      : %.3f m", metric_path_length_);
            RCLCPP_INFO(this->get_logger(), "  Time to Goal     : %.2f s", elapsed);
            RCLCPP_INFO(this->get_logger(), "  Smoothness (MSE) : %.6f rad^2/s^2", smoothness);
            RCLCPP_INFO(this->get_logger(), "  Stuck Count      : %d", metric_stuck_count_);
            RCLCPP_INFO(this->get_logger(), "==================================");
            RCLCPP_INFO(this->get_logger(), " ");

            metric_timing_active_ = false;
            metric_logged_ = true;
        }

        RCLCPP_INFO(this->get_logger(), "*** Goal reached! ***");
        goal_msg_.reset();
        return cmd_vel;
    }

    // Direct goal angle in robot frame
    const double goal_angle = std::atan2(goal_y, goal_x);

    // ========== VFH+ Pipeline ==========

    // Stage 1: Build primary polar histogram with obstacle enlargement
    std::vector<double> raw_hist = build_polar_histogram(*latest_scan_);

    // Stage 2: Smooth the histogram
    std::vector<double> smooth_hist = smooth_histogram(raw_hist);

    // Stage 3: Binary histogram with hysteresis
    std::vector<bool> binary_hist = threshold_histogram_hysteresis(smooth_hist);

    // Stage 4: Masked histogram (block unreachable sectors due to turning radius)
    std::vector<bool> masked_hist = mask_histogram(binary_hist, current_robot_speed_);

    // Stage 5: Select best direction via three-component cost function
    double chosen_angle = select_best_direction(masked_hist, goal_angle);

    // ========== PID Angular Control ==========
    double angular_error = normalize_angle(chosen_angle);

    double derivative_error = angular_error - prev_angular_error_;
    integral_error_ += angular_error;
    integral_error_ = std::clamp(integral_error_, -2.0, 2.0);

    double angular_vel = pid_kp_ * angular_error +
                         pid_ki_ * integral_error_ * (1.0 / hz_) +
                         pid_kd_ * derivative_error * hz_;

    angular_vel = std::clamp(angular_vel, -max_angular_vel_, max_angular_vel_);
    prev_angular_error_ = angular_error;

    // ========== Linear Velocity ==========
    double min_front_dist = max_obs_dist_;
    if (latest_scan_)
    {
        const auto & scan = *latest_scan_;
        for (size_t i = 0; i < scan.ranges.size(); i++)
        {
            double angle = scan.angle_min + static_cast<double>(i) * scan.angle_increment;
            if (std::fabs(angle) < M_PI / 6.0)
            {
                double d = static_cast<double>(scan.ranges[i]);
                if (d >= scan.range_min && d <= scan.range_max &&
                    !std::isnan(d) && !std::isinf(d))
                {
                    min_front_dist = std::min(min_front_dist, d);
                }
            }
        }
    }

    double linear_vel = std::min(max_linear_vel_, min_front_dist / 5.0);

    if (std::fabs(angular_error) > angular_threshold_)
    {
        linear_vel *= std::max(0.1, 1.0 - std::fabs(angular_error) / M_PI);
    }

    if (std::fabs(angular_error) > M_PI / 2.0)
    {
        linear_vel = 0.0;
    }

    linear_vel = std::clamp(linear_vel, 0.0, max_linear_vel_);

    cmd_vel.linear.x = linear_vel;
    cmd_vel.angular.z = angular_vel;

    prev_chosen_angle_ = chosen_angle;

    // ========== Visualization ==========
    visualize_histogram(smooth_hist, binary_hist, masked_hist, chosen_angle);
    visualize_direction(chosen_angle, linear_vel);

    RCLCPP_INFO_THROTTLE(this->get_logger(), *this->get_clock(), 500,
        "VFH+: dist=%.2f  goal=%.1f°  chosen=%.1f°  front=%.2f  cmd=(%.2f, %.2f)",
        dist_to_goal,
        goal_angle * 180.0 / M_PI,
        chosen_angle * 180.0 / M_PI,
        min_front_dist, cmd_vel.linear.x, cmd_vel.angular.z);

    return cmd_vel;
}

// ============ Stage 1: Build Polar Histogram with Obstacle Enlargement ============

std::vector<double> VFHPlanner::build_polar_histogram(
    const sensor_msgs::msg::LaserScan & scan)
{
    std::vector<double> histogram(num_sectors_, 0.0);
    double enlarge_radius = robot_radius_ + safety_dist_;

    for (size_t i = 0; i < scan.ranges.size(); i++)
    {
        double distance = static_cast<double>(scan.ranges[i]);

        if (distance < scan.range_min || distance > scan.range_max ||
            std::isnan(distance) || std::isinf(distance))
        {
            continue;
        }

        if (distance > max_obs_dist_)
            continue;

        double angle = scan.angle_min + static_cast<double>(i) * scan.angle_increment;

        double magnitude = (max_obs_dist_ - distance) * (max_obs_dist_ - distance)
                         / (max_obs_dist_ * max_obs_dist_);

        double gamma = 0.0;
        if (distance > enlarge_radius)
        {
            gamma = std::asin(enlarge_radius / distance);
        }
        else
        {
            gamma = M_PI / 2.0;
        }

        double sector_width = 2.0 * M_PI / num_sectors_;
        int sector_spread = std::max(1, static_cast<int>(std::ceil(gamma / sector_width)));

        int center_sector = angle_to_sector(angle);
        for (int ds = -sector_spread; ds <= sector_spread; ds++)
        {
            int s = (center_sector + ds + num_sectors_) % num_sectors_;
            double weight = 1.0 - std::fabs(static_cast<double>(ds)) /
                            (static_cast<double>(sector_spread) + 1.0);
            histogram[s] += magnitude * weight;
        }
    }

    return histogram;
}

// ============ Stage 2: Smooth Histogram ============

std::vector<double> VFHPlanner::smooth_histogram(const std::vector<double> & histogram)
{
    int n = static_cast<int>(histogram.size());
    std::vector<double> smoothed(n, 0.0);
    int half_win = smoothing_window_ / 2;

    for (int i = 0; i < n; i++)
    {
        double sum = 0.0;
        int count = 0;
        for (int j = -half_win; j <= half_win; j++)
        {
            int idx = (i + j + n) % n;
            sum += histogram[idx];
            count++;
        }
        smoothed[i] = sum / count;
    }

    return smoothed;
}

// ============ Stage 3: Binary Histogram with Hysteresis ============

std::vector<bool> VFHPlanner::threshold_histogram_hysteresis(
    const std::vector<double> & histogram)
{
    int n = static_cast<int>(histogram.size());

    if (static_cast<int>(prev_binary_hist_.size()) != n)
    {
        prev_binary_hist_.assign(n, true);
    }

    std::vector<bool> binary(n, false);

    for (int i = 0; i < n; i++)
    {
        if (prev_binary_hist_[i])
        {
            binary[i] = (histogram[i] < threshold_high_);
        }
        else
        {
            binary[i] = (histogram[i] < threshold_low_);
        }
    }

    prev_binary_hist_ = binary;

    return binary;
}

// ============ Stage 4: Masked Polar Histogram ============

std::vector<bool> VFHPlanner::mask_histogram(const std::vector<bool> & binary_hist,
                                              double current_speed)
{
    int n = static_cast<int>(binary_hist.size());
    std::vector<bool> masked(binary_hist);

    double max_left = compute_max_steerable_angle(current_speed, true);
    double max_right = compute_max_steerable_angle(current_speed, false);

    for (int i = 0; i < n; i++)
    {
        double angle = sector_to_angle(i);
        if (angle > 0 && angle > max_left)
        {
            masked[i] = false;
        }
        else if (angle < 0 && std::fabs(angle) > max_right)
        {
            masked[i] = false;
        }
    }

    if (latest_scan_ && current_speed > 0.01)
    {
        double r_turn = current_speed / max_angular_vel_;
        double enlarged_radius = robot_radius_ + safety_dist_;

        const auto & scan = *latest_scan_;
        for (size_t i = 0; i < scan.ranges.size(); i++)
        {
            double d = static_cast<double>(scan.ranges[i]);
            if (d < scan.range_min || d > scan.range_max ||
                std::isnan(d) || std::isinf(d) || d > max_obs_dist_)
            {
                continue;
            }

            double obs_angle = scan.angle_min + static_cast<double>(i) * scan.angle_increment;
            double obs_x = d * std::cos(obs_angle);
            double obs_y = d * std::sin(obs_angle);

            {
                double cx = 0.0, cy = r_turn;
                double dist_to_center = std::hypot(obs_x - cx, obs_y - cy);
                if (dist_to_center < r_turn + enlarged_radius)
                {
                    double block_angle = std::atan2(obs_y, obs_x);
                    if (block_angle > 0)
                    {
                        int block_sector = angle_to_sector(block_angle);
                        int max_sector = angle_to_sector(max_left);
                        for (int s = block_sector; s != max_sector;
                             s = (s + 1) % n)
                        {
                            masked[s] = false;
                        }
                    }
                }
            }

            {
                double cx = 0.0, cy = -r_turn;
                double dist_to_center = std::hypot(obs_x - cx, obs_y - cy);
                if (dist_to_center < r_turn + enlarged_radius)
                {
                    double block_angle = std::atan2(obs_y, obs_x);
                    if (block_angle < 0)
                    {
                        int block_sector = angle_to_sector(block_angle);
                        int min_sector = angle_to_sector(-max_right);
                        for (int s = block_sector; s != min_sector;
                             s = (s - 1 + n) % n)
                        {
                            masked[s] = false;
                        }
                    }
                }
            }
        }
    }

    return masked;
}

// ============ Stage 5: Select Best Direction ============

double VFHPlanner::select_best_direction(const std::vector<bool> & masked_hist,
                                          double goal_angle)
{
    int n = static_cast<int>(masked_hist.size());

    struct Valley {
        int start;
        int end;
        int width;
    };
    std::vector<Valley> valleys;

    int i = 0;
    while (i < n)
    {
        if (masked_hist[i])
        {
            int start = i;
            while (i < n && masked_hist[i]) i++;
            int end = i - 1;
            int width = end - start + 1;
            if (width >= min_valley_width_)
            {
                valleys.push_back({start, end, width});
            }
        }
        else
        {
            i++;
        }
    }

    if (valleys.size() > 1)
    {
        auto & first = valleys.front();
        auto & last = valleys.back();
        if (first.start == 0 && last.end == n - 1)
        {
            Valley merged;
            merged.start = last.start;
            merged.end = first.end;
            merged.width = last.width + first.width;
            valleys.erase(valleys.begin());
            valleys.pop_back();
            valleys.push_back(merged);
        }
    }

    if (valleys.empty())
    {
        RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 1000,
            "VFH+: No free valleys! Rotating toward goal.");
        return goal_angle;
    }

    struct Candidate {
        double angle;
        double cost;
    };
    std::vector<Candidate> candidates;

    int goal_sector = angle_to_sector(goal_angle);
    double heading_angle = 0.0;

    int s_max = wide_valley_threshold_ / 2;

    for (const auto & valley : valleys)
    {
        std::vector<int> candidate_sectors;

        bool is_wide = (valley.width >= wide_valley_threshold_);

        bool goal_in_valley = false;
        if (valley.start <= valley.end)
        {
            goal_in_valley = (goal_sector >= valley.start && goal_sector <= valley.end);
        }
        else
        {
            goal_in_valley = (goal_sector >= valley.start || goal_sector <= valley.end);
        }

        if (is_wide)
        {
            if (goal_in_valley)
            {
                candidate_sectors.push_back(goal_sector);
            }

            int left_candidate = (valley.start + s_max) % n;
            candidate_sectors.push_back(left_candidate);

            int right_candidate = (valley.end - s_max + n) % n;
            candidate_sectors.push_back(right_candidate);
        }
        else
        {
            if (valley.start <= valley.end)
            {
                candidate_sectors.push_back((valley.start + valley.end) / 2);
            }
            else
            {
                int center = (valley.start + valley.width / 2) % n;
                candidate_sectors.push_back(center);
            }

            if (goal_in_valley)
            {
                candidate_sectors.push_back(goal_sector);
            }
        }

        for (int cs : candidate_sectors)
        {
            double angle = sector_to_angle(cs);
            double cost = mu1_ * angular_diff(angle, goal_angle) +
                          mu2_ * angular_diff(angle, heading_angle) +
                          mu3_ * angular_diff(angle, prev_chosen_angle_);

            candidates.push_back({angle, cost});
        }
    }

    double best_angle = goal_angle;
    double best_cost = 1e9;
    for (const auto & c : candidates)
    {
        if (c.cost < best_cost)
        {
            best_cost = c.cost;
            best_angle = c.angle;
        }
    }

    return best_angle;
}

// ============ Histogram Visualization ============

void VFHPlanner::visualize_histogram(const std::vector<double> & smoothed_hist,
                                      const std::vector<bool> & binary_hist,
                                      const std::vector<bool> & masked_hist,
                                      double chosen_angle)
{
    visualization_msgs::msg::MarkerArray markers;

    for (int i = 0; i < num_sectors_; i++)
    {
        double angle = sector_to_angle(i);
        double bar_length = std::min(smoothed_hist[i] * 2.0, 1.5);

        visualization_msgs::msg::Marker marker;
        marker.header.frame_id = robot_frame_;
        marker.header.stamp = this->now();
        marker.ns = "vfh_histogram";
        marker.id = i;
        marker.type = visualization_msgs::msg::Marker::LINE_STRIP;
        marker.action = visualization_msgs::msg::Marker::ADD;
        marker.pose.orientation.w = 1.0;
        marker.scale.x = 0.015;
        marker.lifetime = rclcpp::Duration::from_seconds(1.0 / hz_);

        if (!binary_hist[i])
        {
            marker.color.r = 1.0;
            marker.color.g = 0.0;
            marker.color.b = 0.0;
            marker.color.a = 0.8;
        }
        else if (!masked_hist[i])
        {
            marker.color.r = 1.0;
            marker.color.g = 0.8;
            marker.color.b = 0.0;
            marker.color.a = 0.6;
        }
        else
        {
            marker.color.r = 0.0;
            marker.color.g = 0.8;
            marker.color.b = 0.0;
            marker.color.a = 0.6;
        }

        geometry_msgs::msg::Point p1, p2;
        p1.x = 0.15 * std::cos(angle);
        p1.y = 0.15 * std::sin(angle);
        p2.x = (0.15 + bar_length) * std::cos(angle);
        p2.y = (0.15 + bar_length) * std::sin(angle);
        marker.points.push_back(p1);
        marker.points.push_back(p2);

        markers.markers.push_back(marker);
    }

    {
        visualization_msgs::msg::Marker arrow;
        arrow.header.frame_id = robot_frame_;
        arrow.header.stamp = this->now();
        arrow.ns = "vfh_chosen";
        arrow.id = num_sectors_;
        arrow.type = visualization_msgs::msg::Marker::ARROW;
        arrow.action = visualization_msgs::msg::Marker::ADD;
        arrow.lifetime = rclcpp::Duration::from_seconds(1.0 / hz_);

        geometry_msgs::msg::Point p1, p2;
        p1.x = 0.0; p1.y = 0.0;
        p2.x = 0.8 * std::cos(chosen_angle);
        p2.y = 0.8 * std::sin(chosen_angle);
        arrow.points.push_back(p1);
        arrow.points.push_back(p2);

        arrow.scale.x = 0.06;
        arrow.scale.y = 0.12;
        arrow.scale.z = 0.05;

        arrow.color.r = 0.0;
        arrow.color.g = 0.4;
        arrow.color.b = 1.0;
        arrow.color.a = 1.0;

        markers.markers.push_back(arrow);
    }

    histogram_pub_->publish(markers);
}

void VFHPlanner::visualize_direction(double angle, double speed)
{
    visualization_msgs::msg::Marker marker;
    marker.header.frame_id = robot_frame_;
    marker.header.stamp = this->now();
    marker.id = 0;
    marker.type = visualization_msgs::msg::Marker::LINE_STRIP;
    marker.action = visualization_msgs::msg::Marker::ADD;
    marker.pose.orientation.w = 1.0;
    marker.scale.x = v_path_width_;
    marker.color.b = 1.0;
    marker.color.a = 1.0;
    marker.lifetime = rclcpp::Duration::from_seconds(1.0 / hz_);

    double length = std::max(0.3, std::min(speed * 5.0, 1.5));
    int num_pts = 10;
    for (int i = 0; i <= num_pts; i++)
    {
        double t = static_cast<double>(i) / num_pts * length;
        geometry_msgs::msg::Point p;
        p.x = t * std::cos(angle);
        p.y = t * std::sin(angle);
        marker.points.push_back(p);
    }
    selected_trajectory_pub_->publish(marker);
}
