#include "vfh_planner/vfh_planner.h"

int main(int argc, char ** argv)
{
    rclcpp::init(argc, argv);
    auto node = std::make_shared<VFHPlanner>();
    rclcpp::spin(node);
    rclcpp::shutdown();
    return 0;
}
