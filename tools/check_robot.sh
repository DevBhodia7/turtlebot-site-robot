#!/bin/bash
# ECTE477 - one-command health check. Run on the LAB PC after starting everything:
#     bash ~/check_robot.sh
# Every line is OK (green) or FIX (red) with the exact command to fix it.
PI_IP=192.168.0.100   # set to the robot's address
DOMAIN=2
MAP=$HOME/maps/project_map_good.yaml

source /opt/ros/humble/setup.bash 2>/dev/null
export ROS_DOMAIN_ID=$DOMAIN
G='\033[1;32m'; R='\033[1;31m'; Y='\033[1;33m'; N='\033[0m'
ok()   { echo -e "  ${G}OK${N}   $*"; }
fix()  { echo -e "  ${R}FIX${N}  $1"; [ -n "$2" ] && echo -e "         ${Y}-> $2${N}"; FAILS=$((FAILS+1)); }
section() { echo -e "\n\033[1m$*\033[0m"; }
FAILS=0

section "1. Files on this PC"
for f in "$MAP" "$HOME/nav2_params.yaml" "$HOME/zones.yaml" "$HOME/sheet_detector.py" "$HOME/zone_inspector.py" \
         "$HOME/destination_selector.py" "$HOME/live_view.py" "$HOME/dashboard_ui.py" "$HOME/bulb_models.py"; do
  [ -f "$f" ] && ok "$f" || fix "missing $f" "reinstall: bash ~/Downloads/update_centring.sh  (map: unzip ECTE477_robot_v2.zip, bash ECTE477_robot/install.sh)"
done
if grep -q "def visual_centre" ~/destination_selector.py 2>/dev/null && grep -q "final alignment removed" ~/destination_selector.py; then
  ok "selector = working version (no alignment, camera centring)"
else
  fix "selector is an old version" "bash \"\$(ls -t ~/Downloads/update_centring*.sh | head -1)\""
fi
python3 -c "import yaml,os; z=yaml.safe_load(open(os.path.expanduser('~/zones.yaml'))); assert all(k in z for k in ('yellow','pink','blue'))" 2>/dev/null \
  && ok "zones.yaml has yellow, pink, blue" || fix "zones.yaml incomplete" "record with: python3 ~/zone_recorder.py"

section "2. Robot (Pi $PI_IP, domain $DOMAIN)"
ping -c 1 -W 2 "$PI_IP" >/dev/null 2>&1 && ok "Pi reachable" || fix "Pi not reachable" "robot on? same Wi-Fi? battery?"
if timeout 6 ros2 topic echo /scan --once >/dev/null 2>&1; then ok "/scan (lidar) arriving"
else fix "no /scan" "Pi tab: export ROS_DOMAIN_ID=$DOMAIN; export TURTLEBOT3_MODEL=burger; ros2 launch turtlebot3_bringup robot.launch.py"; fi
if timeout 6 ros2 topic echo /odom --once >/dev/null 2>&1; then ok "/odom (wheels) arriving"
else fix "no /odom" "robot bringup not running on the Pi (see above) - or: ros2 service call /motor_power std_srvs/srv/SetBool \"{data: true}\""; fi
if timeout 6 ros2 topic echo /image_raw --once --no-arr >/dev/null 2>&1; then ok "/image_raw (camera) arriving"
else fix "no /image_raw" "Pi tab: export ROS_DOMAIN_ID=$DOMAIN; ros2 run v4l2_camera v4l2_camera_node --ros-args -p image_size:=\"[320,240]\""; fi
n=$(ros2 topic info /scan 2>/dev/null | awk '/Publisher count/{print $3}')
[ "${n:-0}" -le 1 ] && ok "only ONE robot on domain $DOMAIN" \
  || fix "$n lidars on domain $DOMAIN - another group is on your domain" "move Pi + PC to a free domain number"

section "3. Map + localisation"
y=$(ros2 param get /map_server yaml_filename 2>/dev/null)
case "$y" in
  *project_map_good.yaml*) ok "map_server uses project_map_good.yaml" ;;
  "") fix "map_server not running" "tab: ros2 launch nav2_bringup localization_launch.py map:=$MAP params_file:=$HOME/nav2_params.yaml use_sim_time:=False" ;;
  *) fix "map_server uses the WRONG map: $y" "restart localisation with map:=$MAP" ;;
esac
for n in map_server amcl; do
  if ros2 lifecycle get /$n 2>/dev/null | grep -q '^active'; then ok "$n active"
  else
    ros2 lifecycle set /$n configure >/dev/null 2>&1; ros2 lifecycle set /$n activate >/dev/null 2>&1
    ros2 lifecycle get /$n 2>/dev/null | grep -q '^active' && ok "$n active (activated now)" || fix "$n not active" "restart the localisation tab"
  fi
done
if timeout 6 ros2 run tf2_ros tf2_echo map base_footprint 2>/dev/null | grep -q Translation; then ok "robot is localised on the map"
else fix "no map -> robot position" "RViz: 2D Pose Estimate, then teleop a little until the laser dots sit on the walls"; fi

section "4. Navigation"
for n in controller_server planner_server behavior_server bt_navigator; do
  if ros2 lifecycle get /$n 2>/dev/null | grep -q '^active'; then ok "$n active"
  else
    for m in controller_server smoother_server planner_server behavior_server bt_navigator waypoint_follower velocity_smoother; do
      ros2 lifecycle set /$m configure >/dev/null 2>&1; ros2 lifecycle set /$m activate >/dev/null 2>&1; done
    ros2 lifecycle get /$n 2>/dev/null | grep -q '^active' && ok "$n active (activated now)" \
      || fix "$n not running" "tab: ros2 launch nav2_bringup navigation_launch.py params_file:=$HOME/nav2_params.yaml use_sim_time:=False"
  fi
done

section "5. Vision nodes"
nodes=$(ros2 node list 2>/dev/null)
for n in sheet_detector zone_inspector live_view bulb_counter; do
  echo "$nodes" | grep -q "/$n\$" && ok "$n running" || fix "$n not running" "tab: export ROS_DOMAIN_ID=$DOMAIN; python3 ~/$n.py"
done
c=$(echo "$nodes" | grep -c "/zone_inspector$")
[ "$c" -le 1 ] || fix "$c zone_inspectors running (duplicates)" "close the extra tab(s)"

echo
if [ "$FAILS" -eq 0 ]; then
  echo -e "${G}ALL GOOD - start the selector:${N}  export ROS_DOMAIN_ID=$DOMAIN; python3 ~/destination_selector.py"
else
  echo -e "${R}$FAILS thing(s) to fix above${N} - fix them and run  bash ~/check_robot.sh  again"
fi
