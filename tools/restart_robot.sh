#!/bin/bash
# ECTE477 - restart EVERYTHING (Pi robot + camera, Nav2, RViz, vision nodes, selector)
# Home-folder mode: the node scripts are copied to ~/ and run with python3 (the way they were run in the lab).
# Run on the LAB PC:   bash ~/restart_robot.sh
# Each part opens in its own terminal tab. The Pi tabs may ask for the Pi password.

PI=ubuntu@192.168.0.100   # set to the robot's user and address
DOMAIN=2
MAP=$HOME/maps/project_map_good.yaml
PARAMS=$HOME/nav2_params.yaml
[ -f "$PARAMS" ] || PARAMS=$HOME/Downloads/ece477_backup/nav2_params.yaml

source /opt/ros/humble/setup.bash
export ROS_DOMAIN_ID=$DOMAIN
export TURTLEBOT3_MODEL=burger

say() { echo -e "\n\033[1;36m==> $*\033[0m"; }
warn() { echo -e "\033[1;33m    $*\033[0m"; }

# open a new terminal tab that runs a command and stays open afterwards
tab() {
  local title="$1" cmd="$2"
  local full="export ROS_DOMAIN_ID=$DOMAIN; export TURTLEBOT3_MODEL=burger; echo '[$title]'; $cmd; echo; echo '[$title] stopped - press Ctrl+D to close'; exec bash"
  if [ -n "$DRY_RUN" ]; then echo "    TAB [$title]: $cmd"; return; fi
  if command -v gnome-terminal >/dev/null; then
    gnome-terminal --tab --title="$title" -- bash -ic "$full" >/dev/null 2>&1
  else
    xterm -T "$title" -e bash -ic "$full" &
  fi
  sleep 1
}

# wait (max $2 s) until a command succeeds
wait_for() {
  local what="$1" limit="$2"; shift 2
  [ -n "$DRY_RUN" ] && return 0
  for ((t = 0; t < limit; t += 2)); do
    "$@" >/dev/null 2>&1 && { echo "    $what: OK"; return 0; }
    sleep 2
  done
  warn "$what: not ready after ${limit}s"; return 1
}

is_active() { ros2 lifecycle get "$1" 2>/dev/null | grep -q '^active'; }

# make sure a Nav2 node is active; configure/activate it by hand if it got stuck
activate() {
  [ -n "$DRY_RUN" ] && return 0
  for n in "$@"; do
    if wait_for "$n active" 20 is_active "$n"; then continue; fi
    warn "activating $n by hand..."
    ros2 lifecycle set "$n" configure >/dev/null 2>&1
    ros2 lifecycle set "$n" activate  >/dev/null 2>&1
    is_active "$n" && echo "    $n: OK (activated by hand)" || warn "$n STILL NOT ACTIVE - check its tab"
  done
}

# ---------------------------------------------------------------- checks
say "Checking files"
for f in "$MAP" "$PARAMS" "$HOME/zones.yaml" "$HOME/sheet_detector.py" "$HOME/zone_inspector.py" \
         "$HOME/live_view.py" "$HOME/destination_selector.py"; do
  [ -f "$f" ] && echo "    found   $f" || warn "MISSING $f"
done

# ---------------------------------------------------------------- 1. stop everything
say "1/6 Stopping old processes (PC and Pi)"
if [ -z "$DRY_RUN" ]; then
  pkill -f nav2_bringup; pkill -f rviz2; pkill -f map_server; pkill -f amcl
  pkill -f "controller_server|planner_server|bt_navigator|behavior_server|smoother_server|waypoint_follower|velocity_smoother|lifecycle_manager"
  pkill -f "sheet_detector.py|zone_inspector.py|live_view.py|destination_selector.py|bulb_counter.py"
  # [x]yz patterns so pkill does not match (and kill) the remote shell running these very commands
  ssh -o ConnectTimeout=5 "$PI" "pkill -f '[t]urtlebot3_bringup'; pkill -f '[r]obot_state_publisher'; pkill -f '[h]lds_laser'; pkill -f '[l]d08'; pkill -f '[t]urtlebot3_node'; pkill -f '[v]4l2_camera'" \
    || warn "could not reach the Pi to stop old nodes (is it on? same Wi-Fi?)"
  sleep 3
  ros2 daemon stop >/dev/null 2>&1; ros2 daemon start >/dev/null 2>&1
fi

# ---------------------------------------------------------------- 2. Pi: robot + camera
say "2/6 Starting the robot and camera on the Pi (type the Pi password in those tabs if asked)"
tab "PI robot"  "ssh -t $PI \"bash -ic 'export ROS_DOMAIN_ID=$DOMAIN; export TURTLEBOT3_MODEL=burger; ros2 launch turtlebot3_bringup robot.launch.py'\""
tab "PI camera" "sleep 3; ssh -t $PI \"bash -ic 'set -f; export ROS_DOMAIN_ID=$DOMAIN; ros2 run v4l2_camera v4l2_camera_node --ros-args -p image_size:=[320,240]'\""
wait_for "/scan (lidar)"       90 timeout 4 ros2 topic echo /scan --once
wait_for "/image_raw (camera)" 60 timeout 4 ros2 topic echo /image_raw --once --no-arr

# ---------------------------------------------------------------- 3. localisation
say "3/6 Localisation (map: $MAP)"
tab "1 localisation" "ros2 launch nav2_bringup localization_launch.py map:=$MAP params_file:=$PARAMS use_sim_time:=False"
activate /map_server /amcl

# ---------------------------------------------------------------- 4. RViz + 2D pose
say "4/6 RViz (set the pose first, so navigation can start)"
tab "3 rviz" "ros2 launch nav2_bringup rviz_launch.py"
echo
echo "    In RViz: click '2D Pose Estimate', click where the robot really is and drag in its heading."
echo "    Check the pink laser dots sit on the black walls."
[ -z "$DRY_RUN" ] && read -rp "    Press ENTER when the pose is set... "

# ---------------------------------------------------------------- 5. navigation
say "5/6 Navigation"
tab "2 navigation" "ros2 launch nav2_bringup navigation_launch.py params_file:=$PARAMS use_sim_time:=False"
activate /controller_server /planner_server /behavior_server /bt_navigator

# ---------------------------------------------------------------- 6. vision + selector
say "6/6 Vision nodes and destination selector"
tab "4 sheet detector" "python3 ~/sheet_detector.py"
tab "5 zone inspector" "python3 ~/zone_inspector.py"
{ [ -f "$HOME/yolo_bulbs.onnx" ] || [ -f "$HOME/bulbnet.onnx" ]; } && tab "bulb counter (CNN)" "python3 ~/bulb_counter.py"
tab "6 dashboard"      "python3 ~/live_view.py --ros-args -p video_width:=760"
sleep 3
tab "7 SELECTOR"       "python3 ~/destination_selector.py"

say "All started. Choose the zone in the '7 SELECTOR' tab."
