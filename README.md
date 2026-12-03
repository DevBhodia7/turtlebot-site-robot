# Autonomous Construction-Site Robot

TurtleBot3 Burger · ROS 2 Humble · Nav2 · OpenCV · custom CNN

A TurtleBot3 drives itself to the construction-site zone a user picks. It stops when someone holds up a red sheet and carries on to the same goal when they show a green one. On arrival it checks with its camera that it reached the right zone: it reads the zone's colour, counts the zone's marker shapes with OpenCV and counts light bulbs with BulbNet, a CNN trained from scratch.

This was a group project of three students for ECTE477 Programming Autonomous Systems at the University of Wollongong in Dubai, Autumn 2026. The repository holds the submitted code.

![Four moments from one drive: the Nav2 path in RViz beside the robot's camera, from 1.50 m remaining to arrival and inspection](docs/drive.jpg)

*One drive from the Material Storage Zone to the Electrical Zone, from 1.50 m remaining to arrival and inspection.*

## How it works

![Nodes on the robot and the lab PC, and the topics between them](docs/architecture.png)

| Node | Job |
|---|---|
| `destination_selector` | Shows the zone menu and sends the Nav2 goal. On red it cancels the goal and holds the robot; on green it re-sends the same goal. On arrival it asks the vision nodes to verify the zone. |
| `sheet_detector` | Finds a red or green A4 sheet using HSV colour and shape checks, confirmed over 3 frames. |
| `zone_inspector` | Identifies the zone by colour and counts its shapes with OpenCV, voting over 10 frames. |
| `bulb_counter` | Counts light bulbs with BulbNet through OpenCV's DNN module, so the lab PC needs no PyTorch. |
| `live_view` | Runs the dashboard: live camera with overlays, the mission state and the last result. |
| `zone_recorder` | A setup tool that saves the robot's current pose as a zone goal. |

Nav2 plans and drives every route, with AMCL localising on a map made with Cartographer. No motion is hard-coded.

## Results from lab runs

![Dashboard with a red sheet in view (robot holding) and with a green sheet in view (driving on to the same goal)](docs/red_green.jpg)

- **Stop and resume:** showing the red sheet mid-drive cancelled the goal and held the robot. The green sheet re-sent the same goal, with 0.83 m left in the capture above.
- **Zone checks:** the robot verified all three zones as the requested one, with 10 of 10 frames agreeing on both the zone and the counts.
  - Material Storage: 1 yellow circle and 3 bulbs.
  - Electrical: 4 blue squares, ignoring the crimson shapes.
  - Mechanical: 3 circles, 1 square and 1 triangle.
- **BulbNet:** on validation data it reached a detection F1 of 0.937 at IoU 0.5. It gave the exact bulb count on 90.8% of dataset images and 84.2% of lab-style composites, and made no detections on bulb-free images. Details are in [`bulbnet/`](bulbnet/).

| Zone check (OpenCV) | Bulb count (BulbNet) |
|---|---|
| ![Material Storage result: 1 yellow circle and 3 bulbs counted, MATCH](docs/zone_result.jpg) | ![BulbNet boxes three bulbs on the Material Storage card and ignores the candle](docs/bulbnet_card.jpg) |

## Build

```bash
mkdir -p ~/ros2_ws/src && cp -r construction_robot ~/ros2_ws/src/
cd ~/ros2_ws && colcon build --packages-select construction_robot
source install/setup.bash
```

The selector opens in its own terminal window, which needs `xterm` (`sudo apt install xterm`). You can also pass another terminal, for example `selector_terminal:='gnome-terminal --wait --'`.

## Run

Every terminal, on the robot's Raspberry Pi and on the PC, must use the same `ROS_DOMAIN_ID`.

On the Pi, over SSH, in two terminals:

```bash
export TURTLEBOT3_MODEL=burger
ros2 launch turtlebot3_bringup robot.launch.py
ros2 run v4l2_camera v4l2_camera_node --ros-args -p image_size:="[320,240]"
```

On the PC:

```bash
ros2 launch construction_robot construction_robot.launch.py
```

In RViz, set the robot's pose once with **2D Pose Estimate**. Then pick a zone in the selector window: 1 Material Storage (yellow), 2 Mechanical (pink) or 3 Electrical (blue).

The launch arguments are `map`, `params_file`, `zones_file`, `model`, `vision_params`, `use_rviz` and `selector_terminal`. Each node can also run on its own, for example `ros2 run construction_robot sheet_detector`.

**Recording zone goals:** drive the robot in front of a zone card with `ros2 run turtlebot3_teleop teleop_keyboard`. Then run `ros2 run construction_robot zone_recorder` and type the zone colour. It writes `~/zones.yaml`, which you pass with `zones_file:=$HOME/zones.yaml`.

**Mapping (done once):**

```bash
ros2 launch turtlebot3_cartographer cartographer.launch.py
ros2 run turtlebot3_teleop teleop_keyboard
ros2 run nav2_map_server map_saver_cli -f ~/maps/project_map_good
```

`tools/` holds the helper scripts used in the lab sessions. `restart_robot.sh` starts every part in its own terminal tab, and `check_robot.sh` checks the robot, map, localisation and nodes. Set the robot's address and ROS domain at the top of each script.

## Repository layout

```
construction_robot/          ROS 2 package (ament_python)
  construction_robot/          node code
  launch/                      construction_robot.launch.py starts the whole PC side
  config/                      Nav2 parameters, zone goal poses, vision parameters
  maps/                        saved Cartographer map of the arena
  models/                      deployed BulbNet model (ONNX) and its settings
  fonts/                       Inter font for the dashboard
bulbnet/                     BulbNet training notebook, evaluation script, results and test photos
tools/                       lab helper scripts
docs/                        images for this README
```

## Licence

The code is released under Apache-2.0 (see [`LICENSE`](LICENSE)). The Inter font files are under the SIL Open Font Licence ([`construction_robot/fonts/LICENSE-Inter-OFL.txt`](construction_robot/fonts/LICENSE-Inter-OFL.txt)).
