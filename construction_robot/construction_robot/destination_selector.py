#!/usr/bin/env python3
"""ECTE477 destination selector.

Pick a construction zone; Nav2 plans and drives there (no hard-coded motion).
Zone poses come from ~/zones.yaml (written by zone_recorder.py).

While driving, listens to /sheet_state from sheet_detector.py:
  red   -> cancel the Nav2 goal, publish zero velocity, stay stopped
  green -> re-send the SAME stored goal (user does not re-select)
"""
import json
import os
import shutil
import subprocess
import sys
import time

import math

import cv2
import numpy as np

import rclpy
import yaml
from geometry_msgs.msg import PoseStamped, Twist
from nav2_simple_commander.robot_navigator import BasicNavigator, TaskResult
from rclpy.duration import Duration
from std_msgs.msg import String
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    from construction_robot import zone_inspector as zi     # installed package
except ImportError:
    import zone_inspector as zi                             # script next to this file (~)
from tf2_ros import Buffer, TransformListener

MENU = [('1', 'yellow'), ('2', 'pink'), ('3', 'blue')]
TIMEOUT_S = 180  # driving time limit per goal (paused time is not counted)


def load_zones(path):
    path = os.path.expanduser(path)
    if not os.path.exists(path):
        sys.exit(f'{path} not found - run zone_recorder first.')
    with open(path) as f:
        zones = yaml.safe_load(f) or {}
    missing = [c for _, c in MENU if c not in zones]
    if missing:
        sys.exit(f'Missing zones in {path}: {missing}')
    return zones


class Selector:
    def __init__(self):
        self.nav = BasicNavigator()
        self.sheet = 'none'
        self.report = None
        self.nav.create_subscription(String, '/sheet_state', self.on_sheet, 10)
        self.nav.create_subscription(String, '/zone_report', self.on_report, 10)
        self.objects = None
        self.nav.create_subscription(String, '/object_report', self.on_objects, 10)
        self.cmd_pub = self.nav.create_publisher(Twist, '/cmd_vel', 10)
        self.inspect_pub = self.nav.create_publisher(String, '/inspect_request', 10)
        self.status_pub = self.nav.create_publisher(String, '/robot_status', 10)   # for the dashboard only
        self.frame_msg = None      # latest camera image - only subscribed while centring (saves Wi-Fi)
        self.visual_centring = False
        self.target = None
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self.nav)   # map -> base pose for final alignment

    def status(self, state, **extra):
        """Tell the live dashboard what the robot is doing (display only)."""
        msg = {'state': state, 'target': self.target}
        msg.update(extra)
        self.status_pub.publish(String(data=json.dumps(msg)))

    def on_sheet(self, msg):
        self.sheet = msg.data

    def on_report(self, msg):
        self.report = json.loads(msg.data)

    def on_objects(self, msg):
        self.objects = json.loads(msg.data)

    def request_report(self, colour, timeout_s=20.0):
        """Ask zone_inspector (and bulb_counter) for a report; returns (zone_report, object_report)."""
        self.report = None
        self.objects = None
        self.inspect_pub.publish(String(data=colour))
        print('Inspecting zone with the camera...')
        self.status('INSPECTING')
        end = time.time() + timeout_s
        warned = False
        while rclpy.ok() and self.report is None and time.time() < end:      # zone report (required)
            rclpy.spin_once(self.nav, timeout_sec=0.1)
            if not warned and time.time() > end - timeout_s + 5.0:   # inspector answers within ~3 s
                print('\n  !!! zone_inspector is NOT answering - start it in another tab:'
                      '\n  !!!   export ROS_DOMAIN_ID=<same domain>; python3 ~/zone_inspector.py\n')
                warned = True
        end = time.time() + 3.0                                                 # bulb report (if node running)
        while rclpy.ok() and self.objects is None and time.time() < end:
            rclpy.spin_once(self.nav, timeout_sec=0.1)
        return self.report, self.objects

    # ------------------------------------------------------------------ camera-based arrival
    def card_in_view(self, colour):
        """Where the requested zone colour is in the current camera image (None if not visible)."""
        if self.frame_msg is None:
            return None
        m = self.frame_msg
        try:
            frame = np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, -1)[..., :3]
            if m.encoding.lower().startswith('rgb'):
                frame = frame[..., ::-1]
        except Exception:
            return None
        small = cv2.resize(frame, (320, int(320 * m.height / m.width)), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(cv2.GaussianBlur(small, (5, 5), 0), cv2.COLOR_BGR2HSV)
        mask = zi.colour_mask(hsv, zi.ZONES[colour][1])
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        H, W = mask.shape
        blobs = [c for c in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
                 if cv2.contourArea(c) >= 0.0015 * H * W]
        if not blobs or sum(cv2.contourArea(c) for c in blobs) < 0.005 * H * W:
            return None
        x, y, w, h = cv2.boundingRect(np.vstack(blobs))
        e = 3
        return {'cx': (x + w / 2) / W * 2 - 1,               # -1 = left edge, +1 = right edge
                'left': x <= e, 'right': x + w >= W - e, 'top': y <= e, 'bottom': y + h >= H - e}

    def visual_centre(self, colour, timeout_s=15.0):
        """Arrival is only accepted when the WHOLE zone card is in the camera view: turn toward
        the card (scanning +-70 deg if it is not visible), back up a little if it is cut off at the
        top/bottom or fills the view, and centre it. Uses only the camera, so it works even if the
        map position is a few cm / degrees off."""
        print('Centring the zone card in the camera view...')
        self.status('CENTRING')
        self.frame_msg = None
        self.frame_t = 0.0

        def on_frame(m):
            self.frame_msg, self.frame_t = m, time.time()
        sub = self.nav.create_subscription(Image, '/image_raw', on_frame, qos_profile_sensor_data)
        try:
            return self._centre(colour, timeout_s)
        finally:
            self.nav.destroy_subscription(sub)

    def _pulse(self, v, w, seconds):
        """Move for a short, fixed time, then stop and remember when we stopped."""
        end = time.time() + seconds
        while rclpy.ok() and time.time() < end:
            tw = Twist(); tw.linear.x = float(v); tw.angular.z = float(w)
            self.cmd_pub.publish(tw)
            rclpy.spin_once(self.nav, timeout_sec=0.05)
        self.stop_robot()
        self.stopped_at = time.time()

    def _fresh_view(self, colour, wait_s=0.5, limit_s=3.0):
        """Card position from a frame that ARRIVED at least wait_s after the robot stopped
        (the camera stream is slow/late over Wi-Fi, so older frames show the robot mid-turn)."""
        end = time.time() + limit_s
        while rclpy.ok() and time.time() < end:
            rclpy.spin_once(self.nav, timeout_sec=0.05)
            if self.frame_msg is not None and self.frame_t >= self.stopped_at + wait_s:
                return True, self.card_in_view(colour)
        return False, None

    def _centre(self, colour, timeout_s):
        """Step-and-check: small move -> stop -> look at a fresh frame -> decide. No overshoot."""
        end, backed, scanned, good = time.time() + timeout_s + 10.0, 0.0, 0.0, 0
        scan_plan = [0.25] * 5 + [-0.25] * 10 + [0.25] * 5        # 0.25 rad (~14 deg) steps: L 70, R 140, back
        self.stopped_at = time.time()
        while rclpy.ok() and time.time() < end:
            have, b = self._fresh_view(colour)
            if not have:
                print('  (no camera frames - is the camera running?)')
                break
            if b is None:                                       # card not visible -> scan in steps
                good = 0
                if not scan_plan:
                    break
                step = scan_plan.pop(0)
                self._pulse(0.0, math.copysign(0.35, step), abs(step) / 0.35)
            elif (b['top'] or b['bottom'] or (b['left'] and b['right'])) and backed < 0.15:
                good = 0
                self._pulse(-0.05, 0.0, 0.6)                    # back up 3 cm
                backed += 0.03
            elif b['left'] or b['right']:
                good = 0                                        # cut off at a side -> turn ~7 deg toward it
                self._pulse(0.0, 0.3 if b['left'] else -0.3, 0.4)
            elif abs(b['cx']) > 0.12:
                good = 0                                        # turn by about the angle the card is off-centre
                ang = 0.8 * abs(b['cx']) * 0.54                 # 0.54 rad = half the camera's field of view
                self._pulse(0.0, -math.copysign(0.3, b['cx']), max(0.1, ang / 0.3))
            else:
                good += 1                                       # whole card in view and centred
                if good >= 2:                                   # confirmed on two fresh frames
                    print('Whole zone card in view and centred -> zone reached.')
                    return True
                self.stopped_at = time.time() - 0.3             # just wait for one more fresh frame
        self.stop_robot()
        print('Could not get the whole card in view (counting what is visible).')
        return False

    def inspect(self, colour, zone):
        """Verify the zone. If the zone colour is not in view (Nav2 stops within its goal tolerance,
        so the card can be just out of frame), look around a little: left, right, then back up."""
        # (final alignment removed - the robot inspects where Nav2 stops)
        if False:   # camera centring removed
            self.visual_centre(colour)
        r, o = self.request_report(colour)
        searches = [('turning left ~17 deg', 0.30, 0.0), ('turning right ~17 deg', -0.60, 0.0),
                    ('backing up 8 cm', 0.30, -0.08)]
        for label, turn, back in searches:
            if r is None or r.get('detected_colour'):
                break
            print(f'No zone colour in view -> searching ({label})...')
            self.status('SEARCHING', detail=label)
            if turn:
                self.timed_move(0.0, math.copysign(0.4, turn), abs(turn) / 0.4)
            if back:
                self.timed_move(math.copysign(0.05, back), 0.0, abs(back) / 0.05)
            r, o = self.request_report(colour)
        if r is None:
            print('No report from zone_inspector (is it running?)')
            return
        counts = ', '.join(f'{n} {s}(s)' for s, n in r['shape_counts'].items()) or 'none'
        print('\n========== ZONE VERIFICATION ==========')
        print(f"Requested destination : {r['requested_zone']}")
        print(f"Detected destination  : {r['detected_zone']}")
        print(f"Shapes counted ({r['detected_colour'] or 'no zone colour'} only): {counts}  (total {r['total_shapes']})")
        print(f"Frame agreement       : {r['frame_agreement']} frames (not a probability)")
        print(f"Result                : {r['verification']}")
        o = self.objects
        if o is not None and o.get('count') is None:
            print(f"Objects (CNN)         : not available ({o.get('error', 'no result')})")
        elif o is not None:
            print(f"Objects (CNN)         : {o['count']} {o['object']}(s)  "
                  f"(frame agreement {o['frame_agreement']}, mean CNN score {o['mean_cnn_score']} - not a probability)")
        else:
            print('Objects (CNN)         : no report (is bulb_counter running?)')
        print('=======================================')
        self.status('DONE', verification=r['verification'], detected=r['detected_zone'])
        self.show_result_card(colour, r, o)

    @staticmethod
    def show_result_card(colour, r, o, height=300):
        """Labelled result photo: camera photo | shapes found | bulbs found, with the report
        printed underneath. Saved in ~/zone_photos and opened on screen for cross-checking."""
        tiles = []
        for key, title in (('photo_raw', 'Camera photo'), ('photo_shapes', 'Shapes counted (OpenCV)')):
            im = cv2.imread(r.get(key, '')) if r.get(key) else None
            if im is not None:
                tiles.append((im, title))
        if o and o.get('photo_bulbs'):
            im = cv2.imread(o['photo_bulbs'])
            if im is not None:
                tiles.append((im, 'Bulbs counted (CNN)'))
        if not tiles:
            if not r.get('photo_raw'):
                print('(No photos in the report -> the zone_inspector running is an OLD version: '
                      'restart that tab with  python3 ~/zone_inspector.py)')
            else:
                print(f"(Photo {r['photo_raw']} not readable here - is zone_inspector running on another machine?)")
            blank = np.full((height, 400, 3), 230, np.uint8)
            cv2.putText(blank, 'no camera photo', (110, height // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 1)
            tiles.append((blank, 'Camera photo'))
        panels = []
        for im, title in tiles:
            im = cv2.resize(im, (int(im.shape[1] * height / im.shape[0]), height))
            bar = np.full((28, im.shape[1], 3), 40, np.uint8)
            cv2.putText(bar, title, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
            panels.append(np.vstack([bar, im]))
        top = np.hstack(panels)
        shapes = ', '.join(f'{n} {k}' for k, n in r['shape_counts'].items()) or 'none'
        bulbs = (f"{o['count']} light bulb(s)" if o and o.get('count') is not None
                 else 'not available' if o else 'no report')
        ok = r['verification'] == 'MATCH'
        lines = [(f"Requested: {r['requested_zone']}    Detected: {r['detected_zone']}", (0, 0, 0)),
                 (f"Shapes ({r['detected_colour'] or 'no zone colour'} only): {shapes}  (total {r['total_shapes']})", (0, 0, 0)),
                 (f"Bulbs: {bulbs}", (0, 0, 0)),
                 (f"Frame agreement: zone {r['frame_agreement']}, counts {r.get('count_agreement', '-')} "
                  f"(not a probability)", (90, 90, 90)),
                 (f"RESULT: {r['verification']}", (0, 140, 0) if ok else (0, 0, 200))]
        panel = np.full((34 * len(lines) + 16, top.shape[1], 3), 255, np.uint8)
        for i, (t, col) in enumerate(lines):
            cv2.putText(panel, t, (12, 34 + 34 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.7, col,
                        2 if t.startswith('RESULT') else 1, cv2.LINE_AA)
        card = np.vstack([top, panel])
        folder = os.path.expanduser('~/zone_photos')
        os.makedirs(folder, exist_ok=True)
        path = os.path.join(folder, f"{time.strftime('%Y%m%d_%H%M%S')}_{colour}_RESULT.png")
        cv2.imwrite(path, card)
        print(f'Labelled photo saved: {path}')
        if not os.environ.get('DISPLAY'):
            print('(no DISPLAY in this terminal -> popup not possible; open the file above)')
            return
        # popup in its own process (stays open, on top) so the menu keeps working; close it with any key
        popup = ("import cv2, sys\n"
                 "im = cv2.imread(sys.argv[1]); w = 'Zone result - press any key to close'\n"
                 "cv2.namedWindow(w, cv2.WINDOW_NORMAL); cv2.imshow(w, im)\n"
                 "cv2.resizeWindow(w, min(im.shape[1], 1500), min(im.shape[0], 900))\n"
                 "try: cv2.setWindowProperty(w, cv2.WND_PROP_TOPMOST, 1)\n"
                 "except Exception: pass\n"
                 "import time\nt0 = time.time()\nwhile cv2.waitKey(100) < 0 and time.time() - t0 < 300: pass\n")
        try:
            subprocess.Popen([sys.executable, '-c', popup, path], start_new_session=True,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except Exception:
            viewer = shutil.which('eog') or shutil.which('xdg-open')
            if viewer:
                subprocess.Popen([viewer, path], start_new_session=True,
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def make_pose(self, z):
        p = PoseStamped()
        p.header.frame_id = 'map'
        p.header.stamp = self.nav.get_clock().now().to_msg()
        p.pose.position.x = float(z['x'])
        p.pose.position.y = float(z['y'])
        p.pose.orientation.z = float(z['qz'])
        p.pose.orientation.w = float(z['qw'])
        return p

    def robot_pose(self):
        """(x, y, yaw) of the robot in the map frame, or None."""
        for base in ('base_footprint', 'base_link'):
            try:
                t = self.tf_buffer.lookup_transform("map", base, Time()).transform
                q = t.rotation
                return t.translation.x, t.translation.y, math.atan2(2 * (q.w * q.z + q.x * q.y),
                                                                    1 - 2 * (q.y * q.y + q.z * q.z))
            except Exception:
                continue
        return None

    def timed_move(self, v, w, seconds):
        end = time.time() + seconds
        while rclpy.ok() and time.time() < end:
            tw = Twist(); tw.linear.x = float(v); tw.angular.z = float(w)
            self.cmd_pub.publish(tw)
            rclpy.spin_once(self.nav, timeout_sec=0.05)
        self.stop_robot()

    def align(self, zone):
        """Nav2 accepts the goal anywhere within 0.25 m / 0.25 rad, which can leave the marker card
        out of the camera view. Slowly turn to the recorded heading, creep along it (max 0.20 m)
        to the recorded spot, then fix the heading again. Small, slow moves only."""
        gx, gy = float(zone['x']), float(zone['y'])
        gyaw = 2 * math.atan2(float(zone['qz']), float(zone['qw']))
        for _ in range(20):                               # let TF arrive
            if self.robot_pose():
                break
            rclpy.spin_once(self.nav, timeout_sec=0.05)
        if not self.robot_pose():
            print('(final alignment skipped: no map->base transform)')
            return

        def turn_to_heading(limit_s=6.0):
            end = time.time() + limit_s
            while rclpy.ok() and time.time() < end:
                x, y, yaw = self.robot_pose()
                err = math.atan2(math.sin(gyaw - yaw), math.cos(gyaw - yaw))
                if abs(err) < 0.04:
                    break
                tw = Twist(); tw.angular.z = max(-0.4, min(0.4, 1.5 * err))
                if abs(tw.angular.z) < 0.12:
                    tw.angular.z = math.copysign(0.12, err)
                self.cmd_pub.publish(tw)
                rclpy.spin_once(self.nav, timeout_sec=0.05)
            self.stop_robot()

        turn_to_heading()
        x, y, yaw = self.robot_pose()
        along = (gx - x) * math.cos(gyaw) + (gy - y) * math.sin(gyaw)   # + = goal is ahead
        along = max(-0.20, min(0.20, along))
        if abs(along) > 0.04:
            print(f'Final alignment: moving {along * 100:+.0f} cm to the recorded zone spot')
            self.timed_move(math.copysign(0.05, along), 0.0, abs(along) / 0.05)
            turn_to_heading()

    def stop_robot(self):
        for _ in range(5):
            self.cmd_pub.publish(Twist())
            rclpy.spin_once(self.nav, timeout_sec=0.05)

    def drive_to(self, zone):
        """Drive to zone, pausing on red and resuming on green. Returns TaskResult."""
        goal = self.make_pose(zone)       # stored goal, reused after every pause
        self.nav.clearAllCostmaps()
        self.nav.goToPose(goal)
        driving_time = 0.0

        while True:
            if not self.nav.isTaskComplete():          # also processes /sheet_state
                fb = self.nav.getFeedback()
                if fb:
                    t = driving_time + Duration.from_msg(fb.navigation_time).nanoseconds / 1e9
                    print(f'  distance remaining: {fb.distance_remaining:.2f} m   ', end='\r')
                    if time.time() - getattr(self, '_last_status', 0) > 0.5:
                        self.status('DRIVING', distance=round(fb.distance_remaining, 2))
                        self._last_status = time.time()
                    if t > TIMEOUT_S:
                        self.nav.cancelTask()
                        return TaskResult.CANCELED
                if self.sheet == 'red':
                    if fb:
                        driving_time += Duration.from_msg(fb.navigation_time).nanoseconds / 1e9
                    self.nav.cancelTask()
                    self.stop_robot()
                    print('\nRED sheet detected -> STOPPED. Staying stopped until a GREEN sheet is shown...')
                    self.status('STOPPED (RED)')
                    # stay stopped: keep commanding zero velocity until green (removing the red is not enough)
                    last = 0.0
                    while rclpy.ok() and self.sheet != 'green':
                        rclpy.spin_once(self.nav, timeout_sec=0.05)
                        if time.time() - last > 0.2:
                            self.cmd_pub.publish(Twist()); last = time.time()
                    print('GREEN sheet detected -> RESUMING to the same destination.')
                    self.status('RESUMING')
                    goal.header.stamp = self.nav.get_clock().now().to_msg()
                    self.nav.goToPose(goal)
                continue
            print()
            return self.nav.getResult()

    def run(self, zones):
        print('Waiting for Nav2 (set the 2D Pose Estimate in RViz if not done)...')
        self.nav.initial_pose_received = True   # do not overwrite the RViz 2D pose
        self.nav.waitUntilNav2Active()
        print('Nav2 active.')
        while rclpy.ok():
            self.status('WAITING FOR ZONE')
            print('\nSelect destination:')
            for key, colour in MENU:
                print(f'  {key}) {zones[colour]["name"]} ({colour})')
            choice = input('Zone [1/2/3, q to quit]: ').strip().lower()
            if choice == 'q':
                break
            colour = dict(MENU).get(choice, choice if choice in zones else None)
            if colour is None:
                print('Invalid choice.')
                continue
            zone = zones[colour]
            self.target = zone['name']
            self.status('DRIVING')
            print(f'Requested destination: {zone["name"]} ({colour}) '
                  f'at x={zone["x"]}, y={zone["y"]}')
            result = self.drive_to(zone)
            if result == TaskResult.SUCCEEDED:
                print(f'Arrived at requested destination: {zone["name"]}')
                self.status('ARRIVED')
                self.inspect(colour, zone)
            elif result == TaskResult.CANCELED:
                print('Navigation canceled (time limit).')
                self.status('FAILED', detail='time limit')
            else:
                print('Navigation failed (goal unreachable).')
                self.status('FAILED', detail='goal unreachable')


def main():
    rclpy.init()
    sel = Selector()
    sel.nav.declare_parameter('zones_file', '~/zones.yaml')
    sel.nav.declare_parameter('visual_centring', False)   # turn/back up until the whole card is in view
    sel.visual_centring = bool(sel.nav.get_parameter('visual_centring').value)
    zones_file = sel.nav.get_parameter('zones_file').value
    if not os.path.exists(os.path.expanduser(zones_file)):        # fall back to the installed copy
        try:
            from ament_index_python.packages import get_package_share_directory
            zones_file = os.path.join(get_package_share_directory('construction_robot'), 'config', 'zones.yaml')
        except Exception:
            pass
    zones = load_zones(zones_file)
    try:
        sel.run(zones)
    except KeyboardInterrupt:
        sel.nav.cancelTask()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
