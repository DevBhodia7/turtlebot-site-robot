#!/usr/bin/env python3
"""ECTE477 - red/green A4 sheet detector.

Subscribes to the TurtleBot3 camera, processes a resized frame at a throttled rate
(default 5 fps, 160 px wide) and publishes the *debounced* sheet state on
/sheet_state (std_msgs/String): "red", "green" or "none".

A sheet is ONE large, roughly rectangular blob of the colour (not just any red pixels),
so the crimson/pink zone-marker shapes - several small blobs - never stop the robot.
Pink and red are neighbours on the hue circle (measured: pink zone card ~H 169-176 on the
robot camera, red A4 sheet ~H 176-178), so a red-ish blob is only accepted as the RED SHEET
if its MEDIAN hue is >= red_hue_split (default 175) or <= 10; otherwise it is pink -> ignored.
A colour only becomes the published state after it is seen in N consecutive processed
frames (default 3), so a single noisy frame cannot stop or restart the robot.
The reported score is the blob's share of the image - a relative size, NOT a probability.
"""
import time

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from std_msgs.msg import String


class SheetDetector(Node):
    def __init__(self):
        super().__init__('sheet_detector')
        self.declare_parameter('image_topic', '/image_raw')
        self.declare_parameter('rate_hz', 5.0)          # frames processed per second
        self.declare_parameter('width', 160)            # resized width (height keeps aspect)
        self.declare_parameter('min_fraction', 0.04)    # sheet blob must cover >= 4 % of the image (~1 m away)
        self.declare_parameter('min_rectangularity', 0.82)  # area / rotated box: sheet ~0.95, circle 0.785
        self.declare_parameter('frames_required', 3)    # consecutive frames to confirm a change
        self.declare_parameter('show', False)           # open an OpenCV debug window
        self.declare_parameter('red_hue_split', 175)    # median hue >= this (or <= 10) = red; below = pink

        p = lambda n: self.get_parameter(n).value
        self.period = 1.0 / float(p('rate_hz'))
        self.width = int(p('width'))
        self.min_fraction = float(p('min_fraction'))
        self.min_rect = float(p('min_rectangularity'))
        self.frames_required = int(p('frames_required'))
        self.show = bool(p('show'))
        self.red_split = int(p('red_hue_split'))

        self.bridge = CvBridge()
        self.last_processed = 0.0
        self.candidate = 'none'
        self.count = 0
        self.state = 'none'

        self.pub = self.create_publisher(String, '/sheet_state', 10)
        self.dbg_pub = self.create_publisher(Image, '/sheet_detector/debug', 1)
        self.create_subscription(Image, p('image_topic'), self.on_image, qos_profile_sensor_data)
        self.create_timer(0.5, self.publish_state)  # heartbeat so the selector always has the state
        self.get_logger().info(
            f'sheet_detector: {1 / self.period:.0f} fps, width {self.width}px, sheet blob >= '
            f'{self.min_fraction:.0%} of image, rectangularity >= {self.min_rect}, '
            f'{self.frames_required} consecutive frames, red = median hue >= {self.red_split} or <= 10 '
            f'(pink below that is ignored)')

    # HSV masks. OpenCV hue is 0-179; red wraps around 0, so it needs two ranges.
    @staticmethod
    def masks(hsv):
        red = cv2.inRange(hsv, (0, 120, 70), (10, 255, 255)) | \
              cv2.inRange(hsv, (160, 120, 70), (179, 255, 255))   # red + pink; split by median hue later
        green = cv2.inRange(hsv, (40, 60, 50), (92, 255, 255))   # lab green sheet is teal-ish (~H 81)
        k = np.ones((3, 3), np.uint8)
        close = np.ones((5, 5), np.uint8)
        clean = lambda m: cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_OPEN, k), cv2.MORPH_CLOSE, close)
        return clean(red), clean(green)

    def sheet_blob(self, mask):
        """Largest blob that looks like a sheet: big enough and roughly rectangular.
        Returns (share of image, contour) or (0, None)."""
        total = mask.shape[0] * mask.shape[1]
        best, best_c = 0.0, None
        for c in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            area = cv2.contourArea(c)
            if area < self.min_fraction * total:
                continue
            (_, _), (w, h), _ = cv2.minAreaRect(c)
            hull = cv2.contourArea(cv2.convexHull(c))
            # outline shape uses the convex hull, so glare holes / a folded corner don't break it;
            # area/hull >= 0.6 still rejects scattered clutter that merely spans a rectangle
            if w * h == 0 or hull / (w * h) < self.min_rect or area / max(hull, 1) < 0.6:
                continue  # not sheet-shaped
            if area / total > best:
                best, best_c = area / total, c
        return best, best_c

    def not_a_sheet(self, c, mask, hue):
        """Reasons a large red/pink blob is a zone-marker shape rather than the red A4 sheet.
        The camera can show the pink card almost as red as the sheet, so colour alone is not enough."""
        H, W = mask.shape
        area = cv2.contourArea(c)
        # 1. colour: clearly pink
        if not (hue >= self.red_split or hue <= 10):
            return f'pink colour (median hue {hue})'
        # 2. context: marker cards carry several shapes of the colour; a held-up sheet is one big blob
        for o in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            a = cv2.contourArea(o)
            if a >= 0.004 * H * W and a >= 0.5 * area and not np.array_equal(o, c):
                return 'other shapes of the same colour next to it (marker card)'
        # 3. shape: a sheet has straight sides; a marker circle/triangle does not
        hull = cv2.convexHull(c)
        x, y, w, h = cv2.boundingRect(c)
        on_edge = x <= 1 or y <= 1 or x + w >= W - 1 or y + h >= H - 1
        poly = cv2.approxPolyDP(hull, 0.03 * cv2.arcLength(hull, True), True)
        if len(poly) > 6:
            return 'curved outline (marker circle)'
        if len(poly) == 3 and not on_edge:
            return 'triangle (marker shape)'
        # 4. proportions: an A4 sheet is ~1.4:1; a marker square is ~1:1 (only checkable if fully in view)
        if not on_edge:
            (_, _), (rw, rh), _ = cv2.minAreaRect(c)
            ratio = max(rw, rh) / max(min(rw, rh), 1)
            if ratio < 1.15:
                return f'square proportions {ratio:.2f} (marker square, A4 is ~1.41)'
        return None

    def on_image(self, msg):
        now = time.monotonic()
        if now - self.last_processed < self.period:
            return  # throttle: skip frames to keep CPU/network load low
        self.last_processed = now

        frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        h = int(frame.shape[0] * self.width / frame.shape[1])
        small = cv2.resize(frame, (self.width, h), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(cv2.GaussianBlur(small, (5, 5), 0), cv2.COLOR_BGR2HSV)
        red, green = self.masks(hsv)
        fr, cr = self.sheet_blob(red)
        fg, cg = self.sheet_blob(green)
        hue = None
        if cr is not None:
            inside = cv2.drawContours(np.zeros(red.shape, np.uint8), [cr], -1, 255, -1) & red
            hue = int(np.median(hsv[..., 0][inside > 0]))
            why = self.not_a_sheet(cr, red, hue)
            if why:
                self.get_logger().info(f'large red/pink blob ignored: {why}', throttle_duration_sec=2.0)
                fr, cr = 0.0, None

        seen = 'none'
        if fr > 0 and fr >= fg:
            seen = 'red'
        elif fg > 0:
            seen = 'green'

        # Debounce: require the same reading in N consecutive processed frames
        if seen == self.candidate:
            self.count += 1
        else:
            self.candidate, self.count = seen, 1
        if self.count >= self.frames_required and seen != self.state:
            self.state = seen
            self.get_logger().info(f'STATE -> {seen.upper()} (red sheet {fr:.0%}, green sheet {fg:.0%} of image'
                                   + (f', median hue {hue})' if seen == 'red' else ')'))
            self.publish_state()

        self.get_logger().info(f'red sheet {fr:.0%}  green sheet {fg:.0%}  seen={seen}  state={self.state}'
                               + (f'  (big red/pink blob median hue {hue})' if hue is not None else ''),
                               throttle_duration_sec=2.0)

        dbg = small.copy()
        dbg[red > 0] = (0, 0, 180)
        dbg[green > 0] = (0, 180, 0)
        for c, col in ((cr, (0, 0, 255)), (cg, (0, 255, 0))):
            if c is not None:
                cv2.drawContours(dbg, [cv2.boxPoints(cv2.minAreaRect(c)).astype(np.int32)], -1, col, 2)
        cv2.putText(dbg, f'{self.state}', (3, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        self.dbg_pub.publish(self.bridge.cv2_to_imgmsg(dbg, encoding='bgr8'))
        if self.show:
            cv2.imshow('sheet_detector', cv2.resize(dbg, None, fx=3, fy=3))
            cv2.waitKey(1)

    def publish_state(self):
        self.pub.publish(String(data=self.state))


def main():
    rclpy.init()
    node = SheetDetector()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()


if __name__ == '__main__':
    main()
