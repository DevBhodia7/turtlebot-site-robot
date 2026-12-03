#!/usr/bin/env python3
"""ECTE477 zone inspector (OpenCV only - no CNN, as the brief requires for zone recognition).

On /inspect_request (std_msgs/String = requested zone colour) it waits for the robot to
settle, samples N fresh frames (~5 fps), and for each frame:
  1. identifies the zone from the marker colour with the largest image share
     (yellow = Material Storage, pink = Mechanical, blue = Electrical);
  2. counts shapes ONLY in that zone's colour (contours + polygon approximation).
Frames are combined (majority vote for the zone, most frequent count per shape) and a
JSON report is published on /zone_report.

The agreement score is "frames agreeing / frames analysed" - NOT a probability.
HSV ranges were measured from the lab camera images (OpenCV hue 0-179).
"""
import json
import os
import time
from collections import Counter

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from std_msgs.msg import String

ZONES = {
    'yellow': ('Material Storage Zone', [((20, 100, 100), (35, 255, 255))]),
    'pink':   ('Mechanical Zone',       [((160, 90, 80), (179, 255, 255))]),
    'blue':   ('Electrical Zone',       [((95, 90, 35), (130, 255, 255))]),
}


def colour_mask(hsv, ranges):
    m = np.zeros(hsv.shape[:2], np.uint8)
    for lo, hi in ranges:
        m |= cv2.inRange(hsv, lo, hi)
    k = np.ones((3, 3), np.uint8)
    return cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_OPEN, k), cv2.MORPH_CLOSE, k)


def classify(c):
    """Marker shapes are triangles, squares/rectangles and circles."""
    peri = cv2.arcLength(c, True)
    approx = cv2.approxPolyDP(c, 0.04 * peri, True)
    v = len(approx)
    circularity = 4 * np.pi * cv2.contourArea(c) / (peri * peri) if peri else 0
    if v == 3:
        return 'triangle'
    if v == 4:
        (_, _), (w, h), _ = cv2.minAreaRect(c)          # rotation-independent side lengths
        ratio = max(w, h) / max(min(w, h), 1e-6)
        return 'square' if ratio <= 1.25 else 'rectangle'
    return 'circle' if circularity > 0.7 else 'other'


def circle_from_arc(c, outline_ref, H, W, min_visible=0.35):
    """A circle partly outside the image (or partly covered by a picture) is still recognisable
    from its visible arc: fit a circle to the outline points that lie on the convex hull and not
    on the image border. Returns True if those points form a clean circular arc."""
    hull = cv2.convexHull(c)
    filled = cv2.drawContours(np.zeros((H, W), np.uint8), [c], -1, 255, -1)
    dense = cv2.findContours(filled, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]   # every outline pixel
    pts = (max(dense, key=len) if dense else c).reshape(-1, 2).astype(np.float64)
    keep = [(x, y) for x, y in pts
            if x > 2 and y > 2 and x < W - 3 and y < H - 3
            and abs(cv2.pointPolygonTest(hull, (float(x), float(y)), True)) < 2.0]
    if len(keep) < 15:
        return False
    a = np.array(keep)

    def fit(q):
        A = np.c_[2 * q, np.ones(len(q))]
        (cx, cy, k), *_ = np.linalg.lstsq(A, (q ** 2).sum(1), rcond=None)
        r = np.sqrt(max(k + cx * cx + cy * cy, 0))
        return cx, cy, r, np.abs(np.hypot(q[:, 0] - cx, q[:, 1] - cy) - r)

    cx, cy, r, d = fit(a)
    a = a[d <= np.percentile(d, 85)]          # drop the worst 15 % (picture edges, glare) and refit
    cx, cy, r, d = fit(a)
    if r < 5:
        return False
    resid = np.sqrt(np.mean(d ** 2)) / r       # cut circle ~0.01-0.03, cut square ~0.09, triangle ~0.2
    ang = np.sort(np.arctan2(a[:, 1] - cy, a[:, 0] - cx))
    span = 2 * np.pi - np.max(np.diff(np.r_[ang, ang[0] + 2 * np.pi]))   # angle covered by the arc
    visible = cv2.contourArea(hull) / (np.pi * r * r)
    return resid < 0.06 and span > np.radians(100) and visible > min_visible


class ZoneInspector(Node):
    def __init__(self):
        super().__init__('zone_inspector')
        for n, v in [('image_topic', '/image_raw'), ('settle_s', 1.5), ('frames', 10),
                     ('min_zone_fraction', 0.005), ('min_shape_fraction', 0.002),
                     ('sample_period_s', 0.2), ('photo_dir', '~/zone_photos'),
                     ('min_solidity', 0.90), ('min_paper_ring', 0.50)]:
            self.declare_parameter(n, v)
        p = lambda n: self.get_parameter(n).value
        self.settle_s = float(p('settle_s'))
        self.n_frames = int(p('frames'))
        self.min_zone = float(p('min_zone_fraction'))
        self.min_shape = float(p('min_shape_fraction'))
        self.sample_period = float(p('sample_period_s'))
        self.min_solidity = float(p('min_solidity'))      # marker shapes are solid & convex
        self.min_paper = float(p('min_paper_ring'))        # ...and printed on white paper
        self.photo_dir = os.path.expanduser(p('photo_dir'))
        os.makedirs(self.photo_dir, exist_ok=True)
        self.last_sample = 0.0
        self.bridge = CvBridge()
        self.request = None
        self.collect_after = 0.0
        self.results = []
        self.create_subscription(Image, p('image_topic'), self.on_image, qos_profile_sensor_data)
        self.create_subscription(String, '/inspect_request', self.on_request, 10)
        self.report_pub = self.create_publisher(String, '/zone_report', 10)
        self.dbg_pub = self.create_publisher(Image, '/zone_inspector/debug', 1)
        self.get_logger().info('zone_inspector ready - waiting for /inspect_request')

    def on_request(self, msg):
        self.request = msg.data.strip().lower()
        self.results = []
        self.collect_after = time.time() + self.settle_s
        self.get_logger().info(f'Inspection requested for "{self.request}" - settling {self.settle_s}s')

    @staticmethod
    def split_touching(c, H, W):
        blob = np.zeros((H, W), np.uint8)
        cv2.drawContours(blob, [c], -1, 255, -1)
        dist = cv2.distanceTransform(blob, cv2.DIST_L2, 5)
        cores = (dist > 0.55 * dist.max()).astype(np.uint8)
        n, markers = cv2.connectedComponents(cores)
        if n <= 2:                                   # only one centre -> it really is one (odd) blob
            return [c]
        markers = markers + 1
        markers[(blob > 0) & (cores == 0)] = 0       # unknown region, to be assigned by watershed
        ws = cv2.watershed(cv2.cvtColor(blob, cv2.COLOR_GRAY2BGR), markers.astype(np.int32))
        parts = []
        for label in range(2, n + 1):
            region = ((ws == label) & (blob > 0)).astype(np.uint8) * 255
            cs = cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
            if cs:
                parts.append(max(cs, key=cv2.contourArea))
        return parts

    def shapes_in(self, mask, card, H, W):
        """Printed marker shapes in one colour mask -> list of (shape name, contour)."""
        total = H * W
        k_out, k_in = np.ones((9, 9), np.uint8), np.ones((3, 3), np.uint8)
        found = []
        # separate shapes that touch/overlap (e.g. two squares meeting at a corner): blobs that are not
        # convex are split with a distance-transform + watershed, one region per shape centre
        contours = []
        for c in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            if cv2.contourArea(c) < self.min_shape * total:
                continue
            if cv2.contourArea(c) / max(cv2.contourArea(cv2.convexHull(c)), 1) >= self.min_solidity:
                contours.append((c, c))
                continue
            parts = self.split_touching(c, H, W)
            if len(parts) == 1 and cv2.contourArea(c) / max(cv2.contourArea(cv2.convexHull(c)), 1) >= 0.6:
                # ONE shape with a notch: a picture (e.g. a light bulb) printed over it -> use its outline
                contours.append((cv2.convexHull(c), c))   # (outline used, original blob for arc fitting)
                continue
            contours.extend((q, q) for q in parts)
        for c, orig in contours:
            area = cv2.contourArea(c)
            if area < self.min_shape * total:
                continue
            pts = cv2.approxPolyDP(c, 0.5, True).reshape(-1, 2)
            dense = cv2.findContours(cv2.drawContours(np.zeros((H, W), np.uint8), [c], -1, 255, 1),
                                     cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
            outline = max(dense, key=len).reshape(-1, 2) if dense else pts
            on_edge = np.mean((outline[:, 0] <= 1) | (outline[:, 1] <= 1) |
                              (outline[:, 0] >= W - 2) | (outline[:, 1] >= H - 2))
            cut_circle = False
            if on_edge > 0.12:
                # a real part of the shape is outside the image: only a circle can still be recognised
                # (from its arc); a cut polygon is unreliable and skipped
                if not circle_from_arc(orig, None, H, W):
                    continue
                cut_circle = True
            if area / max(cv2.contourArea(cv2.convexHull(c)), 1) < self.min_solidity:
                continue  # irregular blob (background object), not a printed shape
            blob = np.zeros((H, W), np.uint8)
            cv2.drawContours(blob, [c], -1, 255, -1)
            ring = cv2.dilate(blob, k_out) & ~cv2.dilate(blob, k_in)
            if cv2.countNonZero(ring & card) / max(cv2.countNonZero(ring), 1) < self.min_paper:
                continue  # not printed on the marker card (e.g. dark object behind the arena)
            if orig is not c and not (cut_circle or circle_from_arc(orig, None, H, W, min_visible=0.6)):
                continue  # notched blob that is not a circle under a picture -> don't guess a polygon
            shape = 'circle' if (cut_circle or orig is not c) else classify(c)
            if shape == 'other' and circle_from_arc(orig, None, H, W, min_visible=0.6):
                shape = 'circle'   # circle whose outline is dented by a picture on top of it
            if shape != 'other':
                found.append((shape, c))
        return found

    def analyse(self, frame):
        hsv = cv2.cvtColor(cv2.GaussianBlur(frame, (5, 5), 0), cv2.COLOR_BGR2HSV)
        H, W = hsv.shape[:2]
        total = H * W
        masks = {c: colour_mask(hsv, r) for c, (_, r) in ZONES.items()}
        fractions = {c: cv2.countNonZero(m) / total for c, m in masks.items()}
        zone = max(fractions, key=fractions.get)
        self.last_shapes = []
        if fractions[zone] < self.min_zone:
            return None, fractions, {}, frame
        # the marker card = white paper plus the coloured shapes printed on it
        paper = cv2.inRange(hsv, (0, 0, 140), (179, 70, 255))
        card = paper.copy()
        for m in masks.values():
            card |= m
        dbg = frame.copy()
        counts = Counter()
        self.last_shapes = self.shapes_in(masks[zone], card, H, W)   # ONLY the zone's colour (Req. 13)
        for shape, c in self.last_shapes:
            counts[shape] += 1
            x, y, w, h = cv2.boundingRect(c)
            cv2.drawContours(dbg, [c], -1, (0, 255, 0), 2)
            org = (x, max(12, y - 4))
            cv2.putText(dbg, shape, org, cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)   # outline
            cv2.putText(dbg, shape, org, cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        return zone, fractions, dict(counts), dbg

    def on_image(self, msg):
        now = time.time()
        if self.request is None or now < self.collect_after or now - self.last_sample < self.sample_period:
            return
        self.last_sample = now
        frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        zone, fractions, counts, dbg = self.analyse(frame)
        self.results.append((zone, counts, frame, dbg))
        self.dbg_pub.publish(self.bridge.cv2_to_imgmsg(dbg, encoding='bgr8'))
        self.get_logger().info(
            f'frame {len(self.results)}/{self.n_frames}: zone={zone} counts={counts} '
            + ' '.join(f'{c}={f:.3f}' for c, f in fractions.items()))
        if len(self.results) >= self.n_frames:
            self.finish()

    def finish(self):
        requested = self.request
        self.request = None
        votes = Counter(z for z, *_ in self.results if z)
        counts, best = {}, None
        if votes:
            detected, agree = votes.most_common(1)[0]
            # most frequent COMPLETE reading (all shape counts together) among frames of that zone,
            # ties -> more shapes; keeps the total consistent with what one frame actually saw
            readings = Counter(tuple(sorted(c.items())) for z, c, *_ in self.results if z == detected)
            reading, count_agree = max(readings.items(), key=lambda kv: (kv[1], sum(n for _, n in kv[0])))
            counts = dict(reading)
            best = next(r for r in self.results if r[0] == detected and tuple(sorted(r[1].items())) == reading)
        else:
            detected, agree, count_agree = None, 0, 0
        report = {
            'requested_zone': ZONES.get(requested, (requested,))[0],
            'detected_zone': ZONES[detected][0] if detected else 'none detected',
            'detected_colour': detected,
            'shape_counts': counts,
            'total_shapes': sum(counts.values()),
            'frame_agreement': f'{agree}/{len(self.results)}',
            'count_agreement': f'{count_agree}/{len(self.results)}',
            'verification': 'MATCH' if detected == requested else 'MISMATCH',
        }
        # photo of the zone: the raw camera frame + the labelled frame the final count came from
        raw, labelled = (best[2], best[3]) if best else (self.results[-1][2], self.results[-1][3])
        stamp = time.strftime('%Y%m%d_%H%M%S')
        base = os.path.join(self.photo_dir, f'{stamp}_{requested}')
        cv2.imwrite(base + '_raw.png', raw)
        cv2.imwrite(base + '_shapes.png', labelled)
        report['photo_raw'], report['photo_shapes'] = base + '_raw.png', base + '_shapes.png'
        self.report_pub.publish(String(data=json.dumps(report)))
        self.get_logger().info('REPORT ' + json.dumps(report))


def main():
    rclpy.init()
    node = ZoneInspector()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()


if __name__ == '__main__':
    main()
