#!/usr/bin/env python3
"""ECTE477 - live dashboard: the robot camera as a smooth live feed with labelled overlays.

  Left : live video at the camera's own frame rate, with
         - zone-colour shapes outlined and named (same OpenCV method as zone_inspector)
         - light bulbs boxed by the CNN (YOLO ~/yolo_bulbs.onnx, else BulbNet ~/bulbnet.onnx)
         - a red/green banner while a sheet is detected
  Right: status panel - robot state (from destination_selector), sheet state, zone in view,
         shape counts, bulb count, and the last official verification result.

The video never waits for the analysis: shapes + CNN run in a background thread (~5 Hz) and
their latest result is drawn on every new frame. Display only - stopping/resuming is done by
sheet_detector + destination_selector, and the official result is zone_inspector's 10-frame vote.
Scores shown are relative/confidence values, NOT probabilities.

Keys (click the window first):  q quit   f fullscreen   s save a snapshot to ~/zone_photos
"""
import json
import os
import sys
import threading
import time

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from std_msgs.msg import String

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    from construction_robot import zone_inspector as zi     # installed package
    from construction_robot import bulb_models as bm
    from construction_robot import dashboard_ui as ui
except ImportError:
    import zone_inspector as zi                             # scripts next to this file (~)
    import bulb_models as bm
    import dashboard_ui as ui

WIN = 'ECTE477 - live camera'
class Analyser:
    """zone_inspector's shape analysis, without its ROS node."""
    min_shape, min_solidity, min_paper, min_zone = 0.002, 0.90, 0.50, 0.02
    shapes_in = zi.ZoneInspector.shapes_in
    analyse = zi.ZoneInspector.analyse
    split_touching = zi.ZoneInspector.__dict__['split_touching']
    last_shapes = []


class BulbModel:
    """Loads the bulb detector (YOLO first, else BulbNet); reloads when a new model file appears."""

    def __init__(self, prefer=None):
        self.prefer, self.det, self.status, self.mtime, self.checked = prefer, None, '', 'unset', 0.0

    def refresh(self):
        if time.time() - self.checked < 10.0:
            return self.det
        self.checked = time.time()
        m = bm.model_mtime()
        if m != self.mtime:
            self.mtime = m
            self.det, self.status = bm.load_detector(self.prefer)
        return self.det


class LiveDashboard(Node):
    def __init__(self):
        super().__init__('live_view')
        for n, v in [('image_topic', '/image_raw'), ('analysis_hz', 5.0), ('analysis_width', 320),
                     ('video_width', 1080), ('detector', 'auto'), ('theme', 'light')]:
            self.declare_parameter(n, v)
        p = lambda n: self.get_parameter(n).value
        self.a_period, self.a_width, self.vw = 1.0 / float(p('analysis_hz')), int(p('analysis_width')), int(p('video_width'))
        self.vh, self.pw = self.vw * 3 // 4, 380         # 4:3 video area + side panel
        ui.set_theme(p('theme'))                         # light (default) or dark
        self.bridge, self.an = CvBridge(), Analyser()
        self.cnn = BulbModel(None if p('detector') == 'auto' else p('detector'))
        self.lock = threading.Lock()
        self.frame, self.frame_t, self.frame_times = None, 0.0, []
        self.result = None          # latest analysis (in analysis-image pixels)
        self.sheet, self.robot, self.report, self.objects = 'none', {}, None, None
        self.quit = False
        self.create_subscription(Image, p('image_topic'), self.on_image, qos_profile_sensor_data)
        self.create_subscription(String, '/sheet_state', lambda m: setattr(self, 'sheet', m.data), 10)
        self.create_subscription(String, '/robot_status', lambda m: setattr(self, 'robot', json.loads(m.data)), 10)
        self.create_subscription(String, '/zone_report', lambda m: setattr(self, 'report', json.loads(m.data)), 10)
        self.create_subscription(String, '/object_report', lambda m: setattr(self, 'objects', json.loads(m.data)), 10)
        self.get_logger().info('live dashboard running - keys in the window: q quit, f fullscreen, s snapshot')

    # ------------------------------------------------------------ camera
    def on_image(self, msg):
        frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        now = time.time()
        with self.lock:
            self.frame, self.frame_t = frame, now
            self.frame_times = [t for t in self.frame_times if now - t < 2.0] + [now]

    # ------------------------------------------------------------ background analysis
    def analysis_loop(self):
        while rclpy.ok() and not self.quit:
            t0 = time.time()
            with self.lock:
                frame = None if self.frame is None else self.frame.copy()
            if frame is not None:
                k = self.a_width / frame.shape[1]
                small = cv2.resize(frame, (self.a_width, int(frame.shape[0] * k)), interpolation=cv2.INTER_AREA)
                zone, fractions, counts, _ = self.an.analyse(small)
                shapes = list(self.an.last_shapes) if zone else []
                det, bulbs, ms = self.cnn.refresh(), [], None
                if det is not None:
                    try:
                        t1 = time.time()
                        bulbs = det.infer(frame)            # boxes in full-frame pixels
                        ms = 1000 * (time.time() - t1)
                    except Exception as e:
                        self.cnn.status = f'error: {e}'
                with self.lock:
                    self.result = dict(zone=zone, frac=fractions.get(zone, 0) if zone else 0, counts=counts,
                                       shapes=shapes, bulbs=bulbs, ms=ms, scale=k, t=time.time(),
                                       hz=1.0 / max(time.time() - t0, 1e-3))
            time.sleep(max(0.0, self.a_period - (time.time() - t0)))

    # ------------------------------------------------------------ drawing
    def video_layer(self, frame, res):
        """Letterboxed live video (BGR) with shape outlines and bulb brackets; returns (img, scale, offset)."""
        VW, VH = self.vw, self.vh
        H, W = frame.shape[:2]
        s = min(VW / W, VH / H)
        vw, vh = int(W * s), int(H * s)
        ox, oy = (VW - vw) // 2, (VH - vh) // 2
        img = np.full((VH, VW, 3), ui.bgr(ui.BG), np.uint8)
        img[oy:oy + vh, ox:ox + vw] = cv2.resize(frame, (vw, vh), interpolation=cv2.INTER_LINEAR)
        tags = []
        if res and time.time() - res['t'] < 1.5:
            f = s / res['scale']
            zc = ui.bgr(ui.ZONE_RGB.get(res['zone'], ui.GREEN))
            outlines = []
            for shape, c in res['shapes']:
                c = cv2.approxPolyDP(c, 0.8, True)
                cc = (c.astype(np.float32) * f + (ox, oy)).astype(np.int32)
                outlines.append(cc)
                top = cc.reshape(-1, 2)[cc.reshape(-1, 2)[:, 1].argmin()]
                tags.append(('shape', shape.capitalize(), int(top[0]), int(top[1]) - 30))
            if outlines:                                     # soft tinted fill + crisp thin outline
                tint = img.copy()
                cv2.drawContours(tint, outlines, -1, zc, -1, cv2.LINE_AA)
                img = cv2.addWeighted(tint, 0.22, img, 0.78, 0)
                cv2.drawContours(img, outlines, -1, zc, 2, cv2.LINE_AA)
            for x1, y1, x2, y2, sc in res['bulbs']:
                a = (int(x1 * s) + ox, int(y1 * s) + oy)
                b = (int(x2 * s) + ox, int(y2 * s) + oy)
                ui.corner_box(img, a, b, ui.bgr(ui.BULB))
                tags.append(('bulb', f'Bulb  {sc:.2f}', a[0], a[1] - 30))
        if self.sheet in ('red', 'green'):
            col = ui.bgr(ui.RED if self.sheet == 'red' else ui.GREEN)
            cv2.rectangle(img, (ox + 2, oy + 2), (ox + vw - 3, oy + vh - 3), col, 4, cv2.LINE_AA)
        if ui.HUD_BG == (0, 0, 0):
            ui.vignette_top(img)
        return img, tags

    def draw_hud(self, cv, tags, fps, stale, has_frame):
        VW, VH = self.vw, self.vh
        for kind, s, x, y in tags:
            if kind == 'shape':
                zc = ui.ZONE_RGB.get(self.result['zone'] if self.result else '', ui.GREEN)
                cv.pill(x, max(8, y), s, 13, 'semibold', ui.HUD_FG, ui.HUD_BG, ui.HUD_ALPHA, dot=zc, anchor='c')
            else:
                cv.pill(max(4, x), max(8, y), s, 13, 'semibold', (20, 14, 4), ui.BULB, 235)
        # LIVE pill (pulsing dot) + fps, top-left
        if has_frame and not stale:
            k = 0.55 + 0.45 * (0.5 + 0.5 * np.sin(time.time() * 4))          # pulsing record dot
            dot = tuple(int(c * k) for c in ui.RED)
            cv.pill(20, 18, f'LIVE   {fps:.0f} fps', 13, 'semibold', ui.HUD_FG, ui.HUD_BG, ui.HUD_ALPHA, padx=12, dot=dot)
        # target, top-right
        tgt = self.robot.get('target')
        if tgt:
            cv.pill(VW - 20, 18, f'Target   {tgt}', 13, 'medium', ui.HUD_FG, ui.HUD_BG, ui.HUD_ALPHA, padx=12, anchor='r')
        # sheet banner
        if self.sheet in ('red', 'green'):
            msg = 'RED SHEET  —  HOLDING POSITION' if self.sheet == 'red' else 'GREEN SHEET  —  CLEAR TO GO'
            cv.pill(VW // 2, 64, msg, 20, 'bold', (255, 255, 255), ui.RED if self.sheet == 'red' else ui.GREEN,
                    235, padx=22, h=46, anchor='c')
        if not has_frame:
            cv.text((VW // 2, VH // 2 - 14), 'Waiting for camera', 24, 'semibold', ui.TEXT, 'mm')
            cv.text((VW // 2, VH // 2 + 20), '/image_raw  ·  start  ros2 run v4l2_camera v4l2_camera_node  on the Pi',
                    13, 'regular', ui.MUTED, 'mm')
        elif stale:
            cv.pill(VW // 2, 18, 'Camera stream lost  ·  showing last frame', 14, 'semibold', (255, 255, 255),
                    ui.RED, 230, anchor='c')

    def draw_panel(self, cv, res, fps):
        X0, PW, P = self.vw, self.pw, 20
        x, r = X0 + P, X0 + PW - P
        cv.rrect((X0, 0, X0 + PW, self.vh), r=0, fill=ui.PANEL)
        cv.line([(X0, 0), (X0, self.vh)], ui.LINE)
        y = 22
        cv.text((x, y), 'Construction Robot', 20, 'semibold', ui.TEXT)
        cv.text((x, y + 28), 'ECTE477  ·  TurtleBot3 Burger', 12, 'regular', ui.MUTED)
        cv.text((r, y + 4), time.strftime('%H:%M:%S'), 13, 'medium', ui.MUTED, 'ra')
        y += 66

        def card(h, title=None):
            nonlocal y
            cv.rrect((x, y, r, y + h), 14, ui.CARD, outline=ui.LINE, oalpha=255)
            top = y
            if title:
                cv.text((x + 16, y + 14), title, 10, 'semibold', ui.FAINT)
            y += h + 12
            return top

        # ---- mission
        t = card(112, 'M I S S I O N')
        st = self.robot.get('state')
        col = {'DRIVING': ui.BLUE, 'RESUMING': ui.GREEN, 'STOPPED (RED)': ui.RED, 'ARRIVED': ui.GREEN,
               'ALIGNING': ui.BLUE, 'INSPECTING': ui.AMBER, 'SEARCHING': ui.AMBER, 'DONE': ui.GREEN,
               'FAILED': ui.RED, 'WAITING FOR ZONE': ui.MUTED}.get(st, ui.FAINT)
        title = (st or 'Selector offline').title().replace('(Red)', '· red sheet')
        cv.dot((x + 22, t + 52), 6, col)
        cv.text((x + 38, t + 52), title, 21, 'semibold', ui.TEXT, 'lm')
        sub = self.robot.get('target') or ('choose a zone in the selector' if st else 'start destination_selector.py')
        if self.robot.get('detail'):
            sub += f"  ·  {self.robot['detail']}"
        cv.text((x + 16, t + 84), sub, 13, 'regular', ui.MUTED, 'lm')
        if self.robot.get('distance') is not None and st in ('DRIVING', 'RESUMING'):
            cv.text((r - 16, t + 50), f"{self.robot['distance']:.2f} m", 20, 'semibold', ui.TEXT, 'rm')
            cv.text((r - 16, t + 74), 'remaining', 11, 'regular', ui.FAINT, 'rm')

        # ---- safety sheet
        t = card(60)
        cv.text((x + 16, t + 30), 'Safety sheet', 14, 'medium', ui.TEXT, 'lm')
        sh = {'red': ('Red  ·  holding', ui.RED), 'green': ('Green  ·  go', ui.GREEN)}.get(self.sheet, ('Clear', None))
        if sh[1]:
            cv.pill(r - 16, t + 16, sh[0], 13, 'semibold', (255, 255, 255), sh[1], 235, anchor='r', h=28)
        else:
            cv.pill(r - 16, t + 16, sh[0], 13, 'medium', ui.MUTED, ui.LINE, 255, anchor='r', h=28)

        # ---- zone in view
        t = card(132, 'Z O N E   I N   V I E W')
        if res and res['zone']:
            z = res['zone']
            cv.rrect((x + 16, t + 38, x + 52, t + 74), 9, ui.ZONE_RGB[z])
            cv.text((x + 64, t + 46), ui.ZONE_NAME[z], 18, 'semibold', ui.TEXT, 'lm')
            cv.text((x + 64, t + 68), f'{z.capitalize()} marker  ·  {res["frac"]:.0%} of view', 12, 'regular', ui.MUTED, 'lm')
            cv.line([(x + 16, t + 90), (r - 16, t + 90)], ui.LINE)
            cx = x + 16
            items = sorted(res['counts'].items())
            if not items:
                cv.text((cx, t + 111), 'no complete shapes in view', 13, 'regular', ui.MUTED, 'lm')
            for k, n in items:
                cv.shape_icon(k, (cx + 7, t + 111), 7, ui.ZONE_RGB[z])
                cv.text((cx + 22, t + 111), str(n), 16, 'semibold', ui.TEXT, 'lm')
                lab = k + ('s' if n != 1 else '')
                cv.text((cx + 22 + ui.tw(str(n), 16, 'semibold') + 5, t + 112), lab, 13, 'regular', ui.MUTED, 'lm')
                cx += 22 + ui.tw(str(n), 16, 'semibold') + 5 + ui.tw(lab, 13) + 18
        else:
            cv.text((x + 16, t + 64), 'No zone marker in view', 16, 'medium', ui.MUTED, 'lm')
            cv.text((x + 16, t + 90), 'yellow · pink · blue  (shapes of the zone colour only)', 12, 'regular', ui.FAINT, 'lm')

        # ---- light bulbs
        t = card(104, 'L I G H T   B U L B S   ·   C N N')
        det = self.cnn.det
        if det is not None and res:
            n = len(res['bulbs'])
            cv.text((x + 16, t + 66), str(n), 40, 'bold', ui.BULB_TXT, 'lm')
            cv.text((x + 26 + ui.tw(str(n), 40, 'bold'), t + 72), 'detected in view', 13, 'regular', ui.MUTED, 'lm')
            ms = f'  ·  {res["ms"]:.0f} ms' if res.get('ms') else ''
            cv.pill(r - 16, t + 10, f'{det.kind}{ms}', 11, 'semibold', ui.TEXT, ui.LINE, 255, anchor='r', h=22)
        else:
            cv.text((x + 16, t + 56), 'Model not loaded', 16, 'medium', ui.MUTED, 'lm')
            cv.text((x + 16, t + 80), 'copy yolo_bulbs.onnx + .json to /home/uowd', 12, 'regular', ui.FAINT, 'lm')

        # ---- last verification
        t = card(168, 'L A S T   V E R I F I C A T I O N')
        rp = self.report
        if rp:
            ok = rp.get('verification') == 'MATCH'
            c, ct = (ui.GREEN, ui.GREEN_TXT) if ok else (ui.RED, ui.RED_TXT)
            cv.pill(r - 16, t + 10, rp.get('verification', '?'), 12, 'bold', ct, c, 40, anchor='r', h=24)
            rows = [('Requested', rp.get('requested_zone', '-')), ('Detected', rp.get('detected_zone', '-')),
                    ('Shapes', ', '.join(f'{n} {k}' for k, n in rp.get('shape_counts', {}).items()) or 'none')]
            o = self.objects
            rows.append(('Bulbs', str(o['count']) if o and o.get('count') is not None else '—'))
            for i, (k, v) in enumerate(rows):
                yy = t + 50 + i * 24
                cv.text((x + 16, yy), k, 13, 'regular', ui.MUTED, 'lm')
                cv.text((r - 16, yy), v, 13, 'medium', ui.TEXT, 'rm')
            cv.text((x + 16, t + 150), f"Agreement {rp.get('frame_agreement')} frames  ·  not a probability",
                    11, 'regular', ui.FAINT, 'lm')
        else:
            cv.text((x + 16, t + 60), 'No verification yet', 16, 'medium', ui.MUTED, 'lm')
            cv.text((x + 16, t + 86), 'runs automatically when the robot arrives', 12, 'regular', ui.FAINT, 'lm')

        # ---- footer
        vis = f'  ·  vision {res["hz"]:.0f} Hz' if res else ''
        cv.text((x, self.vh - 22), f'camera {fps:.0f} fps{vis}', 11, 'regular', ui.FAINT, 'lm')

    def render(self):
        with self.lock:
            frame = None if self.frame is None else self.frame.copy()
            res, ft = self.result, self.frame_t
            fps = (len(self.frame_times) - 1) / max(self.frame_times[-1] - self.frame_times[0], 1e-3) \
                if len(self.frame_times) > 1 else 0.0
        stale = frame is not None and time.time() - ft > 2.0
        if frame is None:
            video, tags = np.full((self.vh, self.vw, 3), ui.bgr(ui.BG), np.uint8), []
        else:
            video, tags = self.video_layer(frame, res)
        canvas = np.hstack([video, np.zeros((self.vh, self.pw, 3), np.uint8)])
        cv = ui.Canvas(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
        self.draw_panel(cv, res, fps)
        self.draw_hud(cv, tags, fps, stale, frame is not None)
        return cv2.cvtColor(cv.finish(), cv2.COLOR_RGB2BGR)

    # ------------------------------------------------------------ main loop (GUI thread)
    def run(self):
        self.quit, full = False, False
        threading.Thread(target=rclpy.spin, args=(self,), daemon=True).start()
        threading.Thread(target=self.analysis_loop, daemon=True).start()
        cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WIN, self.vw + self.pw, self.vh)
        while rclpy.ok():
            img = self.render()
            cv2.imshow(WIN, img)
            key = cv2.waitKey(30) & 0xFF                 # ~30 fps display refresh
            if key == ord('q'):
                break
            if key == ord('f'):
                full = not full
                cv2.setWindowProperty(WIN, cv2.WND_PROP_FULLSCREEN,
                                      cv2.WINDOW_FULLSCREEN if full else cv2.WINDOW_NORMAL)
            if key == ord('s'):
                d = os.path.expanduser('~/zone_photos')
                os.makedirs(d, exist_ok=True)
                path = os.path.join(d, time.strftime('%Y%m%d_%H%M%S') + '_live.png')
                cv2.imwrite(path, img)
                self.get_logger().info(f'snapshot saved: {path}')
        self.quit = True


def main():
    if not ui.HAVE_PIL:
        sys.exit('live_view needs Pillow for its fonts:  sudo apt install python3-pil   (or  pip3 install pillow)')
    rclpy.init()
    node = LiveDashboard()
    try:
        node.run()
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
