#!/usr/bin/env python3
"""ECTE477 - bulb_counter: identifies and counts light bulbs with a CNN.

Two ONNX models are supported (picked automatically from the model's output names):
  * BulbNet  - custom CenterNet-style CNN designed and trained FROM SCRATCH in
               ECTE477_BulbNet_Colab.ipynb (bulbnet.onnx, outputs hm/wh/off)   <- default (bonus 17b)
  * YOLOv8   - COCO-pretrained YOLOv8 fine-tuned on bulbs, used as a baseline
               (bulb_yolov8n.onnx, outputs p3/p4/p5)
Both run with OpenCV's DNN module only (no PyTorch on the lab PC).

Triggered by the same /inspect_request as zone_inspector: settles, analyses N fresh
frames, and publishes /object_report (JSON): object, count (most frequent per-frame
count), frame agreement, per-frame counts and the mean CNN score.
Scores are network outputs (heat-map peak / class score), NOT calibrated probabilities.

Parameters (ros2 run ... --ros-args -p name:=value):
  model        ~/bulbnet.onnx  ONNX file (~/bulb_yolov8n.onnx for the YOLO baseline)
  config       ''              JSON next to the model (auto: same name, .json)
  score_thr    -1              <0 -> value from the JSON (chosen on validation data in Colab)
  tiles        ''              '' -> value from the JSON. Zoomed passes per frame:
                               1 = whole frame, 2 = also 2x2 overlapping tiles, 3 = also 3x3 ...
                               Helps small/far bulbs; costs 1 + 4 + 9 ... forward passes.
  max_box_frac 0.5             drop boxes covering more than this fraction of the analysed
                               image (a whole poster boxed as one "bulb")
  settle_s 1.5, frames 10, sample_period_s 0.25 (4 fps), image_topic /image_raw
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


# ------------------------------------------------- marker-colour filter ---
def marker_fraction(frame, box):
    """Share of the box centre that is zone-marker PINK/RED or BLUE ink. Real bulbs are white/grey/
    clear glass; the solid marker circles on the pink/blue cards are not bulbs. (Yellow is NOT
    filtered: the real bulbs in the arena are printed on the yellow card.)"""
    H, W = frame.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in box[:4]]
    w, h = x2 - x1, y2 - y1
    x1, x2 = max(0, x1 + w // 5), min(W, x2 - w // 5)           # inner 60 % of the box
    y1, y2 = max(0, y1 + h // 5), min(H, y2 - h // 5)
    if x2 <= x1 or y2 <= y1:
        return 0.0
    hsv = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2HSV)
    pink = cv2.inRange(hsv, (150, 90, 70), (179, 255, 255)) | cv2.inRange(hsv, (0, 90, 70), (8, 255, 255))
    blue = cv2.inRange(hsv, (95, 90, 35), (130, 255, 255))
    return float(cv2.countNonZero(pink | blue)) / pink.size


def drop_marker_boxes(frame, dets, max_frac=0.35):
    return [d for d in dets if marker_fraction(frame, d) <= max_frac]


# ----------------------------------------------------------------- common ---
def letterbox(img, size):
    h, w = img.shape[:2]
    s = size / max(h, w)
    nh, nw = max(1, int(round(h * s))), max(1, int(round(w * s)))
    out = np.full((size, size, 3), 114, np.uint8)
    px, py = (size - nw) // 2, (size - nh) // 2
    out[py:py + nh, px:px + nw] = cv2.resize(img, (nw, nh),
                                             interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    return out, s, (px, py)


def nms(boxes, scores, thr, iou):
    if len(boxes) == 0:
        return []
    keep = cv2.dnn.NMSBoxes([[float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])] for b in boxes],
                            [float(s) for s in scores], float(thr), float(iou))
    return sorted(np.array(keep).flatten().tolist(), key=lambda i: -scores[i]) if len(keep) else []


def drop_contained(boxes, order, frac=0.7):
    """Keep a box only if it is not mostly inside an already kept (higher-score) box.
    Stops e.g. a pendant's lamp holder + its bulb being counted twice."""
    out = []
    for i in order:
        x1, y1, x2, y2 = boxes[i][:4]
        a = max(1e-6, (x2 - x1) * (y2 - y1))
        dup = False
        for j in out:
            X1, Y1, X2, Y2 = boxes[j][:4]
            inter = max(0, min(x2, X2) - max(x1, X1)) * max(0, min(y2, Y2) - max(y1, Y1))
            if inter / min(a, max(1e-6, (X2 - X1) * (Y2 - Y1))) > frac:
                dup = True
                break
        if not dup:
            out.append(i)
    return out


# --------------------------------------------------------- single passes ---
class BulbNet:
    """Custom CNN from ECTE477_BulbNet_Colab.ipynb: heat-map (one peak per bulb) + size + offset."""
    name = 'custom CNN (BulbNet, trained from scratch)'

    def __init__(self, net, cfg):
        self.net = net
        self.size, self.stride = int(cfg.get('input', 320)), int(cfg.get('stride', 4))
        self.mean = np.array(cfg.get('mean', [0.485, 0.456, 0.406]), np.float32)
        self.std = np.array(cfg.get('std', [0.229, 0.224, 0.225]), np.float32)

    def __call__(self, img, thr):
        lb, s, (px, py) = letterbox(img, self.size)
        x = (cv2.cvtColor(lb, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0 - self.mean) / self.std
        self.net.setInput(x.transpose(2, 0, 1)[None].copy())
        hm, wh, off = self.net.forward(['hm', 'wh', 'off'])
        h = hm[0, 0].astype(np.float32)
        peaks = (h == cv2.dilate(h, np.ones((3, 3), np.uint8))) & (h >= thr)
        ys, xs = np.nonzero(peaks)
        order = np.argsort(-h[ys, xs])[:64]
        boxes, scores = [], []
        for y, x in zip(ys[order], xs[order]):
            cx, cy = (x + off[0, 0, y, x]) * self.stride, (y + off[0, 1, y, x]) * self.stride
            bw, bh = wh[0, 0, y, x] * self.stride, wh[0, 1, y, x] * self.stride
            boxes.append([(cx - bw / 2 - px) / s, (cy - bh / 2 - py) / s,
                          (cx + bw / 2 - px) / s, (cy + bh / 2 - py) / s])
            scores.append(float(h[y, x]))
        return boxes, scores


class YoloV8:
    """YOLOv8 ONNX made by tools/pt2onnx.py: p3/p4/p5 = (1, 64 + nc, H, W)
    (64 raw DFL box logits + sigmoid class scores). Input RGB 0..1, letterboxed."""
    name = 'pre-trained YOLOv8 (COCO) fine-tuned on bulbs'

    def __init__(self, net, cfg):
        self.net, self.size = net, int(cfg.get('input', 640))
        self.strides = cfg.get('strides', [8, 16, 32])

    def __call__(self, img, thr):
        lb, s, (px, py) = letterbox(img, self.size)
        x = (cv2.cvtColor(lb, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0).transpose(2, 0, 1)[None].copy()
        self.net.setInput(x)
        boxes, scores = [], []
        for p, st in zip(self.net.forward(['p3', 'p4', 'p5']), self.strides):
            sc = p[0, 64:].max(0)
            ys, xs = np.nonzero(sc >= thr)
            if len(xs) == 0:
                continue
            d = p[0, :64, ys, xs].reshape(-1, 4, 16)
            d = np.exp(d - d.max(-1, keepdims=True))
            d = (d / d.sum(-1, keepdims=True) * np.arange(16)).sum(-1)
            cx, cy = xs + 0.5, ys + 0.5
            b = np.stack([cx - d[:, 0], cy - d[:, 1], cx + d[:, 2], cy + d[:, 3]], 1) * st
            b[:, [0, 2]] = (b[:, [0, 2]] - px) / s
            b[:, [1, 3]] = (b[:, [1, 3]] - py) / s
            boxes += b.tolist()
            scores += sc[ys, xs].tolist()
        return boxes, scores


# -------------------------------------------------- full detector (tiles) ---
class Detector:
    """Runs a single-pass model on the whole frame and on zoomed, overlapping tiles,
    then merges: NMS, drops 'whole poster' boxes and boxes cut by inner tile edges,
    and boxes lying inside another box. Returns [(x1, y1, x2, y2, score), ...]."""

    def __init__(self, model, thr, tiles, max_frac, iou=0.45):
        self.model, self.thr, self.tiles, self.max_frac, self.iou = model, thr, tiles, max_frac, iou
        self.name = model.name

    def __call__(self, frame):
        H, W = frame.shape[:2]
        allb, alls = [], []
        for n in self.tiles:
            ov = 0.25
            th, tw = H / (n - (n - 1) * ov), W / (n - (n - 1) * ov)
            for i in range(n):
                for j in range(n):
                    y0, x0 = int(i * th * (1 - ov)), int(j * tw * (1 - ov))
                    y1, x1 = int(min(H, y0 + th)), int(min(W, x0 + tw))
                    b, s = self.model(frame[y0:y1, x0:x1], self.thr)
                    for k in nms(b, s, self.thr, self.iou):
                        a, bb, c, d = b[k]
                        if (c - a) * (d - bb) > self.max_frac * (x1 - x0) * (y1 - y0):
                            continue  # whole poster / whole tile boxed as one "bulb"
                        m = 3         # cut by an inner tile edge -> found whole in another pass
                        if n > 1 and ((a < m and x0 > 0) or (bb < m and y0 > 0) or
                                      (c > x1 - x0 - m and x1 < W) or (d > y1 - y0 - m and y1 < H)):
                            continue
                        allb.append([a + x0, bb + y0, c + x0, d + y0])
                        alls.append(float(s[k]))
        keep = drop_contained(allb, nms(allb, alls, self.thr, self.iou))
        return [(*allb[i], alls[i]) for i in keep]


def _model_path(name):
    """~/name when the file was copied to the home folder, otherwise the copy installed
    with the construction_robot package (share/construction_robot/models)."""
    home = os.path.join('~', name)
    if os.path.exists(os.path.expanduser(home)):
        return home
    try:
        from ament_index_python.packages import get_package_share_directory
        p = os.path.join(get_package_share_directory('construction_robot'), 'models', name)
        if os.path.exists(p):
            return p
    except Exception:
        pass
    return home


def load_detector(model_path, cfg_path='', thr_param=-1.0, tiles=(), max_frac=0.5, log=print):
    model_path = os.path.expanduser(model_path)
    cfg_path = os.path.expanduser(cfg_path) if cfg_path else os.path.splitext(model_path)[0] + '.json'
    cfg = json.load(open(cfg_path)) if os.path.exists(cfg_path) else {}
    net = cv2.dnn.readNetFromONNX(model_path)
    outs = set(net.getUnconnectedOutLayersNames())
    is_yolo = cfg.get('arch') == 'yolov8' or any(o.startswith('p3') for o in outs)
    model = YoloV8(net, cfg) if is_yolo else BulbNet(net, cfg)
    thr = float(thr_param) if thr_param > 0 else float(cfg.get('score_thr', 0.35))
    tiles = list(tiles) or [int(t) for t in cfg.get('tiles', [1, 2])]
    det = Detector(model, thr, tiles, max_frac, float(cfg.get('nms_iou', 0.45)))
    log(f'loaded {model_path} -> {det.name}, score threshold {thr:.2f}, tiles {tiles}')
    return det


# ------------------------------------------------------------------- node ---
class BulbCounter(Node):
    def __init__(self):
        super().__init__('bulb_counter')
        for n, v in [('model', _model_path('bulbnet.onnx')), ('config', ''), ('image_topic', '/image_raw'),
                     ('score_thr', -1.0), ('tiles', ''), ('max_box_frac', 0.5),
                     ('settle_s', 1.5), ('frames', 10), ('sample_period_s', 0.25)]:
            self.declare_parameter(n, v)
        p = lambda n: self.get_parameter(n).value
        tiles = [int(t) for t in str(p('tiles')).replace(' ', '').split(',') if t]  # [] -> from JSON
        try:
            self.det = load_detector(p('model'), p('config'), float(p('score_thr')), tiles,
                                     float(p('max_box_frac')), self.get_logger().info)
        except (cv2.error, OSError, ValueError) as e:
            self.det = None
            self.get_logger().error(f'Could not load {p("model")} ({e}). Copy bulbnet.onnx + bulbnet.json to ~/ '
                                    '- reports will say "model not loaded".')
        self.settle_s, self.n_frames = float(p('settle_s')), int(p('frames'))
        self.period, self.last = float(p('sample_period_s')), 0.0
        self.bridge = CvBridge()
        self.request, self.collect_after, self.results = None, 0.0, []
        self.create_subscription(Image, p('image_topic'), self.on_image, qos_profile_sensor_data)
        self.create_subscription(String, '/inspect_request', self.on_request, 10)
        self.pub = self.create_publisher(String, '/object_report', 10)
        self.dbg = self.create_publisher(Image, '/bulb_counter/debug', 1)
        self.get_logger().info('bulb_counter ready')

    def on_request(self, msg):
        self.request, self.results = msg.data.strip().lower(), []
        self.collect_after = time.time() + self.settle_s
        self.get_logger().info(f'Counting bulbs - settling {self.settle_s}s')

    def on_image(self, msg):
        now = time.time()
        if self.request is None or now < self.collect_after or now - self.last < self.period:
            return
        if self.det is None:  # no model: answer immediately so the selector does not wait
            self.request = None
            self.pub.publish(String(data=json.dumps({'object': 'light bulb', 'count': None,
                                                     'error': 'bulb model not loaded'})))
            return
        self.last = now
        frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        dets = drop_marker_boxes(frame, self.det(frame))   # ignore pink/blue marker circles
        self.results.append(dets)
        vis = frame.copy()
        for x1, y1, x2, y2, sc in dets:
            cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
            cv2.putText(vis, f'bulb {sc:.2f}', (int(x1), max(10, int(y1) - 3)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
        cv2.putText(vis, f'bulbs: {len(dets)}', (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        self.dbg.publish(self.bridge.cv2_to_imgmsg(vis, encoding='bgr8'))
        self.get_logger().info(f'frame {len(self.results)}/{self.n_frames}: {len(dets)} bulb(s) '
                               f'scores {[round(d[4], 2) for d in dets]}')
        if len(self.results) >= self.n_frames:
            self.finish()

    def finish(self):
        self.request = None
        per_frame = [len(d) for d in self.results]
        freq = Counter(per_frame)
        count, agree = max(freq.items(), key=lambda kv: (kv[1], kv[0]))  # most frequent (ties -> larger)
        scores = [d[4] for dets in self.results if len(dets) == count for d in dets]
        rep = {'object': 'light bulb', 'count': count, 'frame_agreement': f'{agree}/{len(per_frame)}',
               'per_frame_counts': per_frame,
               'mean_cnn_score': round(float(np.mean(scores)), 3) if scores else None,
               'method': self.det.name}
        self.pub.publish(String(data=json.dumps(rep)))
        self.get_logger().info('REPORT ' + json.dumps(rep))


def main():
    rclpy.init()
    node = BulbCounter()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()


if __name__ == '__main__':
    main()
