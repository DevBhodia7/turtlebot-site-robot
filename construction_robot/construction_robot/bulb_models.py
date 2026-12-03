"""ECTE477 - light-bulb detectors shared by bulb_counter.py and live_view.py.

Two CNN detectors are supported; the first one found is used:
  1. YOLO (Ultralytics YOLOv8/YOLO11, fine-tuned on the light-bulb dataset)
       ~/yolo_bulbs.onnx  + ~/yolo_bulbs.json   (made by train_yolo_bulbs.py on the RTX laptop)
  2. BulbNet (our own CenterNet-style CNN, trained from scratch)
       ~/bulbnet.onnx     + ~/bulbnet.json      (made by the BulbNet notebook)

Inference uses onnxruntime if installed (pip3 install onnxruntime), otherwise OpenCV's dnn module.
Every detector returns a list of (x1, y1, x2, y2, score) in the input frame's pixels.
The score is the network's confidence output - NOT a calibrated probability.
"""
import json
import os

import cv2
import numpy as np

try:
    import onnxruntime as ort
except Exception:  # not installed -> OpenCV dnn
    ort = None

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


YOLO_MODEL, YOLO_CFG = '~/yolo_bulbs.onnx', '~/yolo_bulbs.json'
BULBNET_MODEL, BULBNET_CFG = _model_path('bulbnet.onnx'), _model_path('bulbnet.json')


def letterbox(img, size, fill=114):
    h, w = img.shape[:2]
    s = size / max(h, w)
    nh, nw = int(round(h * s)), int(round(w * s))
    out = np.full((size, size, 3), fill, np.uint8)
    px, py = (size - nw) // 2, (size - nh) // 2
    out[py:py + nh, px:px + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    return out, s, (px, py)


def load_cfg(path):
    path = os.path.expanduser(path)
    return json.load(open(path)) if os.path.exists(path) else {}


class _OnnxNet:
    """Runs an ONNX model with onnxruntime (preferred) or cv2.dnn."""

    def __init__(self, path):
        self.backend = 'onnxruntime' if ort else 'opencv-dnn'
        if ort:
            self.sess = ort.InferenceSession(path, providers=['CPUExecutionProvider'])
            self.inp = self.sess.get_inputs()[0].name
            self.outs = [o.name for o in self.sess.get_outputs()]
        else:
            self.net = cv2.dnn.readNetFromONNX(path)

    def run(self, x, names=None):
        if ort:
            res = self.sess.run(None, {self.inp: x})
            if names:
                return [res[self.outs.index(n)] for n in names]
            return res
        self.net.setInput(x)
        return self.net.forward(names) if names else [self.net.forward()]


def decode_yolo(out, conf_thr, nms_iou=0.45, max_det=100):
    """YOLOv8/11 ONNX output (1, 4+nc, N) or (1, N, 4+nc): cx, cy, w, h, class scores."""
    p = np.squeeze(out, 0)
    if p.shape[0] < p.shape[1]:
        p = p.T                                   # -> (N, 4+nc)
    boxes_cxcywh, cls = p[:, :4], p[:, 4:]
    score = cls.max(1) if cls.shape[1] else np.zeros(len(p))
    keep = score >= conf_thr
    b, sc = boxes_cxcywh[keep], score[keep]
    if len(sc) == 0:
        return []
    xywh = np.c_[b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2, b[:, 2], b[:, 3]]
    idx = cv2.dnn.NMSBoxes(xywh.tolist(), sc.astype(float).tolist(), conf_thr, nms_iou)
    idx = np.array(idx).flatten()[:max_det] if len(idx) else []
    return [(xywh[i, 0], xywh[i, 1], xywh[i, 0] + xywh[i, 2], xywh[i, 1] + xywh[i, 3], float(sc[i]))
            for i in idx]


class YoloDetector:
    kind = 'YOLO'

    def __init__(self, model=YOLO_MODEL, config=YOLO_CFG):
        cfg = load_cfg(config)
        self.size = int(cfg.get('imgsz', 640))
        self.thr = float(cfg.get('score_thr', 0.35))
        self.names = cfg.get('names', ['light bulb'])
        self.net = _OnnxNet(os.path.expanduser(model))

    def infer(self, frame):
        lb, s, (px, py) = letterbox(frame, self.size)
        x = cv2.cvtColor(lb, cv2.COLOR_BGR2RGB).astype(np.float32).transpose(2, 0, 1)[None] / 255.0
        out = self.net.run(np.ascontiguousarray(x))[0]
        dets = [((x1 - px) / s, (y1 - py) / s, (x2 - px) / s, (y2 - py) / s, sc)
                for x1, y1, x2, y2, sc in decode_yolo(out, self.thr)]
        return drop_marker_boxes(frame, dets)


def decode_bulbnet(hm, wh, off, score_thr, stride=4, nms_iou=0.45, max_det=50):
    h = hm[0, 0].astype(np.float32)
    peaks = (h == cv2.dilate(h, np.ones((3, 3), np.uint8))) & (h >= score_thr)
    ys, xs = np.nonzero(peaks)
    if len(xs) == 0:
        return []
    order = np.argsort(-h[ys, xs])[:max_det]
    boxes, scores = [], []
    for y, x in zip(ys[order], xs[order]):
        cx, cy = (x + off[0, 0, y, x]) * stride, (y + off[0, 1, y, x]) * stride
        bw, bh = wh[0, 0, y, x] * stride, wh[0, 1, y, x] * stride
        boxes.append([float(cx - bw / 2), float(cy - bh / 2), float(bw), float(bh)])
        scores.append(float(h[y, x]))
    keep = cv2.dnn.NMSBoxes(boxes, scores, score_thr, nms_iou)
    keep = np.array(keep).flatten() if len(keep) else []
    return [(boxes[i][0], boxes[i][1], boxes[i][0] + boxes[i][2], boxes[i][1] + boxes[i][3], scores[i])
            for i in keep]


class BulbNetDetector:
    kind = 'BulbNet CNN'

    def __init__(self, model=BULBNET_MODEL, config=BULBNET_CFG):
        cfg = load_cfg(config)
        self.mean = np.array(cfg.get('mean', [0.485, 0.456, 0.406]), np.float32)
        self.std = np.array(cfg.get('std', [0.229, 0.224, 0.225]), np.float32)
        self.thr = float(cfg.get('score_thr', 0.35))
        self.size = int(cfg.get('imgsz', cfg.get('input', 320)))
        self.net = _OnnxNet(os.path.expanduser(model))

    def infer(self, frame):
        lb, s, (px, py) = letterbox(frame, self.size)
        x = (cv2.cvtColor(lb, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0 - self.mean) / self.std
        hm, wh, off = self.net.run(np.ascontiguousarray(x.transpose(2, 0, 1)[None]), ['hm', 'wh', 'off'])
        dets = [((x1 - px) / s, (y1 - py) / s, (x2 - px) / s, (y2 - py) / s, sc)
                for x1, y1, x2, y2, sc in decode_bulbnet(hm, wh, off, self.thr)]
        return drop_marker_boxes(frame, dets)


class _CounterDetector:
    """The exact detector bulb_counter.py uses (BulbNet + zoomed tiles), so the dashboard and the
    official count agree."""
    kind = 'BulbNet CNN'

    def __init__(self, model):
        try:
            from construction_robot import bulb_counter as bc
        except ImportError:
            import bulb_counter as bc
        self.det = bc.load_detector(model, '', -1.0, (), 0.5, log=lambda *a: None)
        if self.det is None:
            raise RuntimeError('bulb_counter could not load the model')
        self.net = type('N', (), {'backend': 'opencv-dnn, tiles'})()

    def infer(self, frame):
        return drop_marker_boxes(frame, self.det(frame))


def load_detector(prefer=None):
    """Returns (detector or None, status text). prefer: 'yolo', 'bulbnet' or None (= first found)."""
    order = [('yolo', YOLO_MODEL, YoloDetector), ('bulbnet', BULBNET_MODEL, BulbNetDetector)]
    if prefer in ('yolo', 'bulbnet'):
        order.sort(key=lambda o: o[0] != prefer)
    errors = []
    bn = os.path.expanduser(BULBNET_MODEL)
    if prefer != 'yolo' and os.path.exists(bn) and not os.path.exists(os.path.expanduser(YOLO_MODEL)):
        try:
            det = _CounterDetector(bn)
            return det, f'{det.kind} ({det.net.backend})'
        except Exception as e:
            errors.append(f'bulb_counter detector: {e}')
    for name, model, cls in order:
        if os.path.exists(os.path.expanduser(model)):
            try:
                det = cls()
                return det, f'{det.kind} ({det.net.backend})'
            except Exception as e:
                errors.append(f'{model} failed to load: {e}')
    if errors:
        return None, '; '.join(errors)
    return None, f'no model ({YOLO_MODEL} or {BULBNET_MODEL} not found)'


def model_mtime():
    """Newest modification time of the model files (to reload when a new model is copied in)."""
    ts = [os.path.getmtime(os.path.expanduser(p)) for p in (YOLO_MODEL, BULBNET_MODEL)
          if os.path.exists(os.path.expanduser(p))]
    return max(ts) if ts else None
