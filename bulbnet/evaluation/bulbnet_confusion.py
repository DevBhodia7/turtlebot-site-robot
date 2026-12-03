# BulbNet - confusion matrices on the held-out validation data, using the robot's own detector.
#
# Run this INSIDE the training notebook, after all its cells have run (the kernel must still hold
# valid_ds, comp_val, neg_valid and the exported bulbnet.onnx / bulbnet.json):
#
#       %run -i bulbnet_confusion.py
#
# It changes nothing in the notebook. It writes figures/confusion_matrix.png and figures/confusion.json
# and prints the numbers. Send back the printed text and the two files.
import os, sys, json, types, importlib
import numpy as np, cv2
import matplotlib.pyplot as plt

for _n in ('valid_ds', 'comp_val', 'neg_valid', 'letterbox', 'to_input', 'decode', 'unletterbox'):
    if _n not in globals():
        raise SystemExit(f"'{_n}' is not in the notebook kernel - run the notebook cells first, then run this again.")

if 'bulb_counter' not in globals():                      # same ROS stubs as notebook section 12
    for m_ in ['rclpy', 'rclpy.node', 'rclpy.qos', 'cv_bridge', 'sensor_msgs', 'sensor_msgs.msg', 'std_msgs', 'std_msgs.msg']:
        sys.modules.setdefault(m_, types.ModuleType(m_))
    sys.modules['rclpy.node'].Node = object; sys.modules['rclpy.qos'].qos_profile_sensor_data = None
    sys.modules['cv_bridge'].CvBridge = object; sys.modules['sensor_msgs.msg'].Image = object
    sys.modules['std_msgs.msg'].String = object
    sys.path.insert(0, '.'); import bulb_counter

_cfg = json.load(open('bulbnet.json'))
_robot = bulb_counter.load_detector('bulbnet.onnx', 'bulbnet.json', -1, [], 0.5, lambda *_: None)   # threshold + tiles from the json
_net = cv2.dnn.readNetFromONNX('bulbnet.onnx'); _thr = float(_cfg.get('score_thr', 0.35))


def _plain(im):
    """The CNN alone: one pass over the whole image, decoded exactly as in the notebook's evaluate()."""
    lb, s, pad = letterbox(im)
    _net.setInput(to_input(lb)); hm, wh, off = _net.forward(['hm', 'wh', 'off'])
    return unletterbox(decode(hm, wh, off, _thr), s, pad)


def _iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy; u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def _run(items, _det):
    """items: list of (image, gt_boxes). Returns tp, fp, fn and the (true count, predicted count) pairs."""
    tp = fp = fn = 0; pairs = []
    for im, gt in items:
        gt = np.asarray(gt, np.float32).reshape(-1, 4)
        dets = [d for d in _det(im)]
        pairs.append((len(gt), len(dets)))
        used = set()
        for d in sorted(dets, key=lambda d: -d[4]):
            cand = [(_iou(d, g), j) for j, g in enumerate(gt) if j not in used]
            best = max(cand, default=(0.0, -1))
            if best[0] >= 0.5: tp += 1; used.add(best[1])
            else: fp += 1
        fn += len(gt) - len(used)
    return tp, fp, fn, pairs


_sets = {
    'validation photos (dataset)': list(valid_ds.data),
    'validation lab-style composites': list(comp_val.data),
    'bulb-free images': [(im, np.zeros((0, 4), np.float32)) for im, _ in neg_valid],
}
out = {'score_thr': _cfg.get('score_thr'), 'tiles': _cfg.get('tiles'), 'iou_match': 0.5}
K = 8                                                    # last count bin = "8 or more"
res = {}
for mode, det in (('CNN alone (single pass, as in the training log)', _plain),
                  ('robot detector (zoom tiles + filters, as on the lab PC)', _robot)):
    print(f"\n{mode}: score threshold {_thr}, match IoU 0.5")
    all_pairs = []; TP = FP = FN = 0; sets = {}
    for name, items in _sets.items():
        tp, fp, fn, pairs = _run(items, det)
        TP += tp; FP += fp; FN += fn; all_pairs += pairs
        n_gt = sum(p[0] for p in pairs)
        P = tp / max(tp + fp, 1); R = tp / max(tp + fn, 1); F1 = 2 * P * R / max(P + R, 1e-9)
        exact = float(np.mean([a == b for a, b in pairs])); mae = float(np.mean([abs(a - b) for a, b in pairs]))
        sets[name] = {'images': len(items), 'bulbs': n_gt, 'TP': tp, 'FP': fp, 'FN': fn, 'precision': P, 'recall': R,
                      'F1': F1, 'exact_count_acc': exact, 'count_MAE': mae,
                      'images_with_a_false_detection': sum(1 for a, b in pairs if b > a)}
        prf = f"precision {P:.3f}  recall {R:.3f}  F1 {F1:.3f}" if n_gt else "precision / recall not defined (no bulbs)"
        print(f"  {name:32s} images {len(items):4d}  bulbs {n_gt:4d} | TP {tp:4d}  FP {fp:4d}  FN {fn:4d} | "
              f"{prf} | exact count {exact:.3f}  MAE {mae:.2f}")
    P = TP / max(TP + FP, 1); R = TP / max(TP + FN, 1)
    cm = np.zeros((K + 1, K + 1), int)
    for a, b in all_pairs: cm[min(a, K), min(b, K)] += 1
    print(f"  {'ALL':32s} images {len(all_pairs):4d}  bulbs {TP + FN:4d} | TP {TP:4d}  FP {FP:4d}  FN {FN:4d} | "
          f"precision {P:.3f}  recall {R:.3f}  F1 {2 * P * R / max(P + R, 1e-9):.3f}")
    print('  count confusion matrix (rows = true 0..8+, columns = counted 0..8+):'); print(cm)
    res[mode] = {'sets': sets, 'all': {'TP': TP, 'FP': FP, 'FN': FN, 'precision': P, 'recall': R,
                                         'F1': 2 * P * R / max(P + R, 1e-9)}, 'count_confusion': cm.tolist()}
out['results'] = res
_first = next(iter(res)); TP, FP, FN = (res[_first]['all'][k] for k in ('TP', 'FP', 'FN'))
P, R = res[_first]['all']['precision'], res[_first]['all']['recall']; cm = np.array(res[_first]['count_confusion'])

fig, ax = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={'width_ratios': [1, 1.6]})
det_cm = np.array([[TP, FN], [FP, 0]])
ax[0].imshow(det_cm, cmap='Blues', vmin=0)
for (i, j), txt in {(0, 0): f'TP\n{TP}', (0, 1): f'FN\n{FN}', (1, 0): f'FP\n{FP}', (1, 1): 'TN\nnot defined\nfor detection'}.items():
    ax[0].text(j, i, txt, ha='center', va='center', fontsize=13, color='white' if det_cm[i, j] > det_cm.max() / 2 else 'black')
ax[0].set_xticks([0, 1]); ax[0].set_xticklabels(['bulb', 'nothing']); ax[0].set_xlabel('CNN output')
ax[0].set_yticks([0, 1]); ax[0].set_yticklabels(['bulb', 'background']); ax[0].set_ylabel('actual')
ax[0].set_title(f'BulbNet detections, held-out data (IoU >= 0.5)\nprecision {P:.3f}, recall {R:.3f}')
ax[1].imshow(cm, cmap='Blues', vmin=0)
for i in range(K + 1):
    for j in range(K + 1):
        if cm[i, j]: ax[1].text(j, i, cm[i, j], ha='center', va='center', color='white' if cm[i, j] > cm.max() / 2 else 'black')
lab = [str(i) for i in range(K)] + [f'{K}+']
ax[1].set_xticks(range(K + 1)); ax[1].set_xticklabels(lab); ax[1].set_xlabel('bulbs counted by the CNN')
ax[1].set_yticks(range(K + 1)); ax[1].set_yticklabels(lab); ax[1].set_ylabel('bulbs actually in the image')
ax[1].set_title(f'Count per image ({int(cm.sum())} held-out images)\nexact {np.trace(cm) / cm.sum():.3f}')
plt.tight_layout(); os.makedirs('figures', exist_ok=True)
plt.savefig('figures/confusion_matrix.png', dpi=130); plt.show()
json.dump(out, open('figures/confusion.json', 'w'), indent=2)
print('saved figures/confusion_matrix.png and figures/confusion.json')

# dataset sizes for the report (only printed if the notebook's variables are still in the kernel)
if 'stats' in globals():
    for s in stats: print(f'dataset {s[0]}: classes {s[1]} -> {s[3]} images, {s[4]} bulbs, {s[5]} images dropped')
if 'train_ds' in globals():
    print(f'train: {len(train_ds.data)} dataset images, {len(getattr(train_ds, "extra", []))} own photos, '
          f'{len(getattr(train_ds, "negatives", []))} generated bulb-free images')
print(f'valid: {len(valid_ds.data)} dataset photos, {len(comp_val.data)} lab-style composites, {len(neg_valid)} bulb-free images')
