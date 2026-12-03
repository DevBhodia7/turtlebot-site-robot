#!/usr/bin/env python3
"""Zone recorder: drive the robot (teleop) to a zone, type its colour, and the
current map pose is saved to ~/zones.yaml for destination_selector.py to use."""
import os
import threading

import rclpy
import yaml
from rclpy.node import Node
from rclpy.time import Time
from tf2_ros import Buffer, TransformListener

OUT = os.path.expanduser('~/zones.yaml')
NAMES = {
    'yellow': 'Material Storage Zone',
    'pink': 'Mechanical Zone',
    'blue': 'Electrical Zone',
}


class ZoneRecorder(Node):
    def __init__(self):
        super().__init__('zone_recorder')
        self.buf = Buffer()
        self.listener = TransformListener(self.buf, self)
        self.zones = {}
        if os.path.exists(OUT):
            with open(OUT) as f:
                self.zones = yaml.safe_load(f) or {}

    def current_pose(self):
        t = self.buf.lookup_transform('map', 'base_link', Time())
        p, q = t.transform.translation, t.transform.rotation
        return {'x': round(p.x, 3), 'y': round(p.y, 3),
                'qz': round(q.z, 4), 'qw': round(q.w, 4)}

    def record(self, colour):
        pose = self.current_pose()
        self.zones[colour] = {'name': NAMES[colour], **pose}
        with open(OUT, 'w') as f:
            yaml.safe_dump(self.zones, f, sort_keys=False)
        return pose


def main():
    rclpy.init()
    node = ZoneRecorder()
    threading.Thread(target=rclpy.spin, args=(node,), daemon=True).start()

    print(f'\nZone recorder - saving to {OUT}')
    print('Drive to a zone with teleop, face the marker, stop, then type:')
    print('  yellow / pink / blue  -> save current pose for that zone')
    print('  show                  -> list saved zones')
    print('  q                     -> quit\n')

    while rclpy.ok():
        cmd = input('> ').strip().lower()
        if cmd == 'q':
            break
        if cmd == 'show':
            for c, z in node.zones.items():
                print(f"  {c:6s} {z['name']:22s} x={z['x']} y={z['y']} qz={z['qz']} qw={z['qw']}")
            if not node.zones:
                print('  (none yet)')
            continue
        if cmd not in NAMES:
            print('  type yellow, pink, blue, show or q')
            continue
        try:
            pose = node.record(cmd)
            print(f"  saved {cmd} ({NAMES[cmd]}): x={pose['x']} y={pose['y']} "
                  f"qz={pose['qz']} qw={pose['qw']}  [{len(node.zones)}/3 zones]")
        except Exception as e:  # TF not available yet
            print(f'  could not read robot pose (map->base_link): {e}')
            print('  is Nav2 localisation running and the 2D Pose Estimate set?')

    node.destroy_node()
    rclpy.shutdown() if rclpy.ok() else None


if __name__ == '__main__':
    main()
