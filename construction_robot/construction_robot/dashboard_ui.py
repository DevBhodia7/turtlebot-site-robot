"""ECTE477 - drawing toolkit for the live dashboard (Pillow, real anti-aliased fonts).

Fonts: Inter (bundled in ~/dashboard_fonts, SIL Open Font License), else Ubuntu / DejaVu.
If Pillow is missing, the dashboard falls back to OpenCV's built-in fonts.
"""
import glob
import os

import cv2
import numpy as np

try:
    from PIL import Image, ImageDraw, ImageFont
    HAVE_PIL = True
except Exception:
    HAVE_PIL = False

# ---------------------------------------------------------------- palette (RGB)
THEMES = {
    'light': dict(BG=(238, 240, 243), PANEL=(255, 255, 255), CARD=(248, 249, 251), LINE=(228, 231, 236),
                  TEXT=(17, 19, 24), MUTED=(95, 102, 114), FAINT=(150, 156, 166),
                  HUD_BG=(255, 255, 255), HUD_FG=(17, 19, 24), HUD_ALPHA=225,
                  GREEN_TXT=(22, 135, 56), RED_TXT=(200, 40, 32), BULB_TXT=(214, 112, 0)),
    'dark': dict(BG=(14, 15, 18), PANEL=(21, 23, 28), CARD=(28, 31, 38), LINE=(44, 48, 57),
                 TEXT=(236, 238, 241), MUTED=(138, 143, 152), FAINT=(92, 97, 107),
                 HUD_BG=(0, 0, 0), HUD_FG=(236, 238, 241), HUD_ALPHA=160,
                 GREEN_TXT=(52, 199, 89), RED_TXT=(255, 69, 58), BULB_TXT=(255, 159, 10)),
}
GREEN = (52, 199, 89)
RED = (255, 69, 58)
AMBER = (255, 176, 32)
BLUE = (10, 132, 255)
BULB = (255, 159, 10)


def set_theme(name='light'):
    globals().update(THEMES.get(name, THEMES['light']))


set_theme('light')
ZONE_RGB = {'yellow': (255, 214, 10), 'pink': (255, 95, 162), 'blue': (61, 139, 255)}
ZONE_NAME = {'yellow': 'Material Storage', 'pink': 'Mechanical', 'blue': 'Electrical'}

try:
    from ament_index_python.packages import get_package_share_directory
    _SHARE_FONTS = [os.path.join(get_package_share_directory('construction_robot'), 'fonts')]
except Exception:
    _SHARE_FONTS = []
FONT_DIRS = _SHARE_FONTS + [os.path.expanduser('~/dashboard_fonts'),
             os.path.join(os.path.dirname(os.path.abspath(__file__)), 'dashboard_fonts'),
             '/usr/share/fonts/opentype/inter', '/usr/share/fonts/truetype/ubuntu',
             '/usr/share/fonts/truetype/dejavu']
WEIGHTS = {
    'regular': ['Inter-Regular.otf', 'Ubuntu-R.ttf', 'DejaVuSans.ttf'],
    'medium': ['Inter-Medium.otf', 'Ubuntu-M.ttf', 'DejaVuSans.ttf'],
    'semibold': ['Inter-SemiBold.otf', 'Ubuntu-M.ttf', 'DejaVuSans-Bold.ttf'],
    'bold': ['Inter-Bold.otf', 'Ubuntu-B.ttf', 'DejaVuSans-Bold.ttf'],
}
_cache = {}


def font(size, weight='regular'):
    key = (size, weight)
    if key in _cache:
        return _cache[key]
    f = None
    for name in WEIGHTS[weight]:
        for d in FONT_DIRS:
            p = os.path.join(d, name)
            if os.path.exists(p):
                f = ImageFont.truetype(p, size)
                break
        if f:
            break
    if f is None:
        try:
            f = ImageFont.load_default(size=size)
        except TypeError:
            f = ImageFont.load_default()
    _cache[key] = f
    return f


def font_name():
    for d in FONT_DIRS:
        for n in WEIGHTS['regular']:
            if os.path.exists(os.path.join(d, n)):
                return n.split('-')[0].split('.')[0]
    return 'default'


def tw(text, size, weight='regular'):
    """Text width in pixels."""
    return int(font(size, weight).getlength(text))


def tracked(text):
    """Letter-spaced uppercase for section labels."""
    return ' '.join(text.upper()) if len(text) < 14 else text.upper()


class Canvas:
    """An RGB numpy image with a translucent RGBA layer on top (composited in finish())."""

    def __init__(self, rgb):
        self.base = Image.fromarray(rgb)
        self.layer = Image.new('RGBA', self.base.size, (0, 0, 0, 0))
        self.d = ImageDraw.Draw(self.layer)

    def text(self, xy, s, size=14, weight='regular', fill=TEXT, anchor='la', alpha=255):
        self.d.text(xy, s, font=font(size, weight), fill=tuple(fill) + (alpha,), anchor=anchor)

    def rrect(self, box, r=12, fill=None, alpha=255, outline=None, width=1, oalpha=255):
        fill = CARD if fill is None and outline is None else fill
        if fill is not None and alpha < 255:
            # translucent: draw on a small tile and BLEND it in (ImageDraw alone would overwrite)
            x0, y0, x1, y1 = [int(round(v)) for v in box]
            tile = Image.new('RGBA', (max(1, x1 - x0 + 1), max(1, y1 - y0 + 1)), (0, 0, 0, 0))
            ImageDraw.Draw(tile).rounded_rectangle((0, 0, x1 - x0, y1 - y0), radius=r, fill=tuple(fill) + (alpha,))
            self.layer.alpha_composite(tile, dest=(max(0, x0), max(0, y0)),
                                       source=(max(0, -x0), max(0, -y0)))
            fill = None
            if outline is None:
                return
        self.d.rounded_rectangle(box, radius=r, fill=tuple(fill) + (alpha,) if fill is not None else None,
                                 outline=tuple(outline) + (oalpha,) if outline else None, width=width)

    def dot(self, c, r, fill, alpha=255):
        self.d.ellipse((c[0] - r, c[1] - r, c[0] + r, c[1] + r), fill=tuple(fill) + (alpha,))

    def line(self, pts, fill, width=1, alpha=255):
        self.d.line(pts, fill=tuple(fill) + (alpha,), width=width)

    def pill(self, x, y, s, size=13, weight='semibold', fg=TEXT, bg=(0, 0, 0), alpha=170,
             dot=None, padx=10, h=None, anchor='l'):
        """Rounded label. anchor 'l' = x is left edge, 'c' = centred on x, 'r' = right edge."""
        h = h or size + 12
        w = tw(s, size, weight) + 2 * padx + (14 if dot else 0)
        x0 = {'l': x, 'c': x - w // 2, 'r': x - w}[anchor]
        self.rrect((x0, y, x0 + w, y + h), r=h // 2, fill=bg, alpha=alpha)
        tx = x0 + padx
        if dot:
            self.dot((tx + 4, y + h // 2), 4, dot)
            tx += 14
        self.text((tx, y + h // 2), s, size, weight, fg, anchor='lm')
        return x0 + w

    def shape_icon(self, kind, c, r, fill):
        x, y = c
        if kind == 'circle':
            self.dot(c, r, fill)
        elif kind in ('square', 'rectangle'):
            k = r if kind == 'square' else r * 1.3
            self.d.rounded_rectangle((x - k, y - r, x + k, y + r), radius=2, fill=tuple(fill) + (255,))
        elif kind == 'triangle':
            self.d.polygon([(x, y - r), (x + r * 1.1, y + r * 0.8), (x - r * 1.1, y + r * 0.8)],
                           fill=tuple(fill) + (255,))

    def finish(self):
        return np.array(Image.alpha_composite(self.base.convert('RGBA'), self.layer).convert('RGB'))


def corner_box(img, a, b, col_bgr, t=3, frac=0.22):
    """Detection box drawn as corner brackets (cv2, on a BGR image)."""
    (x1, y1), (x2, y2) = a, b
    lx, ly = int((x2 - x1) * frac), int((y2 - y1) * frac)
    cv2.rectangle(img, a, b, col_bgr, 1, cv2.LINE_AA)
    for (px, py, dx, dy) in ((x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)):
        cv2.line(img, (px, py), (px + dx * lx, py), col_bgr, t, cv2.LINE_AA)
        cv2.line(img, (px, py), (px, py + dy * ly), col_bgr, t, cv2.LINE_AA)


def bgr(rgb):
    return (rgb[2], rgb[1], rgb[0])


def vignette_top(img, h=90, strength=0.55):
    """Darken the top of the video so HUD text stays readable on bright scenes."""
    ramp = np.linspace(strength, 0, h)[:, None, None]
    img[:h] = (img[:h] * (1 - ramp)).astype(np.uint8)
    return img
