"""Project the RED BOX wordmark onto the lit cinema screen: public/hero/cinema-red-box.webp.

The screen's four edges are found where the brightness jumps and fitted as lines; the corners are where
they meet. The word is set in the site's wordmark style (Geist, weight 800, tracking -0.04em, #d6283b)
on a flat card, warped onto the screen with a perspective transform, and multiplied with the screen's
own light, so its texture, vignette and warmth show through as projected light would.

    git show 3b16e78:frontend/public/hero/cinema.webp > blank.webp   # the screen before the name
    uv run --project ml python frontend/scripts/name_on_screen.py blank.webp GEIST.woff2 OUT.webp [PREVIEW]

GEIST.woff2: after `next build`, the file in frontend/.next/static/media that the built CSS lists for
Geist's basic Latin range (unicode-range U+0000-00FF).
"""

import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

src, font_path, out = sys.argv[1:4]
preview = sys.argv[4] if len(sys.argv) > 4 else None
img = Image.open(src).convert("RGB")
a = np.asarray(img).astype(np.float64)
lum = a @ [0.299, 0.587, 0.114]

# the screen's four edges, where brightness jumps (scanning columns for top and bottom, rows for left and
# right), each fitted as a line; the corners are where the lines meet
cols = np.arange(930, 1250, 10)
top = [150 + int(np.argmax(np.diff(lum[150:470, x]))) + 1 for x in cols]
bottom = [150 + int(np.argmin(np.diff(lum[150:470, x]))) + 1 for x in cols]
rows = np.arange(300, 420, 10)
left = [860 + int(np.argmax(np.diff(lum[y, 860:1300]))) + 1 for y in rows]
right = [860 + int(np.argmin(np.diff(lum[y, 860:1300]))) + 1 for y in rows]
t_m, t_c = np.polyfit(cols, top, 1)  # y = m x + c
b_m, b_c = np.polyfit(cols, bottom, 1)
l_m, l_c = np.polyfit(rows, left, 1)  # x = m y + c
r_m, r_c = np.polyfit(rows, right, 1)


def meet(hm, hc, vm, vc):
    """Where y = hm x + hc meets x = vm y + vc."""
    y = (hm * vc + hc) / (1 - hm * vm)
    return (vm * y + vc, y)


quad = np.array(
    [meet(t_m, t_c, l_m, l_c), meet(t_m, t_c, r_m, r_c), meet(b_m, b_c, r_m, r_c), meet(b_m, b_c, l_m, l_c)]
)
print("screen corners (tl, tr, br, bl):", quad.tolist())

# a flat card the screen's size, with the word centred on it
W, H = 1600, int(1600 * np.linalg.norm(quad[3] - quad[0]) / np.linalg.norm(quad[1] - quad[0]))
card = Image.new("L", (W, H), 0)
text = "RED BOX"


def wordmark(size: int) -> tuple[ImageFont.FreeTypeFont, list[float], float, float]:
    """The font at weight 800 (extrabold, like the site's wordmark), each letter's advance, the
    tracking (-0.04em) and the word's width."""
    font = ImageFont.truetype(font_path, size)
    font.set_variation_by_axes([800])
    track = -0.04 * size
    widths = [font.getlength(ch) for ch in text]
    return font, widths, track, sum(widths) + track * (len(text) - 1)


*_, total = wordmark(200)
size = int(200 * 0.58 * W / total)  # the word spans a little over half the screen
font, widths, track, total = wordmark(size)
left, top, right, bottom = font.getbbox("REDBOX")
x = (W - total) / 2
y = (H - (bottom - top)) / 2 - top - H * 0.02  # a touch above centre, like a title card
draw = ImageDraw.Draw(card)
for ch, w in zip(text, widths, strict=True):
    draw.text((x, y), ch, font=font, fill=255)
    x += w + track


def perspective(src_pts, dst_pts):
    """Coefficients for Image.transform: maps each output (screen) point back to the card."""
    m = []
    for (x, y), (u, v) in zip(dst_pts, src_pts, strict=True):
        m.append([x, y, 1, 0, 0, 0, -u * x, -u * y])
        m.append([0, 0, 0, x, y, 1, -v * x, -v * y])
    return np.linalg.solve(np.array(m), np.array(src_pts).reshape(8))


card_pts = [(0, 0), (W, 0), (W, H), (0, H)]
coeffs = perspective(card_pts, quad.tolist())
mask = card.transform(img.size, Image.Transform.PERSPECTIVE, tuple(coeffs), Image.Resampling.BICUBIC)
mask = mask.filter(ImageFilter.GaussianBlur(0.6))  # a projector's slight softness
alpha = (np.asarray(mask).astype(np.float64) / 255.0)[..., None]

red = np.array([0xD6, 0x28, 0x3B]) / 255.0
projected = a * red * 1.08  # only red light reaches the letters; a little brighter, as a lit title
result = a * (1 - alpha) + np.clip(projected, 0, 255) * alpha
Image.fromarray(result.round().astype(np.uint8)).save(out, "WEBP", quality=88, method=6)
print("saved", out)
if preview:
    x0, y0 = quad[:, 0].min() - 120, quad[:, 1].min() - 80
    x1, y1 = quad[:, 0].max() + 60, quad[:, 1].max() + 80
    Image.open(out).crop((int(x0), int(y0), int(x1), int(y1))).resize(
        (int((x1 - x0) * 2), int((y1 - y0) * 2)), Image.Resampling.LANCZOS
    ).save(preview)
