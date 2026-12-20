"""App-style overlays on the robot head-camera render: dim all but the target mask, the predicted action chunk
(ghost grippers + path, translucent cyan), and an app card with the subtask, its probabilities and Reject /
Take over. Usage: python3 composite.py <render_dir> <out.png>"""
import json
import sys

from PIL import Image, ImageDraw, ImageFilter, ImageFont

d, out = sys.argv[1], sys.argv[2]
base = Image.open(f"{d}/base.png").convert("RGB")
W, H = base.size
mask = Image.open(f"{d}/mask_spoon.png").getchannel("A")
ghost = Image.open(f"{d}/ghost.png").convert("RGBA")

# 1. the app's highlight: everything darker except the target, soft edge
soft = mask.filter(ImageFilter.MaxFilter(9)).filter(ImageFilter.GaussianBlur(5))
dark = Image.eval(base, lambda v: int(v * 0.62))
img = Image.composite(base, dark, soft)

# 2. predicted action chunk: translucent ghost layer with a glow
ga = ghost.getchannel("A")
glow = Image.new("RGBA", (W, H), (90, 200, 255, 0))
glow.putalpha(ga.filter(ImageFilter.GaussianBlur(7)).point(lambda a: int(a * 0.35)))
img = Image.alpha_composite(img.convert("RGBA"), glow)
ghost.putalpha(ga.point(lambda a: int(a * 0.55)))
img = Image.alpha_composite(img, ghost)


# 3. app card (style of the Quest app: white, rounded, grey caps label, outlined buttons)
def font(size, bold=False):
    for path, idx in (("/System/Library/Fonts/SFNS.ttf", 0), ("/System/Library/Fonts/Helvetica.ttc", 1 if bold else 0)):
        try:
            f = ImageFont.truetype(path, size, index=idx)
            if bold and path.endswith("SFNS.ttf"):
                f.set_variation_by_name("Semibold")
            return f
        except Exception:
            continue
    return ImageFont.load_default()


S = 1.2 * W / 1600  # card still readable at print size, small enough to leave the arms free
cw, ch = int(470 * S), int(250 * S)
cx, cy = int(24 * W / 1600), int(24 * W / 1600)  # top left, on the empty wall
layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
dr = ImageDraw.Draw(layer)
shadow = Image.new("RGBA", (W, H), (0, 0, 0, 0))
ImageDraw.Draw(shadow).rounded_rectangle((cx + 6, cy + 10, cx + cw + 6, cy + ch + 10), int(26 * S), fill=(0, 0, 0, 90))
img = Image.alpha_composite(img, shadow.filter(ImageFilter.GaussianBlur(14)))
dr.rounded_rectangle((cx, cy, cx + cw, cy + ch), int(26 * S), fill=(250, 250, 249, 245))
x0 = cx + int(28 * S)
dr.text((x0, cy + int(22 * S)), "NEXT STEP  ·  VLM PLANNER", font=font(int(17 * S)), fill=(140, 140, 140))
dr.text((x0, cy + int(48 * S)), "Grasp the spoon by the handle", font=font(int(29 * S), True), fill=(25, 25, 25))
rows = [("grasp spoon", 0.86), ("grasp mug", 0.09), ("open drawer", 0.05)]
for i, (name, p) in enumerate(rows):
    y = cy + int((100 + 30 * i) * S)
    dr.text((x0, y), name, font=font(int(19 * S)), fill=(70, 70, 70))
    bx = x0 + int(150 * S)
    dr.rounded_rectangle((bx, y + int(6 * S), bx + int(220 * S), y + int(18 * S)), int(6 * S), fill=(232, 234, 238))
    col = (40, 150, 235) if i == 0 else (150, 190, 225)
    dr.rounded_rectangle((bx, y + int(6 * S), bx + max(int(220 * S * p), int(10 * S)), y + int(18 * S)), int(6 * S),
                         fill=col)
    dr.text((bx + int(232 * S), y), f"{p:.2f}", font=font(int(19 * S)), fill=(70, 70, 70))
by = cy + ch - int(58 * S)
bw = (cw - int(28 * S) * 2 - int(14 * S)) // 2
for j, (label, colr) in enumerate((("Reject", (226, 90, 80)), ("Take over", (235, 140, 40)))):
    bx = x0 + j * (bw + int(14 * S))
    dr.rounded_rectangle((bx, by, bx + bw, by + int(40 * S)), int(12 * S), outline=colr, width=max(2, int(2 * S)),
                         fill=(255, 255, 255, 255))
    f = font(int(19 * S), True)
    tw = dr.textlength(label, font=f)
    dr.text((bx + (bw - tw) / 2, by + int(9 * S)), label, font=f, fill=colr)
# camera look: vignette and a little sensor grain, under the UI
import random
vig = Image.radial_gradient("L").resize((W, H)).point(lambda v: int(255 - 0.45 * v))
img = Image.composite(img, Image.new("RGBA", (W, H), (0, 0, 0, 255)), vig)
noise = Image.effect_noise((W, H), 9).convert("L")
img = Image.blend(img, Image.merge("RGBA", (noise, noise, noise, Image.new("L", (W, H), 255))), 0.04)
img = Image.alpha_composite(img, layer)
img.convert("RGB").save(out, quality=92)
print("saved", out, json.load(open(f"{d}/points.json")))
