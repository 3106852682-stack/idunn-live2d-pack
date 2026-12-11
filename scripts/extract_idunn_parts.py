#!/usr/bin/env python3
"""
Deterministic 47-part Nano Banana 3 Live2D extractor for the Idunn character pack.
Reads verified 864x1152 native-RGBA NB3 sheets from assets-src/idunn/
and emits public/characters/idunn/parts/*.png, avatar.png, and schema-2 rig.json.
"""
import json
import math
import os
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
SRC_DIR = os.path.join(REPO_ROOT, 'assets-src', 'idunn')
OUT_DIR = os.path.join(REPO_ROOT, 'public', 'characters', 'idunn')
PARTS_DIR = os.path.join(OUT_DIR, 'parts')
SANITY_DIR = '/working_dir/c_89df55c94b5b7049/artifacts/file_generation/ttl=63d/intermediate'

W, H = 864, 1152
PAD = 8

os.makedirs(PARTS_DIR, exist_ok=True)
os.makedirs(SANITY_DIR, exist_ok=True)


def load_rgba(name):
    im = Image.open(os.path.join(SRC_DIR, name)).convert('RGBA')
    assert im.size == (W, H), f'{name} size {im.size} != {(W, H)}'
    return np.array(im, dtype=np.float32)


def empty_layer():
    return np.zeros((H, W, 4), dtype=np.float32)


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0 + 1e-6), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def save_cropped_part(arr, part_id):
    a = np.clip(np.round(arr[:, :, 3]), 0, 255).astype(np.uint8)
    ys, xs = np.where(a > 3)
    if len(xs) == 0:
        raise RuntimeError(f'Part {part_id} is completely empty!')
    x0 = max(0, int(xs.min()) - PAD)
    y0 = max(0, int(ys.min()) - PAD)
    x1 = min(W, int(xs.max()) + 1 + PAD)
    y1 = min(H, int(ys.max()) + 1 + PAD)
    crop = np.clip(np.round(arr[y0:y1, x0:x1]), 0, 255).astype(np.uint8)
    out_path = os.path.join(PARTS_DIR, f'{part_id}.png')
    Image.fromarray(crop, 'RGBA').save(out_path, 'PNG')
    return {'x': x0, 'y': y0, 'w': x1 - x0, 'h': y1 - y0}


def alpha_over(dst, src):
    sa = src[:, :, 3:4] / 255.0
    da = dst[:, :, 3:4] / 255.0
    out_a = sa + da * (1.0 - sa)
    out_rgb = np.where(
        out_a > 1e-5,
        (src[:, :, :3] * sa + dst[:, :, :3] * da * (1.0 - sa)) / np.maximum(out_a, 1e-5),
        0.0,
    )
    return np.concatenate([out_rgb, out_a * 255.0], axis=2)


def main():
    master = load_rgba('master_front.png')
    body_src = load_rgba('sheet_clean_body.png')
    arms_src = load_rgba('sheet_arms.png')
    wings_src = load_rgba('sheet_wings_back.png')
    back_hair_src = load_rgba('sheet_back_hair_braids.png')
    skirt_back_src = load_rgba('sheet_skirt_back.png')
    skirt_front_src = load_rgba('sheet_skirt_front.png')
    ribbon_src = load_rgba('sheet_waist_ribbon.png')
    face_clean = load_rgba('sheet_face_clean.png')
    front_hair_src = load_rgba('sheet_front_hair.png')
    expr_happy = load_rgba('expr_happy_open.png')
    expr_pout = load_rgba('expr_pout_starry.png')

    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)

    parts_data = {}

    # 1. Wings (split at x=432 with smooth 6px overlap at root)
    w_r = wings_src.copy()
    w_r[:, :, 3] *= 1.0 - smoothstep(429, 437, xx)
    w_l = wings_src.copy()
    w_l[:, :, 3] *= smoothstep(427, 435, xx)
    parts_data['body_wing_R'] = w_r
    parts_data['body_wing_L'] = w_l

    # 2. Back hair vs Twin Braids
    # Center flowing back hair occupies roughly x in [295..569] above y=580,
    # while the two thick braids curve outward past the shoulder diagonal lines.
    # Let's define smooth diagonal boundary lines separating outer braids from center back hair:
    # Right braid (viewer's left): x < 345 - (y - 250) * 0.28 for y >= 220
    # Left braid (viewer's right): x > 519 + (y - 250) * 0.28 for y >= 220
    # Wait: let's check actual back_hair_src width at y=280, 350, 450, 550:
    # In sheet_back_hair_braids.png, the center hair is inside x=[275..589], y<=615,
    # and the braids branch out around x=315 (left) / x=549 (right) starting at y=230!
    braid_r_edge = 335.0 - np.clip(yy - 240.0, 0.0, 260.0) * 0.24
    braid_l_edge = 529.0 + np.clip(yy - 240.0, 0.0, 260.0) * 0.24
    in_y_braid = smoothstep(225.0, 260.0, yy)
    mask_twin_r = (1.0 - smoothstep(braid_r_edge - 8.0, braid_r_edge + 8.0, xx)) * in_y_braid
    mask_twin_l = smoothstep(braid_l_edge - 8.0, braid_l_edge + 8.0, xx) * in_y_braid
    # Keep slightly more overlap on back_hair so swaying braids never expose gaps
    mask_back = np.clip(1.0 - np.maximum(
        (1.0 - smoothstep(braid_r_edge - 16.0, braid_r_edge, xx)) * in_y_braid,
        smoothstep(braid_l_edge, braid_l_edge + 16.0, xx) * in_y_braid
    ), 0.0, 1.0)
    # Also exclude anything below y=630 from center back_hair (those are braid ends)
    mask_back *= (1.0 - smoothstep(615.0, 635.0, yy))

    bh = back_hair_src.copy()
    bh[:, :, 3] *= mask_back
    tw_r = back_hair_src.copy()
    tw_r[:, :, 3] *= mask_twin_r
    tw_l = back_hair_src.copy()
    tw_l[:, :, 3] *= mask_twin_l
    parts_data['back_hair'] = bh
    parts_data['twintail_R'] = tw_r
    parts_data['twintail_L'] = tw_l

    # 3. Back Mint Overskirt & Gold Tassels
    parts_data['skirt_back'] = skirt_back_src.copy()

    # 4. Arms (clean split at x=432)
    arm_r = arms_src.copy()
    arm_r[:, 432:, 3] = 0
    arm_l = arms_src.copy()
    arm_l[:, :432, 3] = 0
    parts_data['arm_R'] = arm_r
    parts_data['arm_L'] = arm_l

    # 5. Body inner + upward neck extension (+20px into jawline so head tilts never gap!)
    body = body_src.copy()
    # Find top solid neck row around y=244 where full neck width exists
    ref_y = 246
    for y in range(214, ref_y):
        # Copy row ref_y upward, tapering slightly inward at top so it hides inside chin
        row = body_src[ref_y].copy()
        # Keep only pixels where original body_src is transparent or semi-transparent
        orig_a = body[y, :, 3] / 255.0
        # Slight upward fade at very top 214..220
        top_fade = float(np.clip((y - 213.0) / 6.0, 0.0, 1.0))
        row[:, 3] *= top_fade
        # Composite original body row over extended neck row
        ext_a = row[:, 3] / 255.0
        out_a = orig_a + ext_a * (1.0 - orig_a)
        valid = out_a > 1e-5
        for c in range(3):
            body[y, valid, c] = (
                body[y, valid, c] * orig_a[valid] + row[valid, c] * ext_a[valid] * (1.0 - orig_a[valid])
            ) / out_a[valid]
        body[y, :, 3] = out_a * 255.0
    parts_data['body_inner'] = body

    # 6. Dynamic Neck Shadow (warm peach-brown elliptical shadow under chin, clipped to body_inner)
    ns = empty_layer()
    dx = (xx - 432.0) / 22.0
    dy = (yy - 246.0) / 14.0
    d2 = dx * dx + dy * dy
    ns_a = np.clip(1.0 - d2, 0.0, 1.0) ** 1.4 * 0.42 * 255.0
    ns[:, :, 0] = 175.0
    ns[:, :, 1] = 115.0
    ns[:, :, 2] = 100.0
    ns[:, :, 3] = ns_a
    parts_data['neck_shadow'] = ns

    # 7. Front White Petal Skirt & Pink Chest Ribbon
    parts_data['skirt_pleated'] = skirt_front_src.copy()
    parts_data['waist_ribbon'] = ribbon_src.copy()

    # 8. Ears (delicately extracted from master_front where visible beside jawline, extended slightly inward)
    def extract_ear(is_left):
        ear = empty_layer()
        if not is_left:
            # Right ear (viewer's left): x in [376..391], y in [190..211]
            cx, cy = 383.5, 200.5
            x0, x1 = 376, 392
        else:
            # Left ear (viewer's right): x in [473..488], y in [190..211]
            cx, cy = 480.5, 200.5
            x0, x1 = 472, 488
        y0, y1 = 190, 211
        sub = master[y0:y1, x0:x1]
        # Skin / dark-outline pixels (exclude green hair: g > r + 8)
        r, g, b, a = sub[:, :, 0], sub[:, :, 1], sub[:, :, 2], sub[:, :, 3]
        not_green = (g <= r + 4) & (a > 20)
        # Keep within soft ellipse around ear
        ey, ex = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        ell = ((ex - cx) / 7.5) ** 2 + ((ey - cy) / 9.5) ** 2
        m = not_green & (ell <= 1.0)
        ear[y0:y1, x0:x1][m] = sub[m]
        # Fill tiny inner ear connection so yaw never exposes a gap between ear and face_base
        inner_x = (ex >= 384) if not is_left else (ex <= 480)
        fill_m = inner_x & (ell <= 0.72) & (~m)
        ear[y0:y1, x0:x1, 0][fill_m] = 247.0
        ear[y0:y1, x0:x1, 1][fill_m] = 225.0
        ear[y0:y1, x0:x1, 2][fill_m] = 212.0
        ear[y0:y1, x0:x1, 3][fill_m] = 255.0
        return ear

    parts_data['ear_R'] = extract_ear(False)
    parts_data['ear_L'] = extract_ear(True)

    # 9. Clean earless, featureless Face Base
    parts_data['face_base'] = face_clean.copy()

    # Helper: difference between an expression/master sheet and clean face skin
    def face_diff(src, box):
        x0, y0, x1, y1 = box
        s = src[y0:y1, x0:x1]
        f = face_clean[y0:y1, x0:x1]
        # RGB distance from clean skin
        dr = s[:, :, 0] - f[:, :, 0]
        dg = s[:, :, 1] - f[:, :, 1]
        db = s[:, :, 2] - f[:, :, 2]
        dist = np.sqrt(dr * dr + dg * dg + db * db)
        return s, f, dist

    # 10. Blush (from expr_happy_open.png minus face_clean on cheeks)
    blush = empty_layer()
    for (cx, cy) in [(406.0, 203.0), (458.0, 203.0)]:
        # Soft rosy blush + anime diagonal blush hatch from expr_happy
        x0, x1, y0, y1 = int(cx - 16), int(cx + 16), int(cy - 8), int(cy + 8)
        s, f, dist = face_diff(expr_happy, (x0, y0, x1, y1))
        by, bx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        ell = ((bx - cx) / 15.0) ** 2 + ((by - cy) / 7.5) ** 2
        w_ell = np.clip(1.0 - ell, 0.0, 1.0)
        # Redness increase relative to clean skin
        red_shift = np.clip((f[:, :, 1] - s[:, :, 1]) * 0.7 + (f[:, :, 2] - s[:, :, 2]) * 0.5, 0.0, 80.0)
        alpha = np.clip(red_shift * 3.8 * w_ell, 0.0, 210.0)
        blush[y0:y1, x0:x1, 0] = 242.0
        blush[y0:y1, x0:x1, 1] = 148.0
        blush[y0:y1, x0:x1, 2] = 145.0
        blush[y0:y1, x0:x1, 3] = np.maximum(blush[y0:y1, x0:x1, 3], alpha)
    parts_data['blush'] = blush

    # 11. Nose (extracted directly from master_front.png around 432, 207)
    nose = empty_layer()
    nx0, ny0, nx1, ny1 = 427, 202, 437, 213
    s, f, dist = face_diff(master, (nx0, ny0, nx1, ny1))
    na = smoothstep(8.0, 28.0, dist) * 255.0
    nose[ny0:ny1, nx0:nx1, :3] = s[:, :, :3]
    nose[ny0:ny1, nx0:nx1, 3] = na
    parts_data['nose'] = nose

    # 12. 7-Layer Jelly Eyes (Right = viewer's left, Left = viewer's right)
    def extract_eye(side):
        is_left = (side == 'L')
        # Viewer's left (R): cx=407, cy=189; Viewer's right (L): cx=457, cy=189
        cx = 457.0 if is_left else 407.0
        cy = 189.0
        icx = 456.0 if is_left else 408.0
        icy = 190.0
        x0, x1 = (440, 476) if is_left else (388, 424)
        y0, y1 = 176, 202
        ey, ex = np.mgrid[y0:y1, x0:x1].astype(np.float32)

        s, f, dist = face_diff(master, (x0, y0, x1, y1))
        r, g, b = s[:, :, 0], s[:, :, 1], s[:, :, 2]
        lum = 0.299 * r + 0.587 * g + 0.114 * b

        # Exclude green hair pixels that might encroach at far outer corner
        # Hair green has g > r + 10 and lum < 195
        # Note: iris is pale yellow-green (r ~ 210, g ~ 220, b ~ 140), so r > 140 and b < g - 25!
        # Hair is sage green (r ~ 100..150, g ~ 135..175, b ~ 95..135) -> g > r + 15 and b > r - 15
        hair_mask = (front_hair_src[y0:y1, x0:x1, 3] > 80)

        # (a) Sclera (clean white eye socket shape, filled smoothly behind iris so gaze never gaps)
        sclera = empty_layer()
        # Eye opening ellipse matching master_front's almond eye shape
        dx_s = (ex - cx) / 14.0
        dy_s = (ey - (cy + 1.0)) / 7.2
        s_dist = np.sqrt(dx_s * dx_s + dy_s * dy_s)
        sclera_a = (1.0 - smoothstep(0.82, 1.02, s_dist)) * 255.0
        # Slight cool-lavender upper sclera shadow under upper lashes
        shadow_t = smoothstep(cy - 6.0, cy - 1.0, ey)
        sclera[y0:y1, x0:x1, 0] = 228.0 + 25.0 * shadow_t
        sclera[y0:y1, x0:x1, 1] = 225.0 + 27.0 * shadow_t
        sclera[y0:y1, x0:x1, 2] = 232.0 + 20.0 * shadow_t
        sclera[y0:y1, x0:x1, 3] = sclera_a

        # (b) Iris (exact pale yellow-green anime iris from master_front, centered at icx, icy)
        iris = empty_layer()
        dx_i = (ex - icx) / 7.8
        dy_i = (ey - icy) / 8.2
        i_dist = np.sqrt(dx_i * dx_i + dy_i * dy_i)
        # Keep pixels inside iris circle from master_front, inpainting pure-white specular highlights
        # so highlight_main and highlight_sub can bounce independently!
        iris_a = (1.0 - smoothstep(0.84, 1.02, i_dist)) * 255.0
        iris_rgb = s[:, :, :3].copy()
        # Where master has bright white specular dot inside iris (lum > 240 and b > 225), replace with soft yellow-green iris tint
        spec_mask = (lum > 236) & (b > 215) & (i_dist < 0.9)
        iris_rgb[spec_mask] = np.array([216.0, 224.0, 152.0])
        # Also if top of iris was slightly occluded by upper lash in master, extend warm olive-green top rim
        upper_occl = (ey < icy - 3.5) & (lum < 95) & (i_dist < 0.92)
        iris_rgb[upper_occl] = np.array([115.0, 122.0, 74.0])
        iris[y0:y1, x0:x1, :3] = iris_rgb
        iris[y0:y1, x0:x1, 3] = iris_a

        # (c) Dual glossy highlights (main upper-left + sub lower-right)
        hl_main = empty_layer()
        hl_sub = empty_layer()
        # Main highlight: crisp white oval at upper-left of iris
        m_hx = icx - 3.0
        m_hy = icy - 2.6
        md = np.sqrt(((ex - m_hx) / 2.3) ** 2 + ((ey - m_hy) / 2.0) ** 2)
        hl_main[y0:y1, x0:x1, :3] = 255.0
        hl_main[y0:y1, x0:x1, 3] = (1.0 - smoothstep(0.55, 1.05, md)) * 245.0

        # Sub highlight: tiny warm-white dot at lower-right of iris
        s_hx = icx + 2.8
        s_hy = icy + 3.0
        sd = np.sqrt(((ex - s_hx) / 1.5) ** 2 + ((ey - s_hy) / 1.4) ** 2)
        hl_sub[y0:y1, x0:x1, :3] = np.array([255.0, 255.0, 238.0])
        hl_sub[y0:y1, x0:x1, 3] = (1.0 - smoothstep(0.5, 1.05, sd)) * 220.0

        # (d) Starry eye overlay (directly from expr_pout_starry.png minus master_front.png!)
        starry = empty_layer()
        sp = expr_pout[y0:y1, x0:x1]
        # Bright golden-white pixels added in expr_pout inside the iris
        bright_gain = (0.299 * (sp[:, :, 0] - r) + 0.587 * (sp[:, :, 1] - g) + 0.114 * (sp[:, :, 2] - b))
        star_a = smoothstep(24.0, 62.0, bright_gain) * (1.0 - smoothstep(0.72, 0.96, i_dist)) * 255.0
        # Also include the core bright star pixels in expr_pout
        sp_lum = 0.299 * sp[:, :, 0] + 0.587 * sp[:, :, 1] + 0.114 * sp[:, :, 2]
        core_star = smoothstep(236.0, 253.0, sp_lum) * (1.0 - smoothstep(0.45, 0.78, i_dist)) * 255.0
        starry[y0:y1, x0:x1, 0] = 255.0
        starry[y0:y1, x0:x1, 1] = 252.0
        starry[y0:y1, x0:x1, 2] = 215.0
        starry[y0:y1, x0:x1, 3] = np.maximum(star_a, core_star)

        # (e) Upper lashes, lower lashes, and eyelid crease from master_front dark lineart
        # Dark eye lineart: significantly darker than face skin & not hair
        darkness = (0.299 * f[:, :, 0] + 0.587 * f[:, :, 1] + 0.114 * f[:, :, 2]) - lum
        # Exclude iris interior (where i_dist < 0.85 and ey > cy - 2.5 and ey < cy + 6.5)
        not_iris_interior = ~((i_dist < 0.86) & (ey > cy - 2.2) & (ey < cy + 6.0))
        line_a = smoothstep(26.0, 82.0, darkness) * (~hair_mask).astype(np.float32) * not_iris_interior.astype(np.float32)

        # Crease: y in [176..182.5] above upper lash
        crease = empty_layer()
        crease_band = (1.0 - smoothstep(181.5, 183.0, ey)) * smoothstep(177.0, 178.5, ey)
        crease_x = 1.0 - smoothstep(11.0, 15.0, np.abs(ex - cx))
        crease[y0:y1, x0:x1, :3] = s[:, :, :3]
        crease[y0:y1, x0:x1, 3] = line_a * crease_band * crease_x * 255.0

        # Upper lashes: y in [181..191]
        lashes_u = empty_layer()
        ul_band = smoothstep(181.0, 182.5, ey) * (1.0 - smoothstep(190.0, 193.0, ey))
        lashes_u[y0:y1, x0:x1, :3] = s[:, :, :3]
        lashes_u[y0:y1, x0:x1, 3] = line_a * ul_band * 255.0

        # Lower lashes: y in [194..201]
        lashes_l = empty_layer()
        ll_band = smoothstep(193.5, 195.0, ey) * (1.0 - smoothstep(199.5, 201.5, ey))
        ll_x = 1.0 - smoothstep(11.0, 15.5, np.abs(ex - cx))
        lashes_l[y0:y1, x0:x1, :3] = s[:, :, :3]
        lashes_l[y0:y1, x0:x1, 3] = line_a * ll_band * ll_x * 255.0

        # (f) Closed happy eye (directly from expr_happy_open.png minus face_clean!)
        closed = empty_layer()
        sh, fh, hdist = face_diff(expr_happy, (x0, y0, x1, y1))
        h_lum = 0.299 * sh[:, :, 0] + 0.587 * sh[:, :, 1] + 0.114 * sh[:, :, 2]
        f_lum = 0.299 * fh[:, :, 0] + 0.587 * fh[:, :, 1] + 0.114 * fh[:, :, 2]
        h_dark = f_lum - h_lum
        closed_band = smoothstep(182.0, 184.0, ey) * (1.0 - smoothstep(194.0, 197.0, ey))
        closed_a = smoothstep(22.0, 72.0, h_dark) * (~hair_mask).astype(np.float32) * closed_band * 255.0
        closed[y0:y1, x0:x1, :3] = sh[:, :, :3]
        closed[y0:y1, x0:x1, 3] = closed_a

        parts_data[f'eye_{side}_sclera'] = sclera
        parts_data[f'eye_{side}_iris'] = iris
        parts_data[f'eye_{side}_highlight_sub'] = hl_sub
        parts_data[f'eye_{side}_highlight_main'] = hl_main
        parts_data[f'eye_{side}_starry'] = starry
        parts_data[f'eye_{side}_lashes_lower'] = lashes_l
        parts_data[f'eye_{side}_lashes_upper'] = lashes_u
        parts_data[f'eye_{side}_crease'] = crease
        parts_data[f'eye_{side}_closed'] = closed

    extract_eye('R')
    extract_eye('L')

    # 13. 5-Layer AIUEO/VBridger Mouth (extracted directly from master, expr_happy, expr_pout!)
    # (a) Closed mouth (master_front minus face_clean)
    m_closed = empty_layer()
    mx0, my0, mx1, my1 = 418, 217, 446, 228
    s, f, dist = face_diff(master, (mx0, my0, mx1, my1))
    m_closed[my0:my1, mx0:mx1, :3] = s[:, :, :3]
    m_closed[my0:my1, mx0:mx1, 3] = smoothstep(14.0, 42.0, dist) * 255.0
    parts_data['mouth_closed'] = m_closed

    # (b) Pout 'O' mouth (expr_pout_starry minus face_clean)
    m_pout = empty_layer()
    px0, py0, px1, py1 = 423, 215, 441, 232
    s, f, dist = face_diff(expr_pout, (px0, py0, px1, py1))
    m_pout[py0:py1, px0:px1, :3] = s[:, :, :3]
    m_pout[py0:py1, px0:px1, 3] = smoothstep(14.0, 40.0, dist) * 255.0
    parts_data['mouth_pout'] = m_pout

    # (c) Open mouth kit from expr_happy_open.png (x: 416..448, y: 214..234)
    ox0, oy0, ox1, oy1 = 416, 214, 448, 234
    s, f, dist = face_diff(expr_happy, (ox0, oy0, ox1, oy1))
    om_a = smoothstep(18.0, 48.0, dist)
    r, g, b = s[:, :, 0], s[:, :, 1], s[:, :, 2]
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    my, mx = np.mgrid[oy0:oy1, ox0:ox1].astype(np.float32)

    # Mouth cavity (entire open mouth interior filled with deep rose-burgundy so Stencil masks teeth & tongue)
    m_cavity = empty_layer()
    m_cavity[oy0:oy1, ox0:ox1, 0] = 152.0
    m_cavity[oy0:oy1, ox0:ox1, 1] = 74.0
    m_cavity[oy0:oy1, ox0:ox1, 2] = 82.0
    m_cavity[oy0:oy1, ox0:ox1, 3] = om_a * 255.0

    # Upper teeth (bright white-cream bar at top of open mouth, y <= 221)
    m_teeth = empty_layer()
    teeth_m = om_a * smoothstep(200.0, 230.0, lum) * (1.0 - smoothstep(220.0, 222.5, my))
    m_teeth[oy0:oy1, ox0:ox1, 0] = 254.0
    m_teeth[oy0:oy1, ox0:ox1, 1] = 250.0
    m_teeth[oy0:oy1, ox0:ox1, 2] = 250.0
    m_teeth[oy0:oy1, ox0:ox1, 3] = teeth_m * 255.0

    # Tongue (soft warm pink lower interior, y >= 220)
    m_tongue = empty_layer()
    tongue_m = om_a * smoothstep(219.0, 222.0, my) * smoothstep(140.0, 185.0, r)
    m_tongue[oy0:oy1, ox0:ox1, 0] = np.clip(r * 1.02, 0, 255)
    m_tongue[oy0:oy1, ox0:ox1, 1] = np.clip(g * 0.98, 0, 255)
    m_tongue[oy0:oy1, ox0:ox1, 2] = np.clip(b * 0.98, 0, 255)
    m_tongue[oy0:oy1, ox0:ox1, 3] = tongue_m * 255.0

    # Open lip outline (dark rim around open mouth)
    m_lip = empty_layer()
    lip_m = om_a * (1.0 - smoothstep(130.0, 175.0, lum))
    m_lip[oy0:oy1, ox0:ox1, :3] = s[:, :, :3]
    m_lip[oy0:oy1, ox0:ox1, 3] = lip_m * 255.0

    parts_data['mouth_cavity'] = m_cavity
    parts_data['mouth_tongue'] = m_tongue
    parts_data['mouth_teeth'] = m_teeth
    parts_data['mouth_lip_open'] = m_lip

    # 14. Eyebrows (brow_R, brow_L — extracted cleanly from master_front minus face_clean, excluding front hair)
    for side, (bx0, bx1) in [('R', (394, 424)), ('L', (440, 470))]:
        brow = empty_layer()
        by0, by1 = 166, 178
        s, f, dist = face_diff(master, (bx0, by0, bx1, by1))
        hair_m = front_hair_src[by0:by1, bx0:bx1, 3] > 120
        ba = smoothstep(18.0, 52.0, dist) * (~hair_m).astype(np.float32) * 255.0
        brow[by0:by1, bx0:bx1, :3] = s[:, :, :3]
        brow[by0:by1, bx0:bx1, 3] = ba
        parts_data[f'brow_{side}'] = brow

    # 15. Front Hair Split: headdress_roses, hair_bangs, hair_side_R, hair_side_L
    fh = front_hair_src.copy()
    fh_r, fh_g, fh_b, fh_a = fh[:, :, 0], fh[:, :, 1], fh[:, :, 2], fh[:, :, 3]
    # Pink rose cluster on upper-right of head (viewer's right: x >= 450, y <= 186)
    rose_region = (xx >= 452) & (yy <= 185) & (fh_a > 10)
    # Pink petals have r > g + 14; dilate slightly by 2px to include dark rose lineart
    pink_core = rose_region & (fh_r > fh_g + 12)
    pink_im = Image.fromarray((pink_core.astype(np.uint8) * 255)).filter(ImageFilter.MaxFilter(5))
    rose_mask = (np.array(pink_im) > 127) & rose_region

    headdress = empty_layer()
    headdress[rose_mask] = fh[rose_mask]
    parts_data['headdress_roses'] = headdress

    # Remove rose cluster from hair_bangs (keep tiny overlap behind rose edges)
    hair_no_rose = fh.copy()
    hair_no_rose[pink_core, 3] = 0.0

    # Split hair_bangs (crown + forehead bangs) vs hair_side_R (viewer's left + thin front braid) vs hair_side_L (viewer's right)
    # Bangs sit above y=214 (with smooth feather 196..214); side locks sit below y=188 (with smooth feather 188..206)
    # Center bangs tips extend down to y=206 near x in [385..479]
    bangs_mask = 1.0 - smoothstep(196.0, 214.0, yy)
    side_mask = smoothstep(186.0, 204.0, yy)

    h_bangs = hair_no_rose.copy()
    h_bangs[:, :, 3] *= bangs_mask

    h_side_r = hair_no_rose.copy()
    h_side_r[:, :, 3] *= side_mask * (1.0 - smoothstep(428.0, 436.0, xx))

    h_side_l = hair_no_rose.copy()
    h_side_l[:, :, 3] *= side_mask * smoothstep(428.0, 436.0, xx)

    parts_data['hair_bangs'] = h_bangs
    parts_data['hair_side_R'] = h_side_r
    parts_data['hair_side_L'] = h_side_l

    # 16. Avatar portrait (256x256 square crop of face & rose crown from master_front)
    av_box = (310, 82, 554, 326)  # 244x244 centered on face (432, 204)
    av_crop = Image.fromarray(np.clip(np.round(master[av_box[1]:av_box[3], av_box[0]:av_box[2]]), 0, 255).astype(np.uint8), 'RGBA')
    av_bg = Image.new('RGBA', av_crop.size, (238, 248, 240, 255))
    av_bg.alpha_composite(av_crop)
    av_bg.resize((256, 256), Image.Resampling.LANCZOS).save(os.path.join(OUT_DIR, 'avatar.png'), 'PNG')

    # 17. Assemble 47-part Commercial Schema-2 rig.json
    # Every part has exact canvas-pixel pivot, meshCols, meshRows, zIndex (0..46), and bounds!
    SPECS = [
        # (id, name, nameZh, group, zIndex, pivot, cols, rows, visible, opacity)
        ('body_wing_R', 'Right Fairy Wing', '右淡金羽翼', 'body', 0, [410.0, 285.0], 12, 10, True, 1),
        ('body_wing_L', 'Left Fairy Wing', '左淡金羽翼', 'body', 1, [454.0, 285.0], 12, 10, True, 1),
        ('back_hair', 'Back Hair (3-Step)', '后发（三段摆锤）', 'hair', 2, [432.0, 175.0], 16, 14, True, 1),
        ('twintail_R', 'Right Twin Braid', '右长麻花辫', 'hair', 3, [335.0, 265.0], 10, 16, True, 1),
        ('twintail_L', 'Left Twin Braid', '左长麻花辫', 'hair', 4, [529.0, 265.0], 10, 16, True, 1),
        ('skirt_back', 'Mint Leaf Overskirt', '薄荷叶瓣后裙摆与流苏', 'body', 5, [432.0, 420.0], 16, 14, True, 1),
        ('body_inner', 'Body, Extended Neck & Stockings', '躯干、延伸颈与白丝高跟', 'body', 6, [432.0, 470.0], 16, 36, True, 1),
        ('neck_shadow', 'Neck Shadow', '颈部动态阴影', 'body', 7, [432.0, 245.0], 6, 4, True, 1),
        ('arm_R', 'Right Arm & Leaf Sleeve', '右臂与绿叶玫瑰袖', 'body', 8, [365.0, 288.0], 10, 14, True, 1),
        ('arm_L', 'Left Arm & Leaf Sleeve', '左臂与绿叶玫瑰袖', 'body', 9, [499.0, 288.0], 10, 14, True, 1),
        ('skirt_pleated', 'White Petal Front Skirt', '白色花瓣四叶草前裙摆', 'body', 10, [432.0, 435.0], 16, 14, True, 1),
        ('waist_ribbon', 'Pink Chest Ribbon Bow', '胸前粉色丝带蝴蝶结', 'accessory', 11, [432.0, 405.0], 8, 12, True, 1),
        ('ear_R', 'Right Ear', '右耳', 'head', 12, [384.0, 200.0], 4, 4, True, 1),
        ('ear_L', 'Left Ear', '左耳', 'head', 13, [480.0, 200.0], 4, 4, True, 1),
        ('face_base', 'Face Base', '洁净脸底', 'head', 14, [432.0, 195.0], 14, 14, True, 1),
        ('blush', 'Cheek Blush', '脸颊红晕', 'face', 15, [432.0, 203.0], 8, 4, True, 0),
        ('nose', 'Nose', '鼻尖', 'face', 16, [432.0, 207.0], 2, 2, True, 1),
        ('eye_R_sclera', 'Right Sclera', '右眼白（蒙版）', 'face', 17, [407.0, 189.0], 8, 4, True, 1),
        ('eye_L_sclera', 'Left Sclera', '左眼白（蒙版）', 'face', 18, [457.0, 189.0], 8, 4, True, 1),
        ('eye_R_iris', 'Right Iris', '右浅绿虹膜', 'face', 19, [408.0, 190.0], 6, 6, True, 1),
        ('eye_L_iris', 'Left Iris', '左浅绿虹膜', 'face', 20, [456.0, 190.0], 6, 6, True, 1),
        ('eye_R_highlight_sub', 'Right Eye Sub Highlight', '右眼副高光', 'face', 21, [410.8, 193.0], 4, 4, True, 1),
        ('eye_L_highlight_sub', 'Left Eye Sub Highlight', '左眼副高光', 'face', 22, [458.8, 193.0], 4, 4, True, 1),
        ('eye_R_highlight_main', 'Right Eye Main Highlight', '右眼主高光', 'face', 23, [405.0, 187.4], 4, 4, True, 1),
        ('eye_L_highlight_main', 'Left Eye Main Highlight', '左眼主高光', 'face', 24, [453.0, 187.4], 4, 4, True, 1),
        ('eye_R_starry', 'Right Starry Eye', '右星星眼特效', 'face', 25, [408.0, 190.0], 4, 4, True, 0),
        ('eye_L_starry', 'Left Starry Eye', '左星星眼特效', 'face', 26, [456.0, 190.0], 4, 4, True, 0),
        ('eye_R_lashes_lower', 'Right Lower Lashes', '右下睫毛', 'face', 27, [407.0, 196.5], 6, 2, True, 1),
        ('eye_L_lashes_lower', 'Left Lower Lashes', '左下睫毛', 'face', 28, [457.0, 196.5], 6, 2, True, 1),
        ('eye_R_lashes_upper', 'Right Upper Lashes', '右上睫毛（透眼）', 'face', 29, [407.0, 185.0], 8, 4, True, 1),
        ('eye_L_lashes_upper', 'Left Upper Lashes', '左上睫毛（透眼）', 'face', 30, [457.0, 185.0], 8, 4, True, 1),
        ('eye_R_crease', 'Right Eyelid Crease', '右双眼皮褶', 'face', 31, [407.0, 180.0], 6, 2, True, 1),
        ('eye_L_crease', 'Left Eyelid Crease', '左双眼皮褶', 'face', 32, [457.0, 180.0], 6, 2, True, 1),
        ('eye_R_closed', 'Right Closed Eye', '右闭眼弧线', 'face', 33, [407.0, 189.0], 8, 4, True, 0),
        ('eye_L_closed', 'Left Closed Eye', '左闭眼弧线', 'face', 34, [457.0, 189.0], 8, 4, True, 0),
        ('mouth_cavity', 'Mouth Cavity', '口腔底（蒙版）', 'face', 35, [432.0, 222.0], 8, 6, True, 0),
        ('mouth_tongue', 'Mouth Tongue', '舌头', 'face', 36, [432.0, 225.0], 6, 4, True, 0),
        ('mouth_teeth', 'Mouth Teeth', '上排牙齿', 'face', 37, [432.0, 218.5], 6, 2, True, 0),
        ('mouth_lip_open', 'Open Mouth Lips', '张口唇线', 'face', 38, [432.0, 222.0], 8, 6, True, 0),
        ('mouth_pout', 'Pout O-Mouth', '嘟嘴 O 型口', 'face', 39, [432.0, 223.0], 8, 4, True, 0),
        ('mouth_closed', 'Closed Smile Mouth', '闭口微笑', 'face', 40, [432.0, 222.0], 8, 4, True, 1),
        ('brow_R', 'Right Eyebrow', '右眉（透眉）', 'face', 41, [408.0, 172.0], 8, 2, True, 1),
        ('brow_L', 'Left Eyebrow', '左眉（透眉）', 'face', 42, [456.0, 172.0], 8, 2, True, 1),
        ('hair_side_R', 'Right Side Lock & Chest Braid', '右侧发与胸前细辫', 'hair', 43, [378.0, 195.0], 10, 14, True, 1),
        ('hair_side_L', 'Left Side Lock', '左侧发', 'hair', 44, [486.0, 195.0], 10, 14, True, 1),
        ('hair_bangs', 'Front Bangs & Crown', '前刘海与顶发', 'hair', 45, [432.0, 130.0], 14, 12, True, 1),
        ('headdress_roses', 'Pink Rose Cluster', '粉色玫瑰头饰', 'accessory', 46, [480.0, 142.0], 8, 8, True, 1),
    ]

    rig_parts = []
    for (pid, name, name_zh, group, z, pivot, cols, rows, visible, opacity) in SPECS:
        bounds = save_cropped_part(parts_data[pid], pid)
        rig_parts.append({
            'id': pid,
            'name': name,
            'nameZh': name_zh,
            'group': group,
            'zIndex': z,
            'pivot': pivot,
            'meshCols': cols,
            'meshRows': rows,
            'src': f'./characters/idunn/parts/{pid}.png',
            'bounds': bounds,
            'visible': visible,
            'opacity': opacity,
        })

    rig = {
        'schema': 2,
        'modelName': '伊登 Idunn · Commercial NB3 Live2D (47 Parts)',
        'version': '1.0.0-nb3-native-rgba',
        'canvasWidth': W,
        'canvasHeight': H,
        'headPivot': [432.0, 244.0],
        'neckPivot': [432.0, 266.0],
        'eyeLCenter': [457.0, 189.0],
        'eyeRCenter': [407.0, 189.0],
        'mouthCenter': [432.0, 222.0],
        'bust': {'left': [456, 338], 'right': [408, 338], 'radius': [28, 30], 'amount': 0.55},
        'parts': rig_parts,
    }

    with open(os.path.join(OUT_DIR, 'rig.json'), 'w', encoding='utf-8') as f:
        json.dump(rig, f, indent=2, ensure_ascii=False)

    # 18. Sanity Composite Check (Neutral + Happy Open + Starry Pout)
    def compose_parts(override_opacity=None):
        override_opacity = override_opacity or {}
        canvas = np.zeros((H, W, 4), dtype=np.float32)
        canvas[:, :, :3] = 245.0
        canvas[:, :, 3] = 255.0
        for p in sorted(rig_parts, key=lambda x: x['zIndex']):
            op = override_opacity.get(p['id'], p['opacity'])
            if op <= 0:
                continue
            layer = parts_data[p['id']].copy()
            layer[:, :, 3] *= op
            canvas = alpha_over(canvas, layer)
        return Image.fromarray(np.clip(np.round(canvas[:, :, :3]), 0, 255).astype(np.uint8), 'RGB')

    neutral_im = compose_parts()
    happy_im = compose_parts({
        'blush': 0.85,
        'eye_R_sclera': 0, 'eye_L_sclera': 0,
        'eye_R_iris': 0, 'eye_L_iris': 0,
        'eye_R_highlight_main': 0, 'eye_L_highlight_main': 0,
        'eye_R_highlight_sub': 0, 'eye_L_highlight_sub': 0,
        'eye_R_lashes_upper': 0, 'eye_L_lashes_upper': 0,
        'eye_R_lashes_lower': 0, 'eye_L_lashes_lower': 0,
        'eye_R_crease': 0, 'eye_L_crease': 0,
        'eye_R_closed': 1, 'eye_L_closed': 1,
        'mouth_closed': 0,
        'mouth_cavity': 1, 'mouth_teeth': 1, 'mouth_tongue': 1, 'mouth_lip_open': 1,
    })
    starry_im = compose_parts({
        'eye_R_starry': 1, 'eye_L_starry': 1,
        'mouth_closed': 0, 'mouth_pout': 1,
    })

    # Full-body neutral comparison: Master vs Reconstructed 47-part Neutral
    sbs = Image.new('RGB', (W * 2, H), (245, 245, 250))
    m_bg = Image.new('RGBA', (W, H), (245, 245, 250, 255))
    m_bg.alpha_composite(Image.open(os.path.join(SRC_DIR, 'master_front.png')).convert('RGBA'))
    sbs.paste(m_bg.convert('RGB'), (0, 0))
    sbs.paste(neutral_im, (W, 0))
    sbs.save(os.path.join(SANITY_DIR, 'rig_sanity_full.png'))

    # Zoomed 4-way face comparison: Master | Reconstructed Neutral | Reconstructed Happy | Reconstructed Starry Pout
    fbox = (365, 118, 499, 258)
    fw, fh_box = fbox[2] - fbox[0], fbox[3] - fbox[1]
    face_sbs = Image.new('RGB', (fw * 3 * 4, fh_box * 3), (245, 245, 250))
    for i, im in enumerate([m_bg.convert('RGB'), neutral_im, happy_im, starry_im]):
        crop = im.crop(fbox).resize((fw * 3, fh_box * 3), Image.Resampling.NEAREST)
        face_sbs.paste(crop, (i * fw * 3, 0))
    face_sbs.save(os.path.join(SANITY_DIR, 'rig_sanity_faces.png'))
    print(f'Successfully extracted {len(rig_parts)} parts + rig.json + avatar.png!')


if __name__ == '__main__':
    main()
