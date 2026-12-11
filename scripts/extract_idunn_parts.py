#!/usr/bin/env python3
"""
Deterministic 49-part Nano Banana 3 Live2D extractor for the Idunn character pack.
Includes:
- Independent separated eye_R_pupil / eye_L_pupil with cleanly inpainted radial iris
  so gaze parallax & liquid Eye Jelly physics never show ghosting or glued pupils.
- Connected-component stray-pixel ("边角料") scrubbing on every single part.
- Unbroken eyelid creases, continuous brows (for 透眉), solid upper teeth,
  crown hair inpainted behind headdress_roses, and single-component twin braids.
"""
import json
import os
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
SRC_DIR = os.path.join(REPO_ROOT, 'assets-src', 'idunn')
OUT_DIR = os.path.join(REPO_ROOT, 'public', 'characters', 'idunn')
PARTS_DIR = os.path.join(OUT_DIR, 'parts')
INTER_DIR = '/working_dir/c_89df55c94b5b7049/artifacts/file_generation/ttl=63d/intermediate'

W, H = 864, 1152
PAD = 8

os.makedirs(PARTS_DIR, exist_ok=True)
os.makedirs(INTER_DIR, exist_ok=True)


def load_rgba(name):
    im = Image.open(os.path.join(SRC_DIR, name)).convert('RGBA')
    assert im.size == (W, H), f'{name} size {im.size} != {(W, H)}'
    return np.array(im, dtype=np.float32)


def empty_layer():
    return np.zeros((H, W, 4), dtype=np.float32)


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0 + 1e-6), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def keep_top_components(arr, max_components=1, min_area=1, alpha_thresh=8):
    """Remove stray disconnected pixel islands ('边角料') while keeping anti-aliased borders."""
    out = arr.copy()
    mask = out[:, :, 3] > alpha_thresh
    h, w = mask.shape
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return out
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    sub = mask[y0:y1, x0:x1]
    sh, sw = sub.shape
    labels = np.zeros((sh, sw), dtype=np.int32)
    comp_sizes = []
    cur = 0
    for r in range(sh):
        for c in range(sw):
            if sub[r, c] and labels[r, c] == 0:
                cur += 1
                stack = [(r, c)]
                labels[r, c] = cur
                cnt = 0
                while stack:
                    cr, cc = stack.pop()
                    cnt += 1
                    for dr in (-1, 0, 1):
                        nr = cr + dr
                        if nr < 0 or nr >= sh:
                            continue
                        for dc in (-1, 0, 1):
                            nc = cc + dc
                            if nc < 0 or nc >= sw:
                                continue
                            if sub[nr, nc] and labels[nr, nc] == 0:
                                labels[nr, nc] = cur
                                stack.append((nr, nc))
                comp_sizes.append((cnt, cur))
    comp_sizes.sort(reverse=True)
    keep_ids = set(
        cid for cnt, cid in comp_sizes[:max_components] if cnt >= min_area
    )
    if not keep_ids and comp_sizes:
        keep_ids.add(comp_sizes[0][1])

    keep_sub = np.isin(labels, list(keep_ids))
    # Dilate keep_sub by 1px so soft anti-aliased edge pixels (alpha 1..8) attached to kept components stay smooth
    keep_dilated = (
        np.array(Image.fromarray((keep_sub.astype(np.uint8) * 255)).filter(ImageFilter.MaxFilter(3))) > 127
    )
    full_keep = np.zeros((h, w), dtype=bool)
    full_keep[y0:y1, x0:x1] = keep_dilated
    out[~full_keep, 3] = 0.0
    # Zero out ultra-faint dust (alpha < 4) everywhere
    out[out[:, :, 3] < 4.0, 3] = 0.0
    return out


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


def draw_smooth_arc(layer, pts, width, color_rgba, taper=True):
    """Draw a smooth anti-aliased anime stroke along polyline pts on a 4x supersampled patch."""
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    x0 = max(0, int(min(xs)) - 8)
    y0 = max(0, int(min(ys)) - 8)
    x1 = min(W, int(max(xs)) + 9)
    y1 = min(H, int(max(ys)) + 9)
    pw, ph = x1 - x0, y1 - y0
    ss = 4
    yy, xx = np.mgrid[0 : ph * ss, 0 : pw * ss].astype(np.float32)
    gx = x0 + xx / ss
    gy = y0 + yy / ss

    # Sample dense points along Catmull/quadratic curve
    pts_arr = np.array(pts, dtype=np.float32)
    ts = np.linspace(0.0, 1.0, 80)
    # Piecewise quadratic Bezier if 3 points, else polyline interpolation
    if len(pts) == 3:
        p0, p1, p2 = pts_arr
        cx = (1 - ts) ** 2 * p0[0] + 2 * (1 - ts) * ts * p1[0] + ts ** 2 * p2[0]
        cy = (1 - ts) ** 2 * p0[1] + 2 * (1 - ts) * ts * p1[1] + ts ** 2 * p2[1]
    else:
        idx = np.linspace(0, len(pts) - 1, 80)
        cx = np.interp(idx, np.arange(len(pts)), pts_arr[:, 0])
        cy = np.interp(idx, np.arange(len(pts)), pts_arr[:, 1])

    min_d = np.full((ph * ss, pw * ss), 999.0, dtype=np.float32)
    for i in range(len(ts)):
        t = ts[i]
        rad = width * (0.45 + 0.55 * np.sin(t * np.pi)) if taper else width
        d = np.sqrt((gx - cx[i]) ** 2 + (gy - cy[i]) ** 2) - rad * 0.5
        min_d = np.minimum(min_d, d)

    cov = 1.0 - smoothstep(-0.35, 0.45, min_d)
    # Downsample 4x4 box average
    cov_ds = cov.reshape(ph, ss, pw, ss).mean(axis=(1, 3))
    a = np.clip(cov_ds * color_rgba[3], 0.0, 255.0)
    # Alpha-composite into layer
    patch = np.zeros((ph, pw, 4), dtype=np.float32)
    patch[:, :, 0] = color_rgba[0]
    patch[:, :, 1] = color_rgba[1]
    patch[:, :, 2] = color_rgba[2]
    patch[:, :, 3] = a
    layer[y0:y1, x0:x1] = alpha_over(layer[y0:y1, x0:x1], patch)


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

    # 1. Wings (split at x=432 with smooth 6px overlap, strictly 1 component each)
    w_r = wings_src.copy()
    w_r[:, :, 3] *= 1.0 - smoothstep(429, 437, xx)
    w_l = wings_src.copy()
    w_l[:, :, 3] *= smoothstep(427, 435, xx)
    parts_data['body_wing_R'] = keep_top_components(w_r, 1)
    parts_data['body_wing_L'] = keep_top_components(w_l, 1)

    # 2. Back hair vs Twin Braids (strictly 1 main component each -> zero floating hair tips!)
    braid_r_edge = 335.0 - np.clip(yy - 240.0, 0.0, 260.0) * 0.24
    braid_l_edge = 529.0 + np.clip(yy - 240.0, 0.0, 260.0) * 0.24
    in_y_braid = smoothstep(225.0, 260.0, yy)
    mask_twin_r = (1.0 - smoothstep(braid_r_edge - 8.0, braid_r_edge + 8.0, xx)) * in_y_braid
    mask_twin_l = smoothstep(braid_l_edge - 8.0, braid_l_edge + 8.0, xx) * in_y_braid
    mask_back = np.clip(1.0 - np.maximum(
        (1.0 - smoothstep(braid_r_edge - 16.0, braid_r_edge, xx)) * in_y_braid,
        smoothstep(braid_l_edge, braid_l_edge + 16.0, xx) * in_y_braid,
    ), 0.0, 1.0)
    mask_back *= 1.0 - smoothstep(615.0, 635.0, yy)

    bh = back_hair_src.copy()
    bh[:, :, 3] *= mask_back
    tw_r = back_hair_src.copy()
    tw_r[:, :, 3] *= mask_twin_r
    tw_l = back_hair_src.copy()
    tw_l[:, :, 3] *= mask_twin_l
    parts_data['back_hair'] = keep_top_components(bh, 1)
    parts_data['twintail_R'] = keep_top_components(tw_r, 1)
    parts_data['twintail_L'] = keep_top_components(tw_l, 1)

    # 3. Back Mint Overskirt & Gold Tassels
    parts_data['skirt_back'] = keep_top_components(skirt_back_src, 1)

    # 4. Body inner + upward neck extension (+20px into jawline) + scrub 1px stray dust
    body = body_src.copy()
    ref_y = 246
    for y in range(214, ref_y):
        row = body_src[ref_y].copy()
        orig_a = body[y, :, 3] / 255.0
        top_fade = float(np.clip((y - 213.0) / 6.0, 0.0, 1.0))
        row[:, 3] *= top_fade
        ext_a = row[:, 3] / 255.0
        out_a = orig_a + ext_a * (1.0 - orig_a)
        valid = out_a > 1e-5
        for c in range(3):
            body[y, valid, c] = (
                body[y, valid, c] * orig_a[valid] + row[valid, c] * ext_a[valid] * (1.0 - orig_a[valid])
            ) / out_a[valid]
        body[y, :, 3] = out_a * 255.0
    parts_data['body_inner'] = keep_top_components(body, 1)

    # 5. Dynamic Neck Shadow
    ns = empty_layer()
    dx = (xx - 432.0) / 22.0
    dy = (yy - 246.0) / 14.0
    d2 = dx * dx + dy * dy
    ns[:, :, 0] = 175.0
    ns[:, :, 1] = 115.0
    ns[:, :, 2] = 100.0
    ns[:, :, 3] = np.clip(1.0 - d2, 0.0, 1.0) ** 1.4 * 0.42 * 255.0
    parts_data['neck_shadow'] = keep_top_components(ns, 1)

    # 6. Arms (above body_inner so pink arm roses show cleanly)
    arm_r = arms_src.copy()
    arm_r[:, 432:, 3] = 0
    arm_l = arms_src.copy()
    arm_l[:, :432, 3] = 0
    parts_data['arm_R'] = keep_top_components(arm_r, 1)
    parts_data['arm_L'] = keep_top_components(arm_l, 1)

    # 7. Front White Petal Skirt & Pink Chest Ribbon
    parts_data['skirt_pleated'] = keep_top_components(skirt_front_src, 1)
    parts_data['waist_ribbon'] = keep_top_components(ribbon_src, 1)

    # 8. Ears (clean skin ear silhouette, zero green hair fringe)
    def extract_ear(is_left):
        ear = empty_layer()
        if not is_left:
            cx, cy = 383.5, 200.5
            x0, x1 = 376, 392
        else:
            cx, cy = 480.5, 200.5
            x0, x1 = 472, 488
        y0, y1 = 190, 211
        sub = master[y0:y1, x0:x1]
        r, g, b, a = sub[:, :, 0], sub[:, :, 1], sub[:, :, 2], sub[:, :, 3]
        not_green = (g <= r + 3) & (a > 20)
        ey, ex = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        ell = ((ex - cx) / 7.5) ** 2 + ((ey - cy) / 9.5) ** 2
        m = not_green & (ell <= 1.0)
        ear[y0:y1, x0:x1][m] = sub[m]
        inner_x = (ex >= 384) if not is_left else (ex <= 480)
        fill_m = inner_x & (ell <= 0.72) & (~m)
        ear[y0:y1, x0:x1, 0][fill_m] = 247.0
        ear[y0:y1, x0:x1, 1][fill_m] = 225.0
        ear[y0:y1, x0:x1, 2][fill_m] = 212.0
        ear[y0:y1, x0:x1, 3][fill_m] = 255.0
        return keep_top_components(ear, 1)

    parts_data['ear_R'] = extract_ear(False)
    parts_data['ear_L'] = extract_ear(True)

    # 9. Clean earless, featureless Face Base
    parts_data['face_base'] = keep_top_components(face_clean, 1)

    def face_diff(src, box):
        x0, y0, x1, y1 = box
        s = src[y0:y1, x0:x1]
        f = face_clean[y0:y1, x0:x1]
        dr = s[:, :, 0] - f[:, :, 0]
        dg = s[:, :, 1] - f[:, :, 1]
        db = s[:, :, 2] - f[:, :, 2]
        dist = np.sqrt(dr * dr + dg * dg + db * db)
        return s, f, dist

    # 10. Blush (strictly 2 clean symmetric cheek components, zero stray specks)
    blush = empty_layer()
    for (cx, cy) in [(406.0, 203.0), (458.0, 203.0)]:
        x0, x1, y0, y1 = int(cx - 16), int(cx + 16), int(cy - 8), int(cy + 8)
        s, f, _ = face_diff(expr_happy, (x0, y0, x1, y1))
        by, bx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        ell = ((bx - cx) / 14.5) ** 2 + ((by - cy) / 7.0) ** 2
        w_ell = np.clip(1.0 - ell, 0.0, 1.0)
        red_shift = np.clip((f[:, :, 1] - s[:, :, 1]) * 0.7 + (f[:, :, 2] - s[:, :, 2]) * 0.5, 0.0, 80.0)
        alpha = np.clip(red_shift * 3.8 * w_ell, 0.0, 210.0)
        blush[y0:y1, x0:x1, 0] = 242.0
        blush[y0:y1, x0:x1, 1] = 148.0
        blush[y0:y1, x0:x1, 2] = 145.0
        blush[y0:y1, x0:x1, 3] = np.maximum(blush[y0:y1, x0:x1, 3], alpha)
    parts_data['blush'] = keep_top_components(blush, max_components=2, min_area=50)

    # 11. Nose (strictly 1 clean component)
    nose = empty_layer()
    nx0, ny0, nx1, ny1 = 428, 203, 436, 212
    s, f, dist = face_diff(master, (nx0, ny0, nx1, ny1))
    nose[ny0:ny1, nx0:nx1, :3] = s[:, :, :3]
    nose[ny0:ny1, nx0:nx1, 3] = smoothstep(10.0, 30.0, dist) * 255.0
    parts_data['nose'] = keep_top_components(nose, 1)

    # 12. 8-Layer Commercial Jelly Eyes (SEPARATED IRIS + INDEPENDENT PUPIL!)
    def extract_eye(side):
        is_left = (side == 'L')
        cx = 457.0 if is_left else 407.0
        cy = 189.0
        icx = 456.0 if is_left else 408.0
        icy = 190.0
        x0, x1 = (440, 476) if is_left else (388, 424)
        y0, y1 = 176, 202
        ey, ex = np.mgrid[y0:y1, x0:x1].astype(np.float32)

        s, f, _ = face_diff(master, (x0, y0, x1, y1))
        r, g, b = s[:, :, 0], s[:, :, 1], s[:, :, 2]
        lum = 0.299 * r + 0.587 * g + 0.114 * b
        hair_mask = front_hair_src[y0:y1, x0:x1, 3] > 80

        # (a) Sclera (clean white eye socket)
        sclera = empty_layer()
        dx_s = (ex - cx) / 14.0
        dy_s = (ey - (cy + 1.0)) / 7.2
        s_dist = np.sqrt(dx_s * dx_s + dy_s * dy_s)
        sclera_a = (1.0 - smoothstep(0.82, 1.02, s_dist)) * 255.0
        shadow_t = smoothstep(cy - 6.0, cy - 1.0, ey)
        sclera[y0:y1, x0:x1, 0] = 228.0 + 25.0 * shadow_t
        sclera[y0:y1, x0:x1, 1] = 225.0 + 27.0 * shadow_t
        sclera[y0:y1, x0:x1, 2] = 232.0 + 20.0 * shadow_t
        sclera[y0:y1, x0:x1, 3] = sclera_a

        # (b) Iris BASE (WITHOUT dark pupil core, WITHOUT white specular dots!)
        # Smooth radial luminous pale yellow-green anime iris so independent pupil glides cleanly over it!
        iris = empty_layer()
        dx_i = (ex - icx) / 7.8
        dy_i = (ey - icy) / 8.2
        i_dist = np.sqrt(dx_i * dx_i + dy_i * dy_i)
        iris_a = (1.0 - smoothstep(0.84, 1.02, i_dist)) * 255.0

        # Build smooth vertical + radial anime iris palette matching Idunn's exact pale yellow-green colors:
        # Top shaded olive-green -> mid luminous chartreuse -> lower bright golden-lime glow -> dark olive rim
        vt = np.clip((ey - (icy - 7.5)) / 15.0, 0.0, 1.0)
        # Base vertical gradient
        top_col = np.array([128.0, 138.0, 78.0])
        mid_col = np.array([196.0, 208.0, 122.0])
        bot_col = np.array([232.0, 238.0, 162.0])
        # Blend top->mid->bot
        t1 = smoothstep(0.0, 0.52, vt)[:, :, None]
        t2 = smoothstep(0.45, 0.95, vt)[:, :, None]
        synth_iris = top_col * (1 - t1) + mid_col * t1
        synth_iris = synth_iris * (1 - t2) + bot_col * t2
        # Add subtle dark olive outer rim (0.76..1.0)
        rim_t = smoothstep(0.72, 0.96, i_dist)[:, :, None]
        rim_col = np.array([76.0, 82.0, 48.0])
        synth_iris = synth_iris * (1 - rim_t * 0.72) + rim_col * (rim_t * 0.72)

        # Blend original master iris texture on the outer ring (where neither pupil nor specular nor lash)
        # while smoothly replacing the central pupil zone (i_dist < 0.48) and specular dots with synth_iris!
        orig_rgb = s[:, :, :3].copy()
        pupil_zone = 1.0 - smoothstep(0.32, 0.54, i_dist)
        spec_zone = ((lum > 234) & (b > 205)).astype(np.float32)
        upper_zone = ((ey < icy - 3.2) & (lum < 105)).astype(np.float32)
        replace_w = np.clip(np.maximum(np.maximum(pupil_zone, spec_zone), upper_zone), 0.0, 1.0)[:, :, None]
        # Keep 55% of synth_iris everywhere for clean radial smoothness, 100% in pupil/spec/lash zones
        blend_w = np.maximum(replace_w, 0.45)
        iris_rgb = orig_rgb * (1.0 - blend_w) + synth_iris * blend_w
        iris[y0:y1, x0:x1, :3] = iris_rgb
        iris[y0:y1, x0:x1, 3] = iris_a

        # (c) INDEPENDENT PUPIL (eye_R_pupil / eye_L_pupil)
        # Soft dark olive-moss core with subtle deeper center & soft luminous outer halo so it floats naturally inside iris!
        pupil = empty_layer()
        dx_p = (ex - icx) / 3.4
        dy_p = (ey - (icy + 0.1)) / 3.9
        p_dist = np.sqrt(dx_p * dx_p + dy_p * dy_p)
        p_alpha = (1.0 - smoothstep(0.68, 1.05, p_dist)) * 235.0
        core_t = smoothstep(0.0, 0.85, p_dist)
        pupil[y0:y1, x0:x1, 0] = 68.0 + 36.0 * core_t
        pupil[y0:y1, x0:x1, 1] = 74.0 + 38.0 * core_t
        pupil[y0:y1, x0:x1, 2] = 42.0 + 22.0 * core_t
        pupil[y0:y1, x0:x1, 3] = p_alpha

        # (d) Dual glossy highlights (crisp anti-aliased ovals, 1 component each)
        hl_main = empty_layer()
        m_hx, m_hy = icx - 2.9, icy - 2.5
        md = np.sqrt(((ex - m_hx) / 2.2) ** 2 + ((ey - m_hy) / 1.9) ** 2)
        hl_main[y0:y1, x0:x1, :3] = 255.0
        hl_main[y0:y1, x0:x1, 3] = (1.0 - smoothstep(0.55, 1.05, md)) * 245.0

        hl_sub = empty_layer()
        s_hx, s_hy = icx + 2.7, icy + 2.9
        sd = np.sqrt(((ex - s_hx) / 1.5) ** 2 + ((ey - s_hy) / 1.4) ** 2)
        hl_sub[y0:y1, x0:x1, :3] = np.array([255.0, 255.0, 238.0])
        hl_sub[y0:y1, x0:x1, 3] = (1.0 - smoothstep(0.5, 1.05, sd)) * 225.0

        # (e) Crisp 4-point Golden-White Starry Eye Overlay (clean single component, zero stray specks)
        starry = empty_layer()
        sx = np.abs(ex - icx)
        sy = np.abs(ey - icy)
        # 4-point diamond/star distance function: (sx^0.65 + sy^0.65)
        star_r = (sx / 5.4) ** 0.65 + (sy / 5.8) ** 0.65
        star_core = (1.0 - smoothstep(0.55, 1.02, star_r)) * 250.0
        glow_r = np.sqrt((sx / 5.5) ** 2 + (sy / 5.8) ** 2)
        star_glow = (1.0 - smoothstep(0.25, 1.0, glow_r)) * 120.0
        star_a = np.clip(np.maximum(star_core, star_glow), 0.0, 255.0)
        starry[y0:y1, x0:x1, 0] = 255.0
        starry[y0:y1, x0:x1, 1] = 252.0
        starry[y0:y1, x0:x1, 2] = 210.0 + 45.0 * (1.0 - smoothstep(0.0, 0.6, star_r))
        starry[y0:y1, x0:x1, 3] = star_a

        # (f) Upper lashes (clean single component from master_front)
        darkness = (0.299 * f[:, :, 0] + 0.587 * f[:, :, 1] + 0.114 * f[:, :, 2]) - lum
        not_iris_interior = ~((i_dist < 0.86) & (ey > cy - 2.2) & (ey < cy + 6.0))
        line_a = smoothstep(26.0, 82.0, darkness) * (~hair_mask).astype(np.float32) * not_iris_interior.astype(np.float32)

        lashes_u = empty_layer()
        ul_band = smoothstep(181.0, 182.5, ey) * (1.0 - smoothstep(190.0, 193.0, ey))
        lashes_u[y0:y1, x0:x1, :3] = s[:, :, :3]
        lashes_u[y0:y1, x0:x1, 3] = line_a * ul_band * 255.0
        lashes_u = keep_top_components(lashes_u, 1)

        # (g) Lower lashes (clean unbroken delicate lower lash curve, zero stray specks)
        lashes_l = empty_layer()
        ll_band = smoothstep(193.8, 195.2, ey) * (1.0 - smoothstep(199.2, 201.0, ey))
        ll_x = 1.0 - smoothstep(10.5, 14.5, np.abs(ex - cx))
        lashes_l[y0:y1, x0:x1, :3] = s[:, :, :3]
        lashes_l[y0:y1, x0:x1, 3] = line_a * ll_band * ll_x * 255.0
        # Reinforce slightly with delicate arc so lower lash is 1 unbroken stroke
        if is_left:
            draw_smooth_arc(lashes_l, [(446.5, 196.2), (457.0, 197.8), (467.5, 195.5)], 1.0, (78, 56, 52, 165))
        else:
            draw_smooth_arc(lashes_l, [(396.5, 195.5), (407.0, 197.8), (417.5, 196.2)], 1.0, (78, 56, 52, 165))
        lashes_l = keep_top_components(lashes_l, 1)

        # (h) Eyelid crease (clean unbroken single delicate curve above upper lash!)
        crease = empty_layer()
        if is_left:
            draw_smooth_arc(crease, [(445.0, 181.0), (457.0, 178.4), (468.5, 181.2)], 1.15, (86, 62, 56, 195))
        else:
            draw_smooth_arc(crease, [(395.5, 181.2), (407.0, 178.4), (419.0, 181.0)], 1.15, (86, 62, 56, 195))
        crease = keep_top_components(crease, 1)

        # (i) Closed happy eye (directly from expr_happy_open.png, strictly 1 clean component!)
        closed = empty_layer()
        sh, fh, _ = face_diff(expr_happy, (x0, y0, x1, y1))
        h_lum = 0.299 * sh[:, :, 0] + 0.587 * sh[:, :, 1] + 0.114 * sh[:, :, 2]
        f_lum = 0.299 * fh[:, :, 0] + 0.587 * fh[:, :, 1] + 0.114 * fh[:, :, 2]
        h_dark = f_lum - h_lum
        closed_band = smoothstep(182.0, 184.0, ey) * (1.0 - smoothstep(194.0, 197.0, ey))
        closed_a = smoothstep(22.0, 72.0, h_dark) * (~hair_mask).astype(np.float32) * closed_band * 255.0
        closed[y0:y1, x0:x1, :3] = sh[:, :, :3]
        closed[y0:y1, x0:x1, 3] = closed_a
        closed = keep_top_components(closed, 1)

        parts_data[f'eye_{side}_sclera'] = keep_top_components(sclera, 1)
        parts_data[f'eye_{side}_iris'] = keep_top_components(iris, 1)
        parts_data[f'eye_{side}_pupil'] = keep_top_components(pupil, 1)
        parts_data[f'eye_{side}_highlight_sub'] = keep_top_components(hl_sub, 1)
        parts_data[f'eye_{side}_highlight_main'] = keep_top_components(hl_main, 1)
        parts_data[f'eye_{side}_starry'] = keep_top_components(starry, 1)
        parts_data[f'eye_{side}_lashes_lower'] = lashes_l
        parts_data[f'eye_{side}_lashes_upper'] = lashes_u
        parts_data[f'eye_{side}_crease'] = crease
        parts_data[f'eye_{side}_closed'] = closed

    extract_eye('R')
    extract_eye('L')

    # 13. 5-Layer AIUEO/VBridger Mouth (strictly 1 clean component per part, solid upper teeth!)
    m_closed = empty_layer()
    mx0, my0, mx1, my1 = 418, 217, 446, 228
    s, f, dist = face_diff(master, (mx0, my0, mx1, my1))
    m_closed[my0:my1, mx0:mx1, :3] = s[:, :, :3]
    m_closed[my0:my1, mx0:mx1, 3] = smoothstep(14.0, 42.0, dist) * 255.0
    parts_data['mouth_closed'] = keep_top_components(m_closed, 1)

    m_pout = empty_layer()
    px0, py0, px1, py1 = 423, 215, 441, 232
    s, f, dist = face_diff(expr_pout, (px0, py0, px1, py1))
    m_pout[py0:py1, px0:px1, :3] = s[:, :, :3]
    m_pout[py0:py1, px0:px1, 3] = smoothstep(14.0, 40.0, dist) * 255.0
    parts_data['mouth_pout'] = keep_top_components(m_pout, 1)

    ox0, oy0, ox1, oy1 = 416, 214, 448, 234
    s, f, dist = face_diff(expr_happy, (ox0, oy0, ox1, oy1))
    om_a = smoothstep(18.0, 48.0, dist)
    r, g, b = s[:, :, 0], s[:, :, 1], s[:, :, 2]
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    my, mx = np.mgrid[oy0:oy1, ox0:ox1].astype(np.float32)

    m_cavity = empty_layer()
    # Fill any interior teeth-gap inside the open mouth contour so Stencil mask is 100% solid
    cav_bin = (om_a > 0.25)
    cav_closed = np.array(
        Image.fromarray((cav_bin.astype(np.uint8) * 255))
        .filter(ImageFilter.MaxFilter(3))
        .filter(ImageFilter.MinFilter(3))
    ) / 255.0
    cav_alpha = np.maximum(om_a, cav_closed * 0.96)
    m_cavity[oy0:oy1, ox0:ox1, 0] = 152.0
    m_cavity[oy0:oy1, ox0:ox1, 1] = 74.0
    m_cavity[oy0:oy1, ox0:ox1, 2] = 82.0
    m_cavity[oy0:oy1, ox0:ox1, 3] = cav_alpha * 255.0
    m_cavity = keep_top_components(m_cavity, 1)

    # Clean, unbroken upper white teeth bar clipped to upper cavity (zero fragmented specks!)
    m_teeth = empty_layer()
    cav_a = m_cavity[oy0:oy1, ox0:ox1, 3] / 255.0
    teeth_y = smoothstep(216.2, 217.4, my) * (1.0 - smoothstep(219.6, 221.2, my))
    teeth_x = 1.0 - smoothstep(9.0, 11.8, np.abs(mx - 432.0))
    m_teeth[oy0:oy1, ox0:ox1, 0] = 254.0
    m_teeth[oy0:oy1, ox0:ox1, 1] = 251.0
    m_teeth[oy0:oy1, ox0:ox1, 2] = 250.0
    m_teeth[oy0:oy1, ox0:ox1, 3] = np.clip(cav_a * teeth_y * teeth_x * 255.0, 0.0, 255.0)
    m_teeth = keep_top_components(m_teeth, 1)

    m_tongue = empty_layer()
    tongue_m = cav_a * smoothstep(220.2, 222.5, my) * smoothstep(138.0, 180.0, r)
    m_tongue[oy0:oy1, ox0:ox1, 0] = np.clip(r * 1.03, 0, 255)
    m_tongue[oy0:oy1, ox0:ox1, 1] = np.clip(g * 0.97, 0, 255)
    m_tongue[oy0:oy1, ox0:ox1, 2] = np.clip(b * 0.97, 0, 255)
    m_tongue[oy0:oy1, ox0:ox1, 3] = tongue_m * 255.0
    m_tongue = keep_top_components(m_tongue, 1)

    m_lip = empty_layer()
    lip_m = cav_a * (1.0 - smoothstep(130.0, 172.0, lum))
    m_lip[oy0:oy1, ox0:ox1, :3] = s[:, :, :3]
    m_lip[oy0:oy1, ox0:ox1, 3] = lip_m * 255.0
    m_lip = keep_top_components(m_lip, 1)

    parts_data['mouth_cavity'] = m_cavity
    parts_data['mouth_tongue'] = m_tongue
    parts_data['mouth_teeth'] = m_teeth
    parts_data['mouth_lip_open'] = m_lip

    # 14. Eyebrows (clean, continuous sage-green anime arches for crisp 透眉 over bangs!)
    brow_r = empty_layer()
    draw_smooth_arc(brow_r, [(396.5, 173.8), (408.5, 169.8), (421.0, 172.4)], 2.1, (76, 98, 72, 235))
    brow_l = empty_layer()
    draw_smooth_arc(brow_l, [(443.0, 172.4), (455.5, 169.8), (467.5, 173.8)], 2.1, (76, 98, 72, 235))
    parts_data['brow_R'] = keep_top_components(brow_r, 1)
    parts_data['brow_L'] = keep_top_components(brow_l, 1)

    # 15. Front Hair Split: headdress_roses, hair_bangs (inpainted behind roses!), hair_side_R, hair_side_L
    fh = front_hair_src.copy()
    fh_r, fh_g, fh_b, fh_a = fh[:, :, 0], fh[:, :, 1], fh[:, :, 2], fh[:, :, 3]
    rose_region = (xx >= 452) & (yy <= 188) & (fh_a > 10)
    pink_core = rose_region & (fh_r > fh_g + 10)
    # Tight 3x3 dilation includes dark rose outline without grabbing neighboring green hair
    pink_im = Image.fromarray((pink_core.astype(np.uint8) * 255)).filter(ImageFilter.MaxFilter(3))
    not_green_hair = ~((fh_g > fh_r + 8) & (fh_r < 175))
    rose_mask = (np.array(pink_im) > 127) & rose_region & not_green_hair

    headdress = empty_layer()
    headdress[rose_mask] = fh[rose_mask]
    parts_data['headdress_roses'] = keep_top_components(headdress, 1)

    # Inpaint sage-green crown hair cleanly behind headdress_roses (mirroring left crown hair!)
    hair_for_bangs = fh.copy()
    mirrored_fh = fh[:, ::-1, :]
    erase_rose = (np.array(Image.fromarray((pink_core.astype(np.uint8) * 255)).filter(ImageFilter.MaxFilter(5))) > 127) & rose_region
    rose_fill = erase_rose & (mirrored_fh[:, :, 3] > 20)
    hair_for_bangs[rose_fill] = mirrored_fh[rose_fill]
    hair_for_bangs[erase_rose & (~rose_fill), 3] = 0.0

    bangs_mask = 1.0 - smoothstep(196.0, 214.0, yy)
    side_mask = smoothstep(186.0, 204.0, yy)

    h_bangs = hair_for_bangs.copy()
    h_bangs[:, :, 3] *= bangs_mask
    h_bangs = keep_top_components(h_bangs, 1)

    h_side_r = fh.copy()
    h_side_r[:, :, 3] *= side_mask * (1.0 - smoothstep(428.0, 436.0, xx))
    h_side_r = keep_top_components(h_side_r, 1)

    h_side_l = fh.copy()
    h_side_l[:, :, 3] *= side_mask * smoothstep(428.0, 436.0, xx)
    h_side_l = keep_top_components(h_side_l, 1)

    parts_data['hair_bangs'] = h_bangs
    parts_data['hair_side_R'] = h_side_r
    parts_data['hair_side_L'] = h_side_l

    # 16. Avatar portrait (256x256)
    av_box = (310, 82, 554, 326)
    av_crop = Image.fromarray(np.clip(np.round(master[av_box[1]:av_box[3], av_box[0]:av_box[2]]), 0, 255).astype(np.uint8), 'RGBA')
    av_bg = Image.new('RGBA', av_crop.size, (238, 248, 240, 255))
    av_bg.alpha_composite(av_crop)
    av_bg.resize((256, 256), Image.Resampling.LANCZOS).save(os.path.join(OUT_DIR, 'avatar.png'), 'PNG')

    # 17. Assemble 49-part Commercial Schema-2 rig.json (with independent eye_R_pupil / eye_L_pupil!)
    SPECS = [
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
        ('eye_R_iris', 'Right Iris Base', '右浅绿虹膜底', 'face', 19, [408.0, 190.0], 6, 6, True, 1),
        ('eye_L_iris', 'Left Iris Base', '左浅绿虹膜底', 'face', 20, [456.0, 190.0], 6, 6, True, 1),
        ('eye_R_pupil', 'Right Pupil', '右独立瞳孔', 'face', 21, [408.0, 190.1], 4, 4, True, 1),
        ('eye_L_pupil', 'Left Pupil', '左独立瞳孔', 'face', 22, [456.0, 190.1], 4, 4, True, 1),
        ('eye_R_highlight_sub', 'Right Eye Sub Highlight', '右眼副高光', 'face', 23, [410.7, 192.9], 4, 4, True, 1),
        ('eye_L_highlight_sub', 'Left Eye Sub Highlight', '左眼副高光', 'face', 24, [458.7, 192.9], 4, 4, True, 1),
        ('eye_R_highlight_main', 'Right Eye Main Highlight', '右眼主高光', 'face', 25, [405.1, 187.5], 4, 4, True, 1),
        ('eye_L_highlight_main', 'Left Eye Main Highlight', '左眼主高光', 'face', 26, [453.1, 187.5], 4, 4, True, 1),
        ('eye_R_starry', 'Right Starry Eye', '右星星眼特效', 'face', 27, [408.0, 190.0], 4, 4, True, 0),
        ('eye_L_starry', 'Left Starry Eye', '左星星眼特效', 'face', 28, [456.0, 190.0], 4, 4, True, 0),
        ('eye_R_lashes_lower', 'Right Lower Lashes', '右下睫毛', 'face', 29, [407.0, 196.5], 6, 2, True, 1),
        ('eye_L_lashes_lower', 'Left Lower Lashes', '左下睫毛', 'face', 30, [457.0, 196.5], 6, 2, True, 1),
        ('eye_R_lashes_upper', 'Right Upper Lashes', '右上睫毛（透眼）', 'face', 31, [407.0, 185.0], 8, 4, True, 1),
        ('eye_L_lashes_upper', 'Left Upper Lashes', '左上睫毛（透眼）', 'face', 32, [457.0, 185.0], 8, 4, True, 1),
        ('eye_R_crease', 'Right Eyelid Crease', '右双眼皮褶', 'face', 33, [407.0, 180.0], 6, 2, True, 1),
        ('eye_L_crease', 'Left Eyelid Crease', '左双眼皮褶', 'face', 34, [457.0, 180.0], 6, 2, True, 1),
        ('eye_R_closed', 'Right Closed Eye', '右闭眼弧线', 'face', 35, [407.0, 189.0], 8, 4, True, 0),
        ('eye_L_closed', 'Left Closed Eye', '左闭眼弧线', 'face', 36, [457.0, 189.0], 8, 4, True, 0),
        ('mouth_cavity', 'Mouth Cavity', '口腔底（蒙版）', 'face', 37, [432.0, 222.0], 8, 6, True, 0),
        ('mouth_tongue', 'Mouth Tongue', '舌头', 'face', 38, [432.0, 225.0], 6, 4, True, 0),
        ('mouth_teeth', 'Mouth Teeth', '上排牙齿', 'face', 39, [432.0, 218.5], 6, 2, True, 0),
        ('mouth_lip_open', 'Open Mouth Lips', '张口唇线', 'face', 40, [432.0, 222.0], 8, 6, True, 0),
        ('mouth_pout', 'Pout O-Mouth', '嘟嘴 O 型口', 'face', 41, [432.0, 223.0], 8, 4, True, 0),
        ('mouth_closed', 'Closed Smile Mouth', '闭口微笑', 'face', 42, [432.0, 222.0], 8, 4, True, 1),
        ('brow_R', 'Right Eyebrow', '右眉（透眉）', 'face', 43, [408.0, 171.5], 8, 2, True, 1),
        ('brow_L', 'Left Eyebrow', '左眉（透眉）', 'face', 44, [456.0, 171.5], 8, 2, True, 1),
        ('hair_side_R', 'Right Side Lock & Chest Braid', '右侧发与胸前细辫', 'hair', 45, [378.0, 195.0], 10, 14, True, 1),
        ('hair_side_L', 'Left Side Lock', '左侧发', 'hair', 46, [486.0, 195.0], 10, 14, True, 1),
        ('hair_bangs', 'Front Bangs & Crown', '前刘海与顶发', 'hair', 47, [432.0, 130.0], 14, 12, True, 1),
        ('headdress_roses', 'Pink Rose Cluster', '粉色玫瑰头饰', 'accessory', 48, [480.0, 142.0], 8, 8, True, 1),
    ]

    # Remove stale PNGs in PARTS_DIR first
    for f in os.listdir(PARTS_DIR):
        if f.endswith('.png'):
            os.remove(os.path.join(PARTS_DIR, f))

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
        'modelName': '伊登 Idunn · Commercial NB3 Live2D (49 Parts · Layered Pupils)',
        'version': '1.1.0-nb3-layered-pupil',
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

    # 18. Render Sanity Composites + Eye Gaze Parallax Verification Sheet!
    def shift_layer(layer, dx, dy):
        if dx == 0 and dy == 0:
            return layer
        im = Image.fromarray(np.clip(np.round(layer), 0, 255).astype(np.uint8), 'RGBA')
        shifted = Image.new('RGBA', (W, H), (0, 0, 0, 0))
        shifted.paste(im, (int(round(dx)), int(round(dy))))
        return np.array(shifted, dtype=np.float32)

    def compose_parts(override_opacity=None, gaze=(0.0, 0.0)):
        override_opacity = override_opacity or {}
        gx, gy = gaze
        canvas = np.zeros((H, W, 4), dtype=np.float32)
        canvas[:, :, :3] = 245.0
        canvas[:, :, 3] = 255.0
        # Sclera masks for clipping iris/pupil/highlights/starry during gaze test
        sclera_mask = np.clip((parts_data['eye_R_sclera'][:, :, 3] + parts_data['eye_L_sclera'][:, :, 3]) / 255.0, 0.0, 1.0)
        for p in sorted(rig_parts, key=lambda x: x['zIndex']):
            pid = p['id']
            op = override_opacity.get(pid, p['opacity'])
            if op <= 0:
                continue
            layer = parts_data[pid].copy()
            if pid.endswith('_iris'):
                layer = shift_layer(layer, gx * 4.6, -gy * (2.4 if gy >= 0 else 2.8))
                layer[:, :, 3] *= sclera_mask
            elif pid.endswith('_pupil'):
                layer = shift_layer(layer, gx * 7.4, -gy * (4.2 if gy >= 0 else 4.4))
                layer[:, :, 3] *= sclera_mask
            elif pid.endswith('_highlight_main') or pid.endswith('_starry'):
                layer = shift_layer(layer, gx * 6.6, -gy * 4.0)
                layer[:, :, 3] *= sclera_mask
            elif pid.endswith('_highlight_sub'):
                layer = shift_layer(layer, gx * 4.2, -gy * 2.6)
                layer[:, :, 3] *= sclera_mask
            layer[:, :, 3] *= op
            canvas = alpha_over(canvas, layer)
        return Image.fromarray(np.clip(np.round(canvas[:, :, :3]), 0, 255).astype(np.uint8), 'RGB')

    neutral_im = compose_parts()
    happy_im = compose_parts({
        'blush': 0.85,
        'eye_R_sclera': 0, 'eye_L_sclera': 0,
        'eye_R_iris': 0, 'eye_L_iris': 0,
        'eye_R_pupil': 0, 'eye_L_pupil': 0,
        'eye_R_highlight_main': 0, 'eye_L_highlight_main': 0,
        'eye_R_highlight_sub': 0, 'eye_L_highlight_sub': 0,
        'eye_R_lashes_upper': 0, 'eye_L_lashes_upper': 0,
        'eye_R_lashes_lower': 0, 'eye_L_lashes_lower': 0,
        'eye_R_crease': 0, 'eye_L_crease': 0,
        'eye_R_closed': 1, 'eye_L_closed': 1,
        'mouth_closed': 0,
        'mouth_cavity': 1, 'mouth_teeth': 1, 'mouth_tongue': 1, 'mouth_lip_open': 1,
    })
    starry_im = compose_parts({'eye_R_starry': 1, 'eye_L_starry': 1, 'mouth_closed': 0, 'mouth_pout': 1})
    gaze_left = compose_parts(gaze=(-1.0, 0.0))
    gaze_right = compose_parts(gaze=(1.0, 0.0))
    gaze_up = compose_parts(gaze=(0.0, 1.0))

    # Full-body neutral comparison
    sbs = Image.new('RGB', (W * 2, H), (245, 245, 250))
    m_bg = Image.new('RGBA', (W, H), (245, 245, 250, 255))
    m_bg.alpha_composite(Image.open(os.path.join(SRC_DIR, 'master_front.png')).convert('RGBA'))
    sbs.paste(m_bg.convert('RGB'), (0, 0))
    sbs.paste(neutral_im, (W, 0))
    sbs.save(os.path.join(INTER_DIR, 'rig_sanity_full.png'))

    # 6-way face & pupil-gaze parallax strip:
    # Neutral | Gaze Left | Gaze Right | Gaze Up | Happy Open | Starry Pout
    fbox = (368, 122, 496, 252)
    fw, fh_box = fbox[2] - fbox[0], fbox[3] - fbox[1]
    scale = 3
    strip = Image.new('RGB', (fw * scale * 6, fh_box * scale), (245, 245, 250))
    draw = ImageDraw.Draw(strip)
    labels = ['Neutral', 'Gaze Left', 'Gaze Right', 'Gaze Up', 'Happy Open', 'Starry Pout']
    for i, (lbl, im) in enumerate(zip(labels, [neutral_im, gaze_left, gaze_right, gaze_up, happy_im, starry_im])):
        crop = im.crop(fbox).resize((fw * scale, fh_box * scale), Image.Resampling.NEAREST)
        strip.paste(crop, (i * fw * scale, 0))
        draw.rectangle([i * fw * scale + 6, 6, i * fw * scale + 106, 24], fill=(28, 36, 32))
        draw.text((i * fw * scale + 12, 9), lbl, fill=(245, 250, 245))
    strip.save(os.path.join(INTER_DIR, 'rig_sanity_faces.png'))
    print(f'Successfully extracted {len(rig_parts)} scrubbed parts + rig.json + avatar.png!')


if __name__ == '__main__':
    main()
