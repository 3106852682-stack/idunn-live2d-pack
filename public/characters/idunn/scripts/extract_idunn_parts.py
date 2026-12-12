#!/usr/bin/env python3
"""
Deterministic 50-part Nano Banana 3 Live2D extractor for the Idunn character pack (v1.2.0).
Fixes all live Studio runtime artifacts observed in WebGL rendering:
1. All 50 parts use opacity=1 in rig.json (matching official langcore & dafeiyu packs)
   so expression crossfades and mouth/eye weights work cleanly.
2. Dedicated blush_R / blush_L parts (instead of single 'blush') so WebGLRenderer disables
   double-stacked shader cheekBlush on face_base.
3. Razor-clean anime eye_R_closed / eye_L_closed lash curves (zero grey smudge underneath)
   and higher/softer eye_R_crease / eye_L_crease (y=177.5) so the +11px closeAmt shift
   never drops a grey ghost arc below the winking eye.
4. Tightly aligned 5-layer mouth (mouth_closed, mouth_pout, mouth_cavity, mouth_teeth,
   mouth_tongue, mouth_lip_open) where mouth_lip_open is a delicate outer lip contour
   sharing the exact bounding box of mouth_cavity (zero dark-red corner blobs or drift).
5. Pure pink rose cluster on headdress_roses (no stray gold hair beads) and bead-free
   smooth sage-green crown hair inpainted behind headdress_roses on hair_bangs.
6. Independent separated eye_R_pupil / eye_L_pupil with silky luminous radial iris.
7. Connected-component stray-pixel ("边角料") scrubbing on every single part.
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
    keep_dilated = (
        np.array(Image.fromarray((keep_sub.astype(np.uint8) * 255)).filter(ImageFilter.MaxFilter(3))) > 127
    )
    full_keep = np.zeros((h, w), dtype=bool)
    full_keep[y0:y1, x0:x1] = keep_dilated
    out[~full_keep, 3] = 0.0
    out[out[:, :, 3] < 4.0, 3] = 0.0
    return out


def save_cropped_part(arr, part_id, fixed_bounds=None):
    if fixed_bounds is not None:
        x0 = fixed_bounds['x']
        y0 = fixed_bounds['y']
        x1 = x0 + fixed_bounds['w']
        y1 = y0 + fixed_bounds['h']
    else:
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
    """Draw a smooth anti-aliased anime stroke along polyline/Bezier pts on a 4x supersampled patch."""
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    x0 = max(0, int(min(xs)) - 10)
    y0 = max(0, int(min(ys)) - 10)
    x1 = min(W, int(max(xs)) + 11)
    y1 = min(H, int(max(ys)) + 11)
    pw, ph = x1 - x0, y1 - y0
    ss = 4
    yy, xx = np.mgrid[0 : ph * ss, 0 : pw * ss].astype(np.float32)
    gx = x0 + xx / ss
    gy = y0 + yy / ss

    pts_arr = np.array(pts, dtype=np.float32)
    ts = np.linspace(0.0, 1.0, 96)
    if len(pts) == 3:
        p0, p1, p2 = pts_arr
        cx = (1 - ts) ** 2 * p0[0] + 2 * (1 - ts) * ts * p1[0] + ts ** 2 * p2[0]
        cy = (1 - ts) ** 2 * p0[1] + 2 * (1 - ts) * ts * p1[1] + ts ** 2 * p2[1]
    elif len(pts) == 4:
        p0, p1, p2, p3 = pts_arr
        cx = (1 - ts) ** 3 * p0[0] + 3 * (1 - ts) ** 2 * ts * p1[0] + 3 * (1 - ts) * ts ** 2 * p2[0] + ts ** 3 * p3[0]
        cy = (1 - ts) ** 3 * p0[1] + 3 * (1 - ts) ** 2 * ts * p1[1] + 3 * (1 - ts) * ts ** 2 * p2[1] + ts ** 3 * p3[1]
    else:
        idx = np.linspace(0, len(pts) - 1, 96)
        cx = np.interp(idx, np.arange(len(pts)), pts_arr[:, 0])
        cy = np.interp(idx, np.arange(len(pts)), pts_arr[:, 1])

    min_d = np.full((ph * ss, pw * ss), 999.0, dtype=np.float32)
    for i in range(len(ts)):
        t = ts[i]
        rad = width * (0.28 + 0.72 * np.sin(t * np.pi)) if taper else width
        d = np.sqrt((gx - cx[i]) ** 2 + (gy - cy[i]) ** 2) - rad * 0.5
        min_d = np.minimum(min_d, d)

    cov = 1.0 - smoothstep(-0.35, 0.45, min_d)
    cov_ds = cov.reshape(ph, ss, pw, ss).mean(axis=(1, 3))
    a = np.clip(cov_ds * color_rgba[3], 0.0, 255.0)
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

    # 2. Back hair vs Twin Braids (strictly 1 main component each)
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

    # 4. Body inner + upward neck extension (+20px into jawline)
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

    # 6. Arms
    arm_r = arms_src.copy()
    arm_r[:, 432:, 3] = 0
    arm_l = arms_src.copy()
    arm_l[:, :432, 3] = 0
    parts_data['arm_R'] = keep_top_components(arm_r, 1)
    parts_data['arm_L'] = keep_top_components(arm_l, 1)

    # 7. Front White Petal Skirt & Pink Chest Ribbon
    parts_data['skirt_pleated'] = keep_top_components(skirt_front_src, 1)
    parts_data['waist_ribbon'] = keep_top_components(ribbon_src, 1)

    # 8. Ears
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

    # 10. Dedicated blush_R and blush_L (disables double-stacked shader cheekBlush!)
    def make_blush(cx, cy):
        bl = empty_layer()
        x0, x1, y0, y1 = int(cx - 17), int(cx + 17), int(cy - 9), int(cy + 9)
        by, bx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        ell = np.sqrt(((bx - cx) / 14.0) ** 2 + ((by - cy) / 6.8) ** 2)
        w_ell = (1.0 - smoothstep(0.0, 1.0, ell)) ** 1.35
        # Soft pastel peach-pink anime cheek blush (never harsh neon red)
        bl[y0:y1, x0:x1, 0] = 246.0
        bl[y0:y1, x0:x1, 1] = 158.0
        bl[y0:y1, x0:x1, 2] = 156.0
        bl[y0:y1, x0:x1, 3] = w_ell * 145.0
        return keep_top_components(bl, 1)

    parts_data['blush_R'] = make_blush(405.0, 203.5)
    parts_data['blush_L'] = make_blush(459.0, 203.5)

    # 11. Nose (strictly 1 clean component)
    nose = empty_layer()
    nx0, ny0, nx1, ny1 = 428, 203, 436, 212
    s, f, dist = face_diff(master, (nx0, ny0, nx1, ny1))
    nose[ny0:ny1, nx0:nx1, :3] = s[:, :, :3]
    nose[ny0:ny1, nx0:nx1, 3] = smoothstep(10.0, 30.0, dist) * 255.0
    parts_data['nose'] = keep_top_components(nose, 1)

    # 12. 10-Layer Commercial Jelly Eyes (SEPARATED IRIS + INDEPENDENT PUPIL + CLEAN WINK!)
    def extract_eye(side):
        is_left = (side == 'L')
        cx = 457.0 if is_left else 407.0
        cy = 189.0
        icx = 456.0 if is_left else 408.0
        icy = 190.0
        x0, x1 = (440, 476) if is_left else (388, 424)
        y0, y1 = 172, 202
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

        # (b) Silky Luminous Iris Base (WITHOUT dark pupil core or white specular dots!)
        iris = empty_layer()
        dx_i = (ex - icx) / 7.8
        dy_i = (ey - icy) / 8.2
        i_dist = np.sqrt(dx_i * dx_i + dy_i * dy_i)
        iris_a = (1.0 - smoothstep(0.84, 1.02, i_dist)) * 255.0

        vt = np.clip((ey - (icy - 7.5)) / 15.0, 0.0, 1.0)
        top_col = np.array([124.0, 138.0, 74.0])
        mid_col = np.array([196.0, 212.0, 118.0])
        bot_col = np.array([236.0, 244.0, 162.0])
        t1 = smoothstep(0.0, 0.50, vt)[:, :, None]
        t2 = smoothstep(0.46, 0.94, vt)[:, :, None]
        synth_iris = top_col * (1 - t1) + mid_col * t1
        synth_iris = synth_iris * (1 - t2) + bot_col * t2
        # Soft luminous lower crescent glow
        crescent = (1.0 - smoothstep(0.0, 0.55, np.sqrt(((ex - icx) / 5.2) ** 2 + ((ey - (icy + 3.4)) / 2.8) ** 2)))[:, :, None]
        synth_iris = np.clip(synth_iris + np.array([18.0, 22.0, 14.0]) * crescent, 0.0, 255.0)
        # Crisp dark olive outer iris ring
        rim_t = smoothstep(0.72, 0.96, i_dist)[:, :, None]
        rim_col = np.array([72.0, 80.0, 44.0])
        synth_iris = synth_iris * (1 - rim_t * 0.74) + rim_col * (rim_t * 0.74)

        orig_rgb = s[:, :, :3].copy()
        pupil_zone = 1.0 - smoothstep(0.32, 0.56, i_dist)
        spec_zone = ((lum > 234) & (b > 205)).astype(np.float32)
        upper_zone = (ey < icy - 2.6).astype(np.float32)
        replace_w = np.clip(np.maximum(np.maximum(pupil_zone, spec_zone), upper_zone), 0.0, 1.0)[:, :, None]
        blend_w = np.maximum(replace_w, 0.72)
        iris_rgb = orig_rgb * (1.0 - blend_w) + synth_iris * blend_w
        iris[y0:y1, x0:x1, :3] = iris_rgb
        iris[y0:y1, x0:x1, 3] = iris_a

        # (c) INDEPENDENT PUPIL (eye_R_pupil / eye_L_pupil)
        pupil = empty_layer()
        dx_p = (ex - icx) / 3.3
        dy_p = (ey - (icy + 0.1)) / 3.8
        p_dist = np.sqrt(dx_p * dx_p + dy_p * dy_p)
        p_alpha = (1.0 - smoothstep(0.62, 1.04, p_dist)) * 242.0
        core_t = smoothstep(0.0, 0.85, p_dist)
        pupil[y0:y1, x0:x1, 0] = 56.0 + 40.0 * core_t
        pupil[y0:y1, x0:x1, 1] = 64.0 + 42.0 * core_t
        pupil[y0:y1, x0:x1, 2] = 36.0 + 24.0 * core_t
        pupil[y0:y1, x0:x1, 3] = p_alpha

        # (d) Dual glossy highlights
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

        # (e) Crisp 4-point Golden-White Starry Eye Overlay
        starry = empty_layer()
        sx = np.abs(ex - icx)
        sy = np.abs(ey - icy)
        star_r = (sx / 5.4) ** 0.65 + (sy / 5.8) ** 0.65
        star_core = (1.0 - smoothstep(0.55, 1.02, star_r)) * 250.0
        glow_r = np.sqrt((sx / 5.5) ** 2 + (sy / 5.8) ** 2)
        star_glow = (1.0 - smoothstep(0.25, 1.0, glow_r)) * 120.0
        star_a = np.clip(np.maximum(star_core, star_glow), 0.0, 255.0)
        starry[y0:y1, x0:x1, 0] = 255.0
        starry[y0:y1, x0:x1, 1] = 252.0
        starry[y0:y1, x0:x1, 2] = 210.0 + 45.0 * (1.0 - smoothstep(0.0, 0.6, star_r))
        starry[y0:y1, x0:x1, 3] = star_a

        # (f) Upper lashes (100% pure lash arch — ZERO vertical iris-border legs!)
        # Exclude the entire iris + its dark outer rim (i_dist < 1.25) below the lash curve,
        # and clip strictly to the natural arched upper-lid band so no iris rim ever freezes on lashes!
        darkness = (0.299 * f[:, :, 0] + 0.587 * f[:, :, 1] + 0.114 * f[:, :, 2]) - lum
        dx_u = (ex - cx) / 14.5
        # Arch curve of upper lash: center at y=184.5, corners dropping to y=189.2
        lash_arch_y = 184.4 + 4.8 * (dx_u ** 2)
        not_iris_rim = ~((i_dist < 1.28) & (ey > lash_arch_y + 1.4))
        ul_band = (
            smoothstep(lash_arch_y - 3.0, lash_arch_y - 1.4, ey)
            * (1.0 - smoothstep(lash_arch_y + 1.4, lash_arch_y + 2.8, ey))
            * (1.0 - smoothstep(13.5, 16.5, np.abs(ex - cx)))
        )
        line_a = smoothstep(30.0, 84.0, darkness) * (~hair_mask).astype(np.float32) * not_iris_rim.astype(np.float32)

        lashes_u = empty_layer()
        lashes_u[y0:y1, x0:x1, :3] = s[:, :, :3]
        lashes_u[y0:y1, x0:x1, 3] = line_a * ul_band * 255.0
        # Smooth continuous dark-brown lash core so upper lash is razor-clean with zero gaps
        if is_left:
            draw_smooth_arc(lashes_u, [(444.0, 188.6), (457.0, 182.2), (470.6, 188.2)], 2.35, (68, 44, 38, 240))
            draw_smooth_arc(lashes_u, [(466.5, 186.8), (470.2, 187.8), (472.4, 186.6)], 1.25, (68, 44, 38, 225))
        else:
            draw_smooth_arc(lashes_u, [(393.4, 188.2), (407.0, 182.2), (420.0, 188.6)], 2.35, (68, 44, 38, 240))
            draw_smooth_arc(lashes_u, [(391.6, 186.6), (393.8, 187.8), (397.5, 186.8)], 1.25, (68, 44, 38, 225))
        lashes_u = keep_top_components(lashes_u, 1)

        # (g) Lower lashes (100% pure delicate lower lash curve — ZERO upward iris-rim ticks!)
        lashes_l = empty_layer()
        if is_left:
            draw_smooth_arc(lashes_l, [(446.5, 196.2), (457.0, 198.0), (467.5, 195.6)], 1.15, (86, 62, 56, 185))
        else:
            draw_smooth_arc(lashes_l, [(396.5, 195.6), (407.0, 198.0), (417.5, 196.2)], 1.15, (86, 62, 56, 185))
        lashes_l = keep_top_components(lashes_l, 1)

        # (h) Delicate Eyelid Crease positioned higher (y=177.2) and softer warm skin-shadow tone
        # so WebGLRenderer's +11px closeAmt shift stays cleanly merged with the upper lid instead of
        # dropping a grey ghost arc underneath the winking eye!
        crease = empty_layer()
        if is_left:
            draw_smooth_arc(crease, [(447.5, 179.0), (456.8, 176.6), (466.0, 178.8)], 0.95, (148, 112, 102, 130))
        else:
            draw_smooth_arc(crease, [(398.0, 178.8), (407.2, 176.6), (416.5, 179.0)], 0.95, (148, 112, 102, 130))
        crease = keep_top_components(crease, 1)

        # (i) Razor-Clean Closed Happy Eye (smooth tapered anime lash arch, zero smudge/grey oval underneath!)
        closed = empty_layer()
        if is_left:
            # Soft warm eyelid shadow slightly above the lash arch
            draw_smooth_arc(closed, [(444.5, 190.4), (457.0, 185.0), (470.5, 189.6)], 4.0, (124, 82, 72, 115))
            # Crisp main dark-brown anime closed lash curve
            draw_smooth_arc(closed, [(444.0, 191.0), (457.0, 185.6), (470.8, 190.2)], 2.6, (72, 46, 40, 250))
            # Delicate upturned outer lash wing
            draw_smooth_arc(closed, [(466.5, 188.8), (469.8, 189.2), (472.2, 187.8)], 1.35, (72, 46, 40, 235))
        else:
            draw_smooth_arc(closed, [(393.5, 189.6), (407.0, 185.0), (419.5, 190.4)], 4.0, (124, 82, 72, 115))
            draw_smooth_arc(closed, [(393.2, 190.2), (407.0, 185.6), (420.0, 191.0)], 2.6, (72, 46, 40, 250))
            draw_smooth_arc(closed, [(391.8, 187.8), (394.2, 189.2), (397.5, 188.8)], 1.35, (72, 46, 40, 235))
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

    # 13. 5-Layer AIUEO/VBridger Mouth (razor-clean, zero stray dark blobs, 100% locked bounds!)
    # (a) Closed gentle smile line (crisp single delicate curve, zero hanging beige smudges!)
    m_closed = empty_layer()
    draw_smooth_arc(m_closed, [(422.5, 221.4), (432.0, 223.8), (441.5, 221.4)], 1.45, (148, 86, 82, 235))
    # Subtle soft lower-lip highlight shadow right under center
    draw_smooth_arc(m_closed, [(428.5, 225.2), (432.0, 225.7), (435.5, 225.2)], 0.9, (220, 152, 146, 80))
    parts_data['mouth_closed'] = keep_top_components(m_closed, 1)

    # (b) Pout O-mouth (from expr_pout_starry.png, cleanly scrubbed)
    m_pout = empty_layer()
    px0, py0, px1, py1 = 423, 215, 441, 232
    s, f, dist = face_diff(expr_pout, (px0, py0, px1, py1))
    m_pout[py0:py1, px0:px1, :3] = s[:, :, :3]
    m_pout[py0:py1, px0:px1, 3] = smoothstep(18.0, 44.0, dist) * 255.0
    parts_data['mouth_pout'] = keep_top_components(m_pout, 1)

    # (c) Open mouth cavity + teeth + tongue + thin delicate lip contour (all tightly aligned!)
    # Smooth analytical anime open-smile cavity matching Idunn's exact mouth center (432, 222)
    ox0, oy0, ox1, oy1 = 416, 214, 448, 234
    my, mx = np.mgrid[oy0:oy1, ox0:ox1].astype(np.float32)
    # Signed distance for a cute anime open smile (flat-arched upper lip, rounded D-shape lower lip)
    nx = (mx - 432.0) / 11.2
    # Upper boundary: gentle smile arch y_top(nx) = 217.2 + 1.0 * nx^2
    y_top = 217.3 + 1.1 * (nx ** 2)
    # Lower boundary: smooth bowl y_bot(nx) = 230.2 - 11.8 * nx^2 (clamped for |nx| <= 1)
    under_x = np.clip(1.0 - nx ** 2, 0.0, 1.0)
    y_bot = 218.4 + 11.8 * (under_x ** 0.65)
    inside_x = 1.0 - smoothstep(0.92, 1.05, np.abs(nx))
    inside_top = smoothstep(y_top - 0.65, y_top + 0.65, my)
    inside_bot = 1.0 - smoothstep(y_bot - 0.75, y_bot + 0.75, my)
    cav_a = np.clip(inside_x * inside_top * inside_bot, 0.0, 1.0)

    m_cavity = empty_layer()
    # Rich shaded warm-maroon anime mouth interior (deeper near upper roof)
    roof_t = smoothstep(217.5, 225.5, my)
    m_cavity[oy0:oy1, ox0:ox1, 0] = 128.0 + 36.0 * roof_t
    m_cavity[oy0:oy1, ox0:ox1, 1] = 56.0 + 24.0 * roof_t
    m_cavity[oy0:oy1, ox0:ox1, 2] = 66.0 + 22.0 * roof_t
    m_cavity[oy0:oy1, ox0:ox1, 3] = cav_a * 255.0
    m_cavity = keep_top_components(m_cavity, 1)

    # Clean upper white teeth tucked neatly along upper mouth arch
    m_teeth = empty_layer()
    teeth_bot = 220.4 + 0.5 * (nx ** 2)
    teeth_y = smoothstep(y_top - 0.2, y_top + 0.6, my) * (1.0 - smoothstep(teeth_bot - 0.6, teeth_bot + 0.5, my))
    teeth_x = 1.0 - smoothstep(0.76, 0.94, np.abs(nx))
    m_teeth[oy0:oy1, ox0:ox1, 0] = 254.0
    m_teeth[oy0:oy1, ox0:ox1, 1] = 251.0
    m_teeth[oy0:oy1, ox0:ox1, 2] = 250.0
    m_teeth[oy0:oy1, ox0:ox1, 3] = np.clip(cav_a * teeth_y * teeth_x * 255.0, 0.0, 255.0)
    m_teeth = keep_top_components(m_teeth, 1)

    # Soft coral-pink rounded tongue in the lower half of the cavity
    m_tongue = empty_layer()
    tongue_top = 223.8 + 1.8 * (nx ** 2)
    tongue_m = cav_a * smoothstep(tongue_top - 0.9, tongue_top + 0.9, my)
    # Gentle lighter highlight on top of tongue
    tg_hi = 1.0 - smoothstep(224.0, 229.5, my)
    m_tongue[oy0:oy1, ox0:ox1, 0] = 236.0 + 12.0 * tg_hi
    m_tongue[oy0:oy1, ox0:ox1, 1] = 132.0 + 16.0 * tg_hi
    m_tongue[oy0:oy1, ox0:ox1, 2] = 134.0 + 14.0 * tg_hi
    m_tongue[oy0:oy1, ox0:ox1, 3] = tongue_m * 255.0
    m_tongue = keep_top_components(m_tongue, 1)

    # Delicate thin outer lip outline ONLY (never obscures teeth, zero dark-red corner blobs!)
    # Shares the exact bounding box of mouth_cavity so topY & boxCx deform 100% in lockstep!
    m_lip = empty_layer()
    draw_smooth_arc(m_lip, [(420.6, 218.5), (432.0, 217.2), (443.4, 218.5)], 1.15, (120, 62, 62, 220))
    draw_smooth_arc(m_lip, [(421.8, 221.0), (425.0, 227.5), (432.0, 230.2)], 0.95, (142, 78, 76, 175))
    draw_smooth_arc(m_lip, [(432.0, 230.2), (439.0, 227.5), (442.2, 221.0)], 0.95, (142, 78, 76, 175))

    parts_data['mouth_cavity'] = m_cavity
    parts_data['mouth_tongue'] = m_tongue
    parts_data['mouth_teeth'] = m_teeth
    parts_data['mouth_lip_open'] = m_lip

    # 14. Eyebrows (clean, continuous sage-green anime arches for crisp 透眉 over bangs!)
    brow_r = empty_layer()
    draw_smooth_arc(brow_r, [(396.5, 173.8), (408.5, 169.8), (421.0, 172.4)], 2.0, (76, 98, 72, 235))
    brow_l = empty_layer()
    draw_smooth_arc(brow_l, [(443.0, 172.4), (455.5, 169.8), (467.5, 173.8)], 2.0, (76, 98, 72, 235))
    parts_data['brow_R'] = keep_top_components(brow_r, 1)
    parts_data['brow_L'] = keep_top_components(brow_l, 1)

    # 15. Front Hair Split: pure pink headdress_roses + bead-free inpainted hair_bangs!
    fh = front_hair_src.copy()
    fh_r, fh_g, fh_b, fh_a = fh[:, :, 0], fh[:, :, 1], fh[:, :, 2], fh[:, :, 3]

    # Strictly isolate the two pink roses (excluding yellow-gold beads where R>180, G>140, B<140 or x<461!)
    rose_region = (xx >= 460) & (yy <= 186) & (fh_a > 10)
    is_gold_bead = ((fh_r > 145) & (fh_g > 110) & (fh_b < 155) & ((fh_r - fh_b) > 35)) | ((xx < 467) & (yy < 132) & (fh_g > 140) & (fh_b < 170))
    pink_core = rose_region & (fh_r > fh_g + 12) & (fh_b > 118) & (~is_gold_bead)
    pink_im = Image.fromarray((pink_core.astype(np.uint8) * 255)).filter(ImageFilter.MaxFilter(3))
    not_green_hair = ~((fh_g > fh_r + 8) & (fh_r < 175))
    rose_mask = (np.array(pink_im) > 127) & rose_region & not_green_hair & (~is_gold_bead)

    headdress = empty_layer()
    headdress[rose_mask] = fh[rose_mask]
    parts_data['headdress_roses'] = keep_top_components(headdress, 1)

    # Build a bead-free left crown donor BEFORE mirroring onto the right crown behind headdress_roses!
    donor_fh = fh.copy()
    # Detect warm golden-brown beads on the left crown (xx < 432, yy < 190)
    left_crown_bead = (
        (xx < 432) & (yy < 192) & (donor_fh[:, :, 3] > 20)
        & ((donor_fh[:, :, 0] > donor_fh[:, :, 1] - 4) & (donor_fh[:, :, 0] > donor_fh[:, :, 2] + 35))
    )
    # Dilate bead mask slightly (5x5) to catch dark bead outlines too
    bead_dil = np.array(Image.fromarray((left_crown_bead.astype(np.uint8) * 255)).filter(ImageFilter.MaxFilter(5))) > 127
    # Replace gold beads on donor_fh with smooth sage-green hair sampled 8px horizontally inward (+8px toward center)
    bead_ys, bead_xs = np.where(bead_dil)
    for by, bx in zip(bead_ys, bead_xs):
        sx = min(430, bx + 10)
        if donor_fh[by, sx, 3] > 180 and donor_fh[by, sx, 1] > donor_fh[by, sx, 0]:
            donor_fh[by, bx, :3] = donor_fh[by, sx, :3]
        else:
            donor_fh[by, bx, :3] = np.array([124.0, 152.0, 114.0])

    # Now mirror bead-free left crown onto the right crown behind headdress_roses!
    hair_for_bangs = fh.copy()
    mirrored_fh = donor_fh[:, ::-1, :]
    # Also erase any residual rose outline + adjacent stray gold bead pixels right behind the roses
    erase_rose_core = rose_region & ((fh_r > fh_g + 8) | is_gold_bead)
    erase_rose = (np.array(Image.fromarray((erase_rose_core.astype(np.uint8) * 255)).filter(ImageFilter.MaxFilter(7))) > 127) & (xx >= 454) & (yy <= 188)
    rose_fill = erase_rose & (mirrored_fh[:, :, 3] > 20)
    hair_for_bangs[rose_fill] = mirrored_fh[rose_fill]
    hair_for_bangs[erase_rose & (~rose_fill), 3] = 0.0

    # Gently smooth the transition seam on the right crown patch (x=456..515, y=88..184)
    patch_im = Image.fromarray(np.clip(np.round(hair_for_bangs[88:186, 454:518]), 0, 255).astype(np.uint8), 'RGBA')
    patch_blur = np.array(patch_im.filter(ImageFilter.GaussianBlur(0.6)), dtype=np.float32)
    seam_m = erase_rose[88:186, 454:518] & (hair_for_bangs[88:186, 454:518, 3] > 20)
    hair_for_bangs[88:186, 454:518, :3][seam_m] = (
        hair_for_bangs[88:186, 454:518, :3][seam_m] * 0.55 + patch_blur[:, :, :3][seam_m] * 0.45
    )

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

    # 17. Assemble 50-part Commercial Schema-2 rig.json (ALL parts opacity=1, matching langcore & dafeiyu!)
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
        ('blush_R', 'Right Cheek Blush', '右脸颊红晕', 'face', 15, [405.0, 203.5], 6, 4, True, 1),
        ('blush_L', 'Left Cheek Blush', '左脸颊红晕', 'face', 16, [459.0, 203.5], 6, 4, True, 1),
        ('nose', 'Nose', '鼻尖', 'face', 17, [432.0, 207.0], 2, 2, True, 1),
        ('eye_R_sclera', 'Right Sclera', '右眼白（蒙版）', 'face', 18, [407.0, 189.0], 8, 4, True, 1),
        ('eye_L_sclera', 'Left Sclera', '左眼白（蒙版）', 'face', 19, [457.0, 189.0], 8, 4, True, 1),
        ('eye_R_iris', 'Right Iris Base', '右浅绿虹膜底', 'face', 20, [408.0, 190.0], 6, 6, True, 1),
        ('eye_L_iris', 'Left Iris Base', '左浅绿虹膜底', 'face', 21, [456.0, 190.0], 6, 6, True, 1),
        ('eye_R_pupil', 'Right Pupil', '右独立瞳孔', 'face', 22, [408.0, 190.1], 4, 4, True, 1),
        ('eye_L_pupil', 'Left Pupil', '左独立瞳孔', 'face', 23, [456.0, 190.1], 4, 4, True, 1),
        ('eye_R_highlight_sub', 'Right Eye Sub Highlight', '右眼副高光', 'face', 24, [410.7, 192.9], 4, 4, True, 1),
        ('eye_L_highlight_sub', 'Left Eye Sub Highlight', '左眼副高光', 'face', 25, [458.7, 192.9], 4, 4, True, 1),
        ('eye_R_highlight_main', 'Right Eye Main Highlight', '右眼主高光', 'face', 26, [405.1, 187.5], 4, 4, True, 1),
        ('eye_L_highlight_main', 'Left Eye Main Highlight', '左眼主高光', 'face', 27, [453.1, 187.5], 4, 4, True, 1),
        ('eye_R_starry', 'Right Starry Eye', '右星星眼特效', 'face', 28, [408.0, 190.0], 4, 4, True, 1),
        ('eye_L_starry', 'Left Starry Eye', '左星星眼特效', 'face', 29, [456.0, 190.0], 4, 4, True, 1),
        ('eye_R_lashes_lower', 'Right Lower Lashes', '右下睫毛', 'face', 30, [407.0, 196.5], 6, 2, True, 1),
        ('eye_L_lashes_lower', 'Left Lower Lashes', '左下睫毛', 'face', 31, [457.0, 196.5], 6, 2, True, 1),
        ('eye_R_lashes_upper', 'Right Upper Lashes', '右上睫毛（透眼）', 'face', 32, [407.0, 185.0], 8, 4, True, 1),
        ('eye_L_lashes_upper', 'Left Upper Lashes', '左上睫毛（透眼）', 'face', 33, [457.0, 185.0], 8, 4, True, 1),
        ('eye_R_crease', 'Right Eyelid Crease', '右双眼皮褶', 'face', 34, [407.0, 177.5], 6, 2, True, 1),
        ('eye_L_crease', 'Left Eyelid Crease', '左双眼皮褶', 'face', 35, [457.0, 177.5], 6, 2, True, 1),
        ('eye_R_closed', 'Right Closed Eye', '右闭眼弧线', 'face', 36, [407.0, 189.0], 8, 4, True, 1),
        ('eye_L_closed', 'Left Closed Eye', '左闭眼弧线', 'face', 37, [457.0, 189.0], 8, 4, True, 1),
        ('mouth_cavity', 'Mouth Cavity', '口腔底（蒙版）', 'face', 38, [432.0, 222.0], 8, 6, True, 1),
        ('mouth_tongue', 'Mouth Tongue', '舌头', 'face', 39, [432.0, 225.0], 6, 4, True, 1),
        ('mouth_teeth', 'Mouth Teeth', '上排牙齿', 'face', 40, [432.0, 219.0], 6, 2, True, 1),
        ('mouth_lip_open', 'Open Mouth Lips', '张口唇线', 'face', 41, [432.0, 222.0], 8, 6, True, 1),
        ('mouth_pout', 'Pout O-Mouth', '嘟嘴 O 型口', 'face', 42, [432.0, 223.0], 8, 4, True, 1),
        ('mouth_closed', 'Closed Smile Mouth', '闭口微笑', 'face', 43, [432.0, 222.5], 8, 4, True, 1),
        ('brow_R', 'Right Eyebrow', '右眉（透眉）', 'face', 44, [408.0, 171.5], 8, 2, True, 1),
        ('brow_L', 'Left Eyebrow', '左眉（透眉）', 'face', 45, [456.0, 171.5], 8, 2, True, 1),
        ('hair_side_R', 'Right Side Lock & Chest Braid', '右侧发与胸前细辫', 'hair', 46, [378.0, 195.0], 10, 14, True, 1),
        ('hair_side_L', 'Left Side Lock', '左侧发', 'hair', 47, [486.0, 195.0], 10, 14, True, 1),
        ('hair_bangs', 'Front Bangs & Crown', '前刘海与顶发', 'hair', 48, [432.0, 130.0], 14, 12, True, 1),
        ('headdress_roses', 'Pink Rose Cluster', '粉色玫瑰头饰', 'accessory', 49, [480.0, 142.0], 8, 8, True, 1),
    ]

    # Remove stale PNGs in PARTS_DIR first
    for f in os.listdir(PARTS_DIR):
        if f.endswith('.png'):
            os.remove(os.path.join(PARTS_DIR, f))

    rig_parts = []
    cavity_bounds = None
    for (pid, name, name_zh, group, z, pivot, cols, rows, visible, opacity) in SPECS:
        # Lock mouth_lip_open to the EXACT bounding box of mouth_cavity so WebGLRenderer's
        # MOUTH_CAVITY deformation (topY = b.y + b.h*0.24, boxCx) stays 100% locked with zero drift!
        fixed_b = cavity_bounds if pid == 'mouth_lip_open' else None
        bounds = save_cropped_part(parts_data[pid], pid, fixed_bounds=fixed_b)
        if pid == 'mouth_cavity':
            cavity_bounds = bounds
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
        'modelName': '伊登 Idunn · Commercial NB3 Live2D (50 Parts · Layered Pupils)',
        'version': '1.2.1-nb3-clean-lashes',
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

    # 18. Render Sanity Composites + Wink Simulation + Eye Gaze Parallax Verification Sheet!
    def shift_layer(layer, dx, dy):
        if dx == 0 and dy == 0:
            return layer
        im = Image.fromarray(np.clip(np.round(layer), 0, 255).astype(np.uint8), 'RGBA')
        shifted = Image.new('RGBA', (W, H), (0, 0, 0, 0))
        shifted.paste(im, (int(round(dx)), int(round(dy))))
        return np.array(shifted, dtype=np.float32)

    def compose_parts(override_opacity=None, gaze=(0.0, 0.0), shifts=None):
        override_opacity = override_opacity or {}
        shifts = shifts or {}
        gx, gy = gaze
        # Default neutral resting opacities (mirroring WebGLRenderer idle state)
        default_op = {
            'blush_R': 0.2, 'blush_L': 0.2,
            'eye_R_starry': 0.0, 'eye_L_starry': 0.0,
            'eye_R_closed': 0.0, 'eye_L_closed': 0.0,
            'mouth_cavity': 0.0, 'mouth_tongue': 0.0, 'mouth_teeth': 0.0,
            'mouth_lip_open': 0.0, 'mouth_pout': 0.0,
        }
        canvas = np.zeros((H, W, 4), dtype=np.float32)
        canvas[:, :, :3] = 245.0
        canvas[:, :, 3] = 255.0
        sclera_mask = np.clip((parts_data['eye_R_sclera'][:, :, 3] + parts_data['eye_L_sclera'][:, :, 3]) / 255.0, 0.0, 1.0)
        for p in sorted(rig_parts, key=lambda x: x['zIndex']):
            pid = p['id']
            op = override_opacity.get(pid, default_op.get(pid, 1.0))
            if op <= 0:
                continue
            layer = parts_data[pid].copy()
            if pid in shifts:
                sx, sy = shifts[pid]
                layer = shift_layer(layer, sx, sy)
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
    # Playful Wink simulation matching WebGLRenderer exact rules:
    # eye_L closed, eye_L_crease at 0.30 opacity shifted +10px down, blush at 0.80, open smile mouth, headdress bounced!
    wink_im = compose_parts(
        override_opacity={
            'blush_R': 0.82, 'blush_L': 0.82,
            'eye_L_sclera': 0, 'eye_L_iris': 0, 'eye_L_pupil': 0,
            'eye_L_highlight_main': 0, 'eye_L_highlight_sub': 0,
            'eye_L_lashes_upper': 0, 'eye_L_lashes_lower': 0,
            'eye_L_crease': 0.30, 'eye_L_closed': 1.0,
            'mouth_closed': 0,
            'mouth_cavity': 1, 'mouth_teeth': 1, 'mouth_tongue': 1, 'mouth_lip_open': 1,
        },
        shifts={
            'eye_L_crease': (0, 10),
            'headdress_roses': (3, -3),
        },
    )
    starry_im = compose_parts({'eye_R_starry': 1, 'eye_L_starry': 1, 'blush_R': 0.6, 'blush_L': 0.6, 'mouth_closed': 0, 'mouth_pout': 1})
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

    # 6-way face & Wink + Pupil-Gaze verification strip
    fbox = (362, 100, 520, 252)
    fw, fh_box = fbox[2] - fbox[0], fbox[3] - fbox[1]
    scale = 3
    strip = Image.new('RGB', (fw * scale * 6, fh_box * scale), (245, 245, 250))
    draw = ImageDraw.Draw(strip)
    labels = ['Neutral', 'Playful Wink', 'Gaze Left', 'Gaze Right', 'Gaze Up', 'Starry Pout']
    for i, (lbl, im) in enumerate(zip(labels, [neutral_im, wink_im, gaze_left, gaze_right, gaze_up, starry_im])):
        crop = im.crop(fbox).resize((fw * scale, fh_box * scale), Image.Resampling.NEAREST)
        strip.paste(crop, (i * fw * scale, 0))
        draw.rectangle([i * fw * scale + 6, 6, i * fw * scale + 126, 24], fill=(28, 36, 32))
        draw.text((i * fw * scale + 12, 9), lbl, fill=(245, 250, 245))
    strip.save(os.path.join(INTER_DIR, 'rig_sanity_faces.png'))
    print(f'Successfully extracted {len(rig_parts)} scrubbed parts + rig.json + avatar.png!')


if __name__ == '__main__':
    main()
