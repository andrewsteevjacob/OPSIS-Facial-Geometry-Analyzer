"""
OPSIS — Facial Geometry Analyzer (Enhanced Edition)
─────────────────────────────────────────────────
Step 1 : Face camera directly → press SPACE
Step 2 : Turn 45° to one side → press SPACE
Results: printed to terminal with top‑10 improvements, potential rating & skin tone

Run : python3 opsis.py
Quit: press Q at any time
"""

# ══════════════════════════════════════════════════════════
# IMPORTS
# ══════════════════════════════════════════════════════════
import cv2
import math
import os
import numpy as np
import mediapipe as mp

# ══════════════════════════════════════════════════════════
# CONFIG
# ══════════════════════════════════════════════════════════
MODEL_FILE = "face_landmarker.task"   # download from MediaPipe

# ══════════════════════════════════════════════════════════
# MEDIAPIPE SETUP
# ══════════════════════════════════════════════════════════
BaseOptions        = mp.tasks.BaseOptions
FaceLandmarker     = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOpts = mp.tasks.vision.FaceLandmarkerOptions
RunningMode        = mp.tasks.vision.RunningMode

# ══════════════════════════════════════════════════════════
# LANDMARK INDICES (MediaPipe 478‑point model)
# ══════════════════════════════════════════════════════════
FOREHEAD_TOP      = 10
CHIN_BOTTOM       = 152
LEFT_CHEEK_OUTER  = 234
RIGHT_CHEEK_OUTER = 454
LEFT_JAW_CORNER   = 172
RIGHT_JAW_CORNER  = 397
LEFT_EYE_INNER    = 133
LEFT_EYE_OUTER    = 33
RIGHT_EYE_INNER   = 362
RIGHT_EYE_OUTER   = 263
NOSE_TIP          = 4
NOSE_BASE         = 2
LEFT_NOSTRIL      = 129
RIGHT_NOSTRIL     = 358
LEFT_LIP_CORNER   = 61
RIGHT_LIP_CORNER  = 291
UPPER_LIP_CENTER  = 13
LEFT_BROW_INNER   = 55
LEFT_BROW_PEAK    = 67
LEFT_BROW_OUTER   = 52
RIGHT_BROW_INNER  = 285
RIGHT_BROW_PEAK   = 297
RIGHT_BROW_OUTER  = 282
LEFT_TEMPLE       = 162
RIGHT_TEMPLE      = 389
LEFT_CHIN_EDGE    = 149
RIGHT_CHIN_EDGE   = 378

# Additional contour points for smoother cutout
LEFT_CHEEK_HIGH   = 116   # upper cheekbone
RIGHT_CHEEK_HIGH  = 345
LEFT_JAW_MID      = 136   # mid jaw
RIGHT_JAW_MID     = 365

# Face contour (16 points) for realistic cutout
CONTOUR_INDICES = [
    FOREHEAD_TOP,          # 0
    LEFT_TEMPLE,           # 1
    LEFT_CHEEK_HIGH,       # 2
    LEFT_CHEEK_OUTER,      # 3
    LEFT_JAW_MID,          # 4
    LEFT_JAW_CORNER,       # 5
    LEFT_CHIN_EDGE,        # 6
    CHIN_BOTTOM,           # 7
    RIGHT_CHIN_EDGE,       # 8
    RIGHT_JAW_CORNER,      # 9
    RIGHT_JAW_MID,         # 10
    RIGHT_CHEEK_OUTER,     # 11
    RIGHT_CHEEK_HIGH,      # 12
    RIGHT_TEMPLE,          # 13
]

# ══════════════════════════════════════════════════════════
# UTILITIES
# ══════════════════════════════════════════════════════════
def pt(lm, idx, w, h):
    """Convert normalised landmark to pixel coordinates."""
    p = lm[idx]
    return p.x * w, p.y * h

def dist(a, b):
    """Euclidean distance."""
    return math.hypot(a[0]-b[0], a[1]-b[1])

def clamp(v, lo=0.0, hi=10.0):
    return round(max(lo, min(hi, float(v))), 2)

def overlay_transparent(background, overlay, x, y, alpha=1.0):
    """Blend overlay onto background at (x,y) with alpha."""
    if overlay is None: return background
    h, w = overlay.shape[:2]
    if x + w > background.shape[1] or y + h > background.shape[0]: return background
    roi = background[y:y+h, x:x+w]
    overlay_bgr = overlay[:,:,:3]
    if overlay.shape[2] == 4:
        alpha_mask = overlay[:,:,3] / 255.0 * alpha
    else:
        alpha_mask = np.ones((h,w), dtype=np.float32) * alpha
    for c in range(3):
        roi[:,:,c] = (1 - alpha_mask) * roi[:,:,c] + alpha_mask * overlay_bgr[:,:,c]
    background[y:y+h, x:x+w] = roi
    return background

def transparent_circle(img, center, radius, color, alpha=0.4):
    """Draw a semi‑transparent circle."""
    overlay = img.copy()
    cv2.circle(overlay, center, radius, color, -1)
    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)

def transparent_polygon(img, pts, color, alpha=0.3):
    """Fill a polygon with semi‑transparent color."""
    overlay = img.copy()
    cv2.fillPoly(overlay, [np.array(pts, dtype=np.int32)], color)
    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)

# ══════════════════════════════════════════════════════════
# ALIGNMENT CHECKS
# ══════════════════════════════════════════════════════════
def check_front(lm, w, h):
    nx, ny = pt(lm, NOSE_TIP, w, h)
    cx, cy = w/2, h/2
    if abs(nx-cx)/w > 0.12 or abs(ny-cy)/h > 0.15:
        return False, "Centre your face"
    fh = dist(pt(lm, FOREHEAD_TOP, w, h), pt(lm, CHIN_BOTTOM, w, h))
    if fh < h*0.28: return False, "Move closer"
    if fh > h*0.85: return False, "Move back"
    lo, ro = pt(lm, LEFT_EYE_OUTER, w, h), pt(lm, RIGHT_EYE_OUTER, w, h)
    ew = abs(lo[0]-ro[0]) or 1
    if math.degrees(math.atan(abs(lo[1]-ro[1])/ew)) > 8:
        return False, "Straighten head"
    emx = (lo[0]+ro[0])/2
    if abs(nx-emx)/ew > 0.15:
        return False, "Face camera directly"
    return True, "READY"

def check_side(lm, w, h):
    nx, _ = pt(lm, NOSE_TIP, w, h)
    lo, ro = pt(lm, LEFT_EYE_OUTER, w, h), pt(lm, RIGHT_EYE_OUTER, w, h)
    emx = (lo[0]+ro[0])/2
    ew  = abs(lo[0]-ro[0]) or 1
    fh = dist(pt(lm, FOREHEAD_TOP, w, h), pt(lm, CHIN_BOTTOM, w, h))
    if fh < h*0.22: return False, "Move closer"
    off = abs(nx-emx)/ew
    if off < 0.30: return False, "Turn 45° to one side"
    if off > 1.10: return False, "Turn back slightly"
    return True, "READY"

# ══════════════════════════════════════════════════════════
# SCORING FUNCTIONS (identical to original)
# ══════════════════════════════════════════════════════════
def face_shape(lm, w, h):
    fl = dist(pt(lm, FOREHEAD_TOP, w, h),      pt(lm, CHIN_BOTTOM, w, h))
    fw = dist(pt(lm, LEFT_TEMPLE, w, h),        pt(lm, RIGHT_TEMPLE, w, h))
    cw = dist(pt(lm, LEFT_CHEEK_OUTER, w, h),   pt(lm, RIGHT_CHEEK_OUTER, w, h))
    jw = dist(pt(lm, LEFT_JAW_CORNER, w, h),    pt(lm, RIGHT_JAW_CORNER, w, h))
    if cw == 0: return "Oval", {}
    lr = fl/cw
    fr = fw/cw
    jr = jw/cw
    ratios = {"length": round(lr,2), "forehead": round(fr,2), "jaw": round(jr,2)}
    if lr < 1.05:                    return "Round",   ratios
    if jr > 0.85 and fr > 0.85:     return "Square",  ratios
    if fr > 0.85 and jr < 0.75:     return "Heart",   ratios
    if cw > fw and lr > 1.2:        return "Diamond", ratios
    return "Oval", ratios

def score_golden(lm, w, h):
    fh  = dist(pt(lm, FOREHEAD_TOP,w,h),  pt(lm, CHIN_BOTTOM,w,h))
    cw  = dist(pt(lm, LEFT_CHEEK_OUTER,w,h), pt(lm, RIGHT_CHEEK_OUTER,w,h))
    lew = dist(pt(lm, LEFT_EYE_INNER,w,h),  pt(lm, LEFT_EYE_OUTER,w,h))
    rew = dist(pt(lm, RIGHT_EYE_INNER,w,h), pt(lm, RIGHT_EYE_OUTER,w,h))
    aew = (lew+rew)/2
    ieg = dist(pt(lm, LEFT_EYE_INNER,w,h),  pt(lm, RIGHT_EYE_INNER,w,h))
    esp = dist(pt(lm, LEFT_EYE_OUTER,w,h),  pt(lm, RIGHT_EYE_OUTER,w,h))
    mw  = dist(pt(lm, LEFT_LIP_CORNER,w,h), pt(lm, RIGHT_LIP_CORNER,w,h))
    nw  = dist(pt(lm, LEFT_NOSTRIL,w,h),    pt(lm, RIGHT_NOSTRIL,w,h))
    fw2 = dist(pt(lm, LEFT_TEMPLE,w,h),     pt(lm, RIGHT_TEMPLE,w,h))
    lby = pt(lm, LEFT_BROW_PEAK,w,h)[1];  rby = pt(lm, RIGHT_BROW_PEAK,w,h)[1]
    aby = (lby+rby)/2
    fty = pt(lm, FOREHEAD_TOP,w,h)[1];    nby = pt(lm, NOSE_BASE,w,h)[1]
    cy2 = pt(lm, CHIN_BOTTOM,w,h)[1];     uly = pt(lm, UPPER_LIP_CENTER,w,h)[1]
    foreh = abs(aby-fty);  midh = abs(nby-aby);  lowh = abs(cy2-nby)
    n2l   = abs(uly-nby);  l2c  = abs(cy2-uly)
    s = []
    if midh>0 and lowh>0 and foreh>0:
        s.append(max(0, 10-abs(foreh/midh-1.0)*12))
        s.append(max(0, 10-abs(midh/lowh-1.0)*12))
    if cw>0:  s.append(max(0, 10-abs(esp/cw-0.46)*30))
    if nw>0:  s.append(max(0, 10-abs(mw/nw-1.5)*10))
    if aew>0: s.append(max(0, 10-abs(ieg/aew-1.0)*8))
    if l2c>0: s.append(max(0, 10-abs(n2l/l2c-0.6)*12))
    if cw>0:  s.append(max(0, 10-abs(fh/cw-1.4)*7))
    if cw>0:  s.append(max(0, 10-abs(fw2/cw-0.87)*22))
    return clamp(sum(s)/len(s)) if s else 5.0

def score_symmetry(lm, w, h):
    mx = (pt(lm,LEFT_CHEEK_OUTER,w,h)[0]+pt(lm,RIGHT_CHEEK_OUTER,w,h)[0])/2
    cw = dist(pt(lm,LEFT_CHEEK_OUTER,w,h), pt(lm,RIGHT_CHEEK_OUTER,w,h)) or 1
    pairs = [
        (LEFT_EYE_OUTER,  RIGHT_EYE_OUTER),
        (LEFT_EYE_INNER,  RIGHT_EYE_INNER),
        (LEFT_BROW_PEAK,  RIGHT_BROW_PEAK),
        (LEFT_BROW_INNER, RIGHT_BROW_INNER),
        (LEFT_CHEEK_OUTER,RIGHT_CHEEK_OUTER),
        (LEFT_LIP_CORNER, RIGHT_LIP_CORNER),
        (LEFT_JAW_CORNER, RIGHT_JAW_CORNER),
        (LEFT_TEMPLE,     RIGHT_TEMPLE),
    ]
    vals = []
    for li, ri in pairs:
        lx = pt(lm,li,w,h)[0];  rx = pt(lm,ri,w,h)[0]
        vals.append(abs(abs(lx-mx)-abs(rx-mx))/cw)
    avg = sum(vals)/len(vals)
    return clamp(10 - avg*100)

def score_jaw(front_lm, fw, fh, side_lm, sw, sh):
    cw = dist(pt(front_lm,LEFT_CHEEK_OUTER,fw,fh), pt(front_lm,RIGHT_CHEEK_OUTER,fw,fh))
    jw = dist(pt(front_lm,LEFT_JAW_CORNER,fw,fh),  pt(front_lm,RIGHT_JAW_CORNER,fw,fh))
    chiw = dist(pt(front_lm,LEFT_CHIN_EDGE,fw,fh), pt(front_lm,RIGHT_CHIN_EDGE,fw,fh))
    fscore = 5.0
    if cw>0 and jw>0:
        ts = max(0, 10-abs(jw/cw-0.67)*22)
        cs = max(0, 10-abs(chiw/(jw or 1)-0.40)*16)
        fscore = ts*0.6+cs*0.4
    sscore = 5.0
    if side_lm is not None:
        njc = pt(side_lm,LEFT_JAW_CORNER,sw,sh)
        fjc = pt(side_lm,RIGHT_JAW_CORNER,sw,sh)
        nck = pt(side_lm,LEFT_CHEEK_OUTER,sw,sh)
        chin= pt(side_lm,CHIN_BOTTOM,sw,sh)
        fore= pt(side_lm,FOREHEAD_TOP,sw,sh)
        faceH = dist(fore,chin)
        if faceH>0:
            yd   = abs(njc[1]-fjc[1])/faceH
            drop = abs(njc[1]-nck[1])/faceH
            as_s = max(0, 10-abs(yd-0.09)*40)
            dr_s = max(0, 10-abs(drop-0.22)*20)
            sscore = as_s*0.55+dr_s*0.45
    return clamp(fscore*0.55+sscore*0.45)

def score_eyes(lm, w, h):
    lei = pt(lm,LEFT_EYE_INNER,w,h);   leo = pt(lm,LEFT_EYE_OUTER,w,h)
    rei = pt(lm,RIGHT_EYE_INNER,w,h);  reo = pt(lm,RIGHT_EYE_OUTER,w,h)
    lew = dist(lei,leo);  rew = dist(rei,reo)
    if lew==0 or rew==0: return 5.0
    aew = (lew+rew)/2
    ieg = dist(lei,rei)
    gap_s  = max(0, 10-abs(ieg/aew-1.0)*6)
    size_s = max(0, 10-abs(lew-rew)/aew*14)
    aln_s  = max(0, 10-abs(lei[1]-rei[1])/aew*10)
    return clamp(gap_s*0.5+size_s*0.25+aln_s*0.25)

def score_nose(lm, w, h):
    nw  = dist(pt(lm,LEFT_NOSTRIL,w,h), pt(lm,RIGHT_NOSTRIL,w,h))
    nh  = dist(pt(lm,NOSE_BASE,w,h),    pt(lm,NOSE_TIP,w,h))
    cw  = dist(pt(lm,LEFT_CHEEK_OUTER,w,h), pt(lm,RIGHT_CHEEK_OUTER,w,h))
    fh  = dist(pt(lm,FOREHEAD_TOP,w,h), pt(lm,CHIN_BOTTOM,w,h))
    if cw==0 or fh==0: return 5.0
    ws = max(0, 10-abs(nw/cw-0.275)*26)
    hs = max(0, 10-abs(nh/fh-0.20)*34)
    return clamp((ws+hs)/2)

def score_lips(lm, w, h):
    mw = dist(pt(lm,LEFT_LIP_CORNER,w,h), pt(lm,RIGHT_LIP_CORNER,w,h))
    lec = ((pt(lm,LEFT_EYE_INNER,w,h)[0]+pt(lm,LEFT_EYE_OUTER,w,h)[0])/2,
           (pt(lm,LEFT_EYE_INNER,w,h)[1]+pt(lm,LEFT_EYE_OUTER,w,h)[1])/2)
    rec = ((pt(lm,RIGHT_EYE_INNER,w,h)[0]+pt(lm,RIGHT_EYE_OUTER,w,h)[0])/2,
           (pt(lm,RIGHT_EYE_INNER,w,h)[1]+pt(lm,RIGHT_EYE_OUTER,w,h)[1])/2)
    ipd = dist(lec,rec)
    if ipd==0: return 5.0
    return clamp(10-abs(mw/ipd-1.0)*8)

def score_eyebrows(lm, w, h):
    fh = dist(pt(lm,FOREHEAD_TOP,w,h), pt(lm,CHIN_BOTTOM,w,h))
    if fh==0: return 5.0
    lbi=pt(lm,LEFT_BROW_INNER,w,h); lbp=pt(lm,LEFT_BROW_PEAK,w,h); lbo=pt(lm,LEFT_BROW_OUTER,w,h)
    rbi=pt(lm,RIGHT_BROW_INNER,w,h); rbp=pt(lm,RIGHT_BROW_PEAK,w,h); rbo=pt(lm,RIGHT_BROW_OUTER,w,h)
    leo_pt=pt(lm,LEFT_EYE_OUTER,w,h); reo_pt=pt(lm,RIGHT_EYE_OUTER,w,h)
    lei_pt=pt(lm,LEFT_EYE_INNER,w,h); rei_pt=pt(lm,RIGHT_EYE_INNER,w,h)
    larch = (lbi[1]-lbp[1])/fh
    rarch = (rbi[1]-rbp[1])/fh
    arch_s = (max(0,10-abs(larch-0.095)*80)+max(0,10-abs(rarch-0.095)*80))/2
    sym_s  = max(0, 10-abs(larch-rarch)*120)
    lgap = (leo_pt[1]-lbp[1])/fh; rgap = (reo_pt[1]-rbp[1])/fh
    gap_s = max(0, 10-abs((lgap+rgap)/2-0.17)*55)
    lbw=dist(lbi,lbo); rbw=dist(rbi,rbo)
    lew=dist(lei_pt,leo_pt); rew=dist(rei_pt,reo_pt)
    lr  = (lbw/(lew or 1)+rbw/(rew or 1))/2
    len_s = max(0, 10-abs(lr-1.05)*14)
    return clamp(arch_s*0.30+sym_s*0.30+gap_s*0.25+len_s*0.15)

def score_harmony(lm, w, h):
    fh = dist(pt(lm,FOREHEAD_TOP,w,h), pt(lm,CHIN_BOTTOM,w,h))
    cw = dist(pt(lm,LEFT_CHEEK_OUTER,w,h), pt(lm,RIGHT_CHEEK_OUTER,w,h))
    if fh==0 or cw==0: return 5.0
    nw = dist(pt(lm,LEFT_NOSTRIL,w,h), pt(lm,RIGHT_NOSTRIL,w,h))
    nh = dist(pt(lm,NOSE_BASE,w,h),    pt(lm,NOSE_TIP,w,h))
    mw = dist(pt(lm,LEFT_LIP_CORNER,w,h), pt(lm,RIGHT_LIP_CORNER,w,h))
    lec=((pt(lm,LEFT_EYE_INNER,w,h)[0]+pt(lm,LEFT_EYE_OUTER,w,h)[0])/2,
         (pt(lm,LEFT_EYE_INNER,w,h)[1]+pt(lm,LEFT_EYE_OUTER,w,h)[1])/2)
    rec=((pt(lm,RIGHT_EYE_INNER,w,h)[0]+pt(lm,RIGHT_EYE_OUTER,w,h)[0])/2,
         (pt(lm,RIGHT_EYE_INNER,w,h)[1]+pt(lm,RIGHT_EYE_OUTER,w,h)[1])/2)
    ipd = dist(lec,rec)
    uly = pt(lm,UPPER_LIP_CENTER,w,h)[1]
    cy  = pt(lm,CHIN_BOTTOM,w,h)[1]
    nby = pt(lm,NOSE_BASE,w,h)[1]
    lfw = dist(pt(lm,LEFT_TEMPLE,w,h), pt(lm,RIGHT_TEMPLE,w,h))
    bpy = (pt(lm,LEFT_BROW_PEAK,w,h)[1]+pt(lm,RIGHT_BROW_PEAK,w,h)[1])/2
    foreh = abs(bpy-pt(lm,FOREHEAD_TOP,w,h)[1])
    lowh  = abs(cy-nby);  chinh = abs(cy-uly)
    s = []
    if cw>0:   s.append(max(0,10-abs(nw/cw-0.275)*26))
    if fh>0:   s.append(max(0,10-abs(nh/fh-0.20)*34))
    if ipd>0:  s.append(max(0,10-abs(mw/ipd-1.0)*8))
    if lowh>0: s.append(max(0,10-abs(chinh/lowh-0.60)*16))
    if fh>0:   s.append(max(0,10-abs(foreh/fh-0.33)*28))
    return clamp(sum(s)/len(s)) if s else 5.0

def compute_scores(flm, fw, fh, slm, sw, sh):
    shape_name, ratios = face_shape(flm, fw, fh)
    golden   = score_golden(flm, fw, fh)
    symmetry = score_symmetry(flm, fw, fh)
    jaw      = score_jaw(flm, fw, fh, slm, sw, sh)
    eyes     = score_eyes(flm, fw, fh)
    nose     = score_nose(flm, fw, fh)
    lips     = score_lips(flm, fw, fh)
    eyebrows = score_eyebrows(flm, fw, fh)
    harmony  = score_harmony(flm, fw, fh)
    overall = clamp(
        golden*0.18 + symmetry*0.20 + jaw*0.18 +
        eyes*0.10   + nose*0.08     + lips*0.06 +
        eyebrows*0.10 + harmony*0.10
    )
    return dict(shape=shape_name, ratios=ratios, overall=overall,
                golden=golden, symmetry=symmetry, jaw=jaw,
                eyes=eyes, nose=nose, lips=lips,
                eyebrows=eyebrows, harmony=harmony)

# ══════════════════════════════════════════════════════════
# ENHANCED DRAWING (realistic cutout, nose dot, eye line)
# ══════════════════════════════════════════════════════════
def draw_face_cutout(frame, lm, w, h, color):
    """Draw a realistic face silhouette using contour landmarks."""
    if lm is None: return
    pts = []
    for idx in CONTOUR_INDICES:
        x, y = pt(lm, idx, w, h)
        pts.append([int(x), int(y)])
    transparent_polygon(frame, pts, color, alpha=0.25)

def draw_eye_guideline(frame, lm, w, h, color=(255,255,255)):
    """Draw a horizontal line through outer eye corners + ticks."""
    if lm is None: return
    le = pt(lm, LEFT_EYE_OUTER, w, h)
    re = pt(lm, RIGHT_EYE_OUTER, w, h)
    le_int = (int(le[0]), int(le[1]))
    re_int = (int(re[0]), int(re[1]))
    cv2.line(frame, le_int, re_int, color, 1, cv2.LINE_AA)
    # small ticks at ends
    cv2.line(frame, (le_int[0], le_int[1]-5), (le_int[0], le_int[1]+5), color, 1, cv2.LINE_AA)
    cv2.line(frame, (re_int[0], re_int[1]-5), (re_int[0], re_int[1]+5), color, 1, cv2.LINE_AA)

def draw_nose_dot(frame, lm, w, h, color=(255,255,255)):
    """Draw a dot at the nose tip."""
    if lm is None: return
    nx, ny = pt(lm, NOSE_TIP, w, h)
    transparent_circle(frame, (int(nx), int(ny)), 4, color, alpha=0.6)

def draw_landmarks_transparent(frame, lm, w, h):
    """Draw all 478 landmarks as semi‑transparent white dots."""
    if lm is None: return
    for l in lm:
        x, y = int(l.x * w), int(l.y * h)
        transparent_circle(frame, (x, y), 1, (255,255,255), alpha=0.5)

def draw_guide(frame, step, aligned, msg, lm, w, h):
    """Draw the complete overlay (cutout, guidelines, text)."""
    # Determine cutout color: green if aligned, amber if face but not aligned, red if no face
    if lm is not None:
        cutout_color = (0,215,90) if aligned else (0,195,255)
    else:
        cutout_color = (60,60,200)  # red tone

    # Draw face cutout
    draw_face_cutout(frame, lm, w, h, cutout_color)

    # Draw landmarks (transparent white)
    draw_landmarks_transparent(frame, lm, w, h)

    # Eye guideline and nose dot (only if face detected)
    if lm is not None:
        draw_eye_guideline(frame, lm, w, h)
        draw_nose_dot(frame, lm, w, h)

    # Text overlays
    cx, cy = w//2, int(h*0.50)
    label = "STEP 1 · FACE CAMERA DIRECTLY" if step == 1 else "STEP 2 · TURN 45°"
    top_y = int(cy - h*0.295 - 4)
    cv2.putText(frame, label, (cx-150, top_y-22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255,255,255), 1, cv2.LINE_AA)
    cv2.putText(frame, msg,   (cx-100, top_y-4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255,255,255), 2, cv2.LINE_AA)
    return frame

# ══════════════════════════════════════════════════════════
# SKIN COLOUR DETECTION
# ══════════════════════════════════════════════════════════
def get_skin_color(frame, lm, w, h):
    """Sample a small region on the forehead for average skin colour."""
    if lm is None: return (200,180,160)  # fallback
    fx, fy = pt(lm, FOREHEAD_TOP, w, h)
    nx, ny = pt(lm, NOSE_BASE, w, h)
    # take a 20x20 patch between forehead and nose base
    x1 = int((fx + nx)/2 - 10)
    y1 = int((fy + ny)/2 - 10)
    x2, y2 = x1+20, y1+20
    if x1<0 or y1<0 or x2>=w or y2>=h: return (200,180,160)
    patch = frame[y1:y2, x1:x2]
    avg = patch.mean(axis=(0,1))
    return (int(avg[0]), int(avg[1]), int(avg[2]))

# ══════════════════════════════════════════════════════════
# IMPROVEMENT TIPS GENERATOR (Top 10 with conditions)
# ══════════════════════════════════════════════════════════
def generate_top_10_tips(results):
    tips = []
    scores = results.copy()
    # Define thresholds and actionable advice
    def add_if(condition, tip):
        if condition: tips.append(tip)

    # Symmetry
    sym = scores['symmetry']
    if sym < 7.0:
        tips.append("Sleep on your back to reduce facial asymmetry. Chew food evenly on both sides.")
    elif sym < 8.5:
        tips.append("Slight asymmetry – a side‑part hairstyle can optically balance features.")

    # Jawline
    jaw = scores['jaw']
    if jaw < 6.0:
        tips.append("Lower body fat to 10-12% – this is the #1 way to reveal jaw definition.")
        tips.append("Practise mewing (tongue posture) daily to improve jawline over time.")
    elif jaw < 7.5:
        tips.append("Consider light stubble or a short beard to enhance jaw contour.")

    # Eyes
    eyes = scores['eyes']
    if eyes < 6.5:
        tips.append("Get 8+ hours of sleep and use a cold compress to reduce under‑eye puffiness.")
    if eyes < 8.0:
        tips.append("Well‑groomed eyebrows can make eyes appear more symmetrical and aligned.")

    # Eyebrows
    brow = scores['eyebrows']
    if brow < 7.0:
        tips.append("Get eyebrows professionally shaped – this is the single highest‑ROI grooming change.")

    # Nose
    nose = scores['nose']
    if nose < 6.5:
        tips.append("Hairstyle with volume at the crown can balance a prominent nose.")

    # Lips
    lips = scores['lips']
    if lips < 7.0:
        tips.append("Exfoliate lips weekly and use SPF lip balm daily to improve texture and colour.")

    # Golden Ratio / Harmony
    if scores['golden'] < 7.0 or scores['harmony'] < 7.0:
        tips.append("Brow shaping and the right hairstyle can instantly improve facial thirds.")

    # Skin / bloating
    tips.append("Reduce sodium intake and drink 3L water daily to decrease facial bloating.")
    tips.append("A consistent skincare routine (cleanser, moisturiser, SPF) improves skin texture and radiance.")

    # Additional generic high‑impact
    tips.append("Maintain good posture – forward head posture worsens jawline appearance.")
    tips.append("Use a gua sha or facial massage to reduce puffiness and improve circulation.")

    # Limit to top 10 unique tips
    unique_tips = []
    for t in tips:
        if t not in unique_tips:
            unique_tips.append(t)
    return unique_tips[:10]

def calculate_potential(results):
    """Estimate achievable overall score after optimising modifiable traits."""
    # Each sub-score can be improved by a certain max amount
    improvements = {
        'golden':   0.5,   # mostly bone structure, minimal change
        'symmetry': 0.7,   # posture, chewing habits
        'jaw':      1.8,   # body fat, mewing
        'eyes':     0.5,   # sleep, cold compress
        'nose':     0.2,   # nearly fixed
        'lips':     0.4,   # hydration, care
        'eyebrows': 1.2,   # shaping
        'harmony':  0.6,   # hairstyle, beard
    }
    potential_scores = {}
    for k, v in results.items():
        if k in improvements:
            potential_scores[k] = min(9.8, v + improvements[k])
        else:
            potential_scores[k] = v

    pot_overall = clamp(
        potential_scores['golden']*0.18 + potential_scores['symmetry']*0.20 +
        potential_scores['jaw']*0.18 + potential_scores['eyes']*0.10 +
        potential_scores['nose']*0.08 + potential_scores['lips']*0.06 +
        potential_scores['eyebrows']*0.10 + potential_scores['harmony']*0.10
    )
    return round(pot_overall, 2)

# ══════════════════════════════════════════════════════════
# TERMINAL OUTPUT (styled with colours, skin bar, top‑10, potential)
# ══════════════════════════════════════════════════════════
R="\033[0m"; B="\033[1m"; DIM="\033[2m"
CY="\033[96m"; GD="\033[33m"; GR="\033[92m"; YL="\033[93m"; RD="\033[91m"

HAIRSTYLES = {
    "Oval": {
        "best":  ["Quiff", "Undercut", "Slick back"],
        "avoid": "Very long flat straight styles"
    },
    "Round": {
        "best":  ["High fade", "Pompadour", "Side part"],
        "avoid": "Buzz cut / centre‑parted flat styles"
    },
    "Square": {
        "best":  ["Textured crop", "Faux hawk", "Crew cut"],
        "avoid": "Blunt fringe / bowl cuts"
    },
    "Heart": {
        "best":  ["Curtain bangs", "Medium length", "Side‑swept"],
        "avoid": "Short sides with tall top volume"
    },
    "Diamond": {
        "best":  ["Layered mid‑length", "Side part + volume", "Textured fringe"],
        "avoid": "Sleek flat styles with no volume"
    },
}

def col(score):
    if score >= 7: return GR
    if score >= 5: return YL
    return RD

def grade(score):
    if score >= 8.5: return "A"
    if score >= 7.0: return "B"
    if score >= 5.5: return "C"
    if score >= 4.0: return "D"
    return "F"

def bar(score, w=24):
    f = int(score/10*w)
    return GR+"█"*f + DIM+"░"*(w-f) + R

def print_results(results, skin_bgr):
    W = 70

    # Header
    print(f"\n{GD}{'═'*W}{R}")
    print(f"{B}{GD}  OPSIS  ·  FACIAL GEOMETRY ANALYSIS{R}")
    print(f"{GD}{'═'*W}{R}")

    ov  = results["overall"]
    c   = col(ov)
    t   = "Exceptional" if ov>=8.5 else "Above Average" if ov>=7.0 else "Average" if ov>=5.5 else "Below Average"
    shp = results["shape"]
    stars = "★"*int(round(ov)) + "☆"*(10-int(round(ov)))

    # Skin colour swatch
    r,g,b = skin_bgr[2], skin_bgr[1], skin_bgr[0]  # BGR to RGB
    skin_hex = f"#{r:02x}{g:02x}{b:02x}"
    print(f"\n  {B}OVERALL  {c}{ov:.1f}/10{R}  {DIM}{stars}{R}")
    print(f"  {c}{t}{R}  {CY}{shp} face{R}")
    print(f"  {DIM}Skin tone{R}  \033[48;2;{r};{g};{b}m      \033[0m  {skin_hex}")
    r = results["ratios"]
    print(f"  {DIM}Length:{r.get('length','?')}  Forehead:{r.get('forehead','?')}  Jaw:{r.get('jaw','?')}{R}")

    # Feature scores
    print(f"\n  {DIM}{'─'*(W-2)}{R}")
    print(f"  {B}FEATURE SCORES{R}\n")
    features = [
        ("Golden Ratio",  results["golden"]),
        ("Symmetry",      results["symmetry"]),
        ("Jawline",       results["jaw"]),
        ("Eyes",          results["eyes"]),
        ("Eyebrows",      results["eyebrows"]),
        ("Nose",          results["nose"]),
        ("Lips",          results["lips"]),
        ("Face Harmony",  results["harmony"]),
    ]
    for name, score in features:
        c2 = col(score)
        g  = grade(score)
        print(f"  {B}{name:<16}{R} {bar(score)}  {c2}{score:.1f}{R} {DIM}[{g}]{R}")

    # Potential rating
    potential = calculate_potential(results)
    gain = potential - ov
    print(f"\n  {B}POTENTIAL{R}  {DIM}If you follow all recommendations →{R} {GR}{potential:.1f}/10{R}  {DIM}(+{gain:.1f}){R}")

    # Top 10 improvements
    print(f"\n  {B}TOP 10 IMPROVEMENTS{R}\n")
    tips = generate_top_10_tips(results)
    for i, tip in enumerate(tips, 1):
        print(f"  {GD}{i:2}.{R} {DIM}{tip}{R}")

    # Hairstyle
    print(f"\n  {DIM}{'─'*(W-2)}{R}")
    print(f"  {B}HAIRSTYLE  ·  {shp.upper()} FACE{R}\n")
    hair = HAIRSTYLES.get(shp, HAIRSTYLES["Oval"])
    for style in hair["best"]:
        print(f"  {GD}✓{R}  {style}")
    print(f"\n  {RD}✗  Avoid: {hair['avoid']}{R}")

    print(f"\n{GD}{'═'*W}{R}\n")

# ══════════════════════════════════════════════════════════
# MAIN LOOP
# ══════════════════════════════════════════════════════════
def main():
    if not os.path.exists(MODEL_FILE):
        print(f"\nMissing: {MODEL_FILE}")
        print("Download from:")
        print("https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task")
        return

    opts = FaceLandmarkerOpts(
        base_options=BaseOptions(model_asset_path=MODEL_FILE),
        running_mode=RunningMode.IMAGE,
        num_faces=1,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    cam = cv2.VideoCapture(0)
    if not cam.isOpened():
        print("Cannot open webcam.")
        return
    cam.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    print(f"\n{B}{GD}  OPSIS — Facial Geometry Analyzer{R}")
    print(f"  Step 1: Face the camera directly → press SPACE")
    print(f"  Step 2: Turn 45° to one side     → press SPACE")
    print(f"  Results appear in terminal.  Q = quit\n")

    step     = 1
    front_lm = None
    fw = fh  = 0

    with FaceLandmarker.create_from_options(opts) as detector:
        while True:
            ok, frame = cam.read()
            if not ok: break

            frame = cv2.flip(frame, 1)
            fH, fW = frame.shape[:2]
            display = frame.copy()

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mpi = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            det = detector.detect(mpi)

            face_ok  = bool(det.face_landmarks)
            aligned  = False
            msg      = "No face detected"
            lm       = None

            if face_ok:
                lm = det.face_landmarks[0]
                if step == 1: aligned, msg = check_front(lm, fW, fH)
                else:         aligned, msg = check_side(lm, fW, fH)

            # Enhanced drawing (cutout, landmarks, guidelines)
            draw_guide(display, step, aligned, msg, lm, fW, fH)

            # Status overlay
            if aligned:
                cv2.putText(display, "READY — press SPACE",
                            (14,36), cv2.FONT_HERSHEY_SIMPLEX, 0.70, (0,215,90), 2, cv2.LINE_AA)
            elif face_ok:
                cv2.putText(display, msg,
                            (14,36), cv2.FONT_HERSHEY_SIMPLEX, 0.70, (0,195,255), 2, cv2.LINE_AA)

            step_txt = f"Step {step}/2"
            stw = cv2.getTextSize(step_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)[0][0]
            cv2.putText(display, step_txt, (fW-stw-16,36),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200,200,220), 1, cv2.LINE_AA)

            cv2.putText(display, "SPACE = capture  ·  Q = quit",
                        (14, fH-16), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (180,180,200), 1, cv2.LINE_AA)

            cv2.imshow("OPSIS", display)
            key = cv2.waitKey(1) & 0xFF

            if key in (ord('q'), 27):
                break

            if key == ord(' '):
                if not face_ok:
                    print(f"{RD}No face detected — check lighting.{R}\n")
                elif not aligned:
                    print(f"{YL}{msg}{R}\n")
                elif step == 1:
                    front_lm = det.face_landmarks[0]
                    fw, fh   = fW, fH
                    step = 2
                    print(f"{GR}✓ Front view captured. Now turn 45° and press SPACE.{R}\n")
                else:
                    side_lm = det.face_landmarks[0]
                    print(f"{DIM}Computing scores...{R}")
                    results = compute_scores(front_lm, fw, fh, side_lm, fW, fH)
                    skin_bgr = get_skin_color(frame, front_lm, fw, fh)
                    print_results(results, skin_bgr)
                    step = 1; front_lm = None
                    print(f"{DIM}Press SPACE for a new analysis.{R}\n")

    cam.release()
    cv2.destroyAllWindows()
    print("Session ended.")

if __name__ == "__main__":
    main()