"""
streamlit version of opsis ( still in making )
the calculation for this version is not accurate right now , working on it still
"""

import streamlit as st
import cv2
import math
import time
import numpy as np
import mediapipe as mp
import base64
import os
import textwrap
from PIL import Image
from io import BytesIO

# ── OpenAI ────────────────────────────────────────────────
try:
    from openai import OpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False

# ── MediaPipe ─────────────────────────────────────────────
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

BaseOptions           = mp.tasks.BaseOptions
FaceLandmarker        = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
VisionRunningMode     = mp.tasks.vision.RunningMode
MODEL_PATH            = "face_landmarker.task"

# ── Landmark indices ───────────────────────────────────────
FOREHEAD_TOP  = 10;  CHIN_BOTTOM   = 152
LEFT_CHEEK    = 234; RIGHT_CHEEK   = 454
LEFT_JAW      = 172; RIGHT_JAW     = 397
LEFT_EYE_IN   = 133; LEFT_EYE_OUT  = 33
RIGHT_EYE_IN  = 362; RIGHT_EYE_OUT = 263
NOSE_TIP      = 4;   NOSE_BASE     = 2
LEFT_LIP      = 61;  RIGHT_LIP     = 291
UPPER_LIP     = 13
LEFT_BROW_IN  = 55;  LEFT_BROW_ARC = 67;  LEFT_BROW_OUT  = 52
RIGHT_BROW_IN = 285; RIGHT_BROW_ARC= 297; RIGHT_BROW_OUT = 282
LEFT_TEMPLE   = 162; RIGHT_TEMPLE  = 389
JAW_L2        = 172; JAW_R2        = 397
JAW_CHIN_L    = 149; JAW_CHIN_R    = 378
GOLDEN_RATIO  = 1.618

# ── Page config ────────────────────────────────────────────
st.set_page_config(
    page_title="VISAGE · AI Face Analyzer",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ── Custom CSS ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Cormorant+Garamond:ital,wght@0,300;0,400;0,600;1,300&family=Syne:wght@400;600;700;800&display=swap');

/* ── Reset & base ── */
*, *::before, *::after { box-sizing: border-box; }
html, body, [data-testid="stAppViewContainer"] {
    background: #070910 !important;
    color: #e8e4dc !important;
    font-family: 'Syne', sans-serif !important;
}
[data-testid="stAppViewContainer"] {
    background: radial-gradient(ellipse 800px 500px at 15% 10%, rgba(201,168,76,0.05) 0%, transparent 60%),
                radial-gradient(ellipse 600px 600px at 85% 85%, rgba(78,180,180,0.04) 0%, transparent 60%),
                #070910 !important;
}
[data-testid="stHeader"] { background: transparent !important; }
[data-testid="stSidebar"] { background: #0d0f14 !important; }
section[data-testid="stMain"] > div { padding-top: 0 !important; }
.block-container { padding: 0 2rem 3rem 2rem !important; max-width: 1400px !important; }

/* ── Hide streamlit branding ── */
#MainMenu, footer, header { visibility: hidden; }

/* ── Typography ── */
h1, h2, h3 { font-family: 'Cormorant Garamond', serif !important; font-weight: 300 !important; letter-spacing: 0.1em; }

/* ── Hero header ── */
.visage-header {
    text-align: center;
    padding: 3rem 0 2rem;
    border-bottom: 1px solid rgba(255,255,255,0.06);
    margin-bottom: 2.5rem;
}
.visage-title {
    font-family: 'Cormorant Garamond', serif;
    font-size: 4.5rem;
    font-weight: 300;
    letter-spacing: 0.35em;
    color: #e8e4dc;
    margin: 0;
    line-height: 1;
}
.visage-title span { color: #c9a84c; }
.visage-sub {
    font-size: 0.65rem;
    font-weight: 700;
    letter-spacing: 0.45em;
    text-transform: uppercase;
    color: #4a5260;
    margin-top: 0.8rem;
}

/* ── Cards ── */
.card {
    background: #0d0f14;
    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 16px;
    padding: 1.8rem;
    margin-bottom: 1.2rem;
}
.card-gold {
    border-color: rgba(201,168,76,0.2);
    background: linear-gradient(135deg, rgba(201,168,76,0.04) 0%, #0d0f14 60%);
}
.card-cyan {
    border-color: rgba(78,180,180,0.15);
    background: linear-gradient(135deg, rgba(78,180,180,0.04) 0%, #0d0f14 60%);
}

/* ── Section labels ── */
.section-label {
    font-size: 0.58rem;
    font-weight: 700;
    letter-spacing: 0.35em;
    text-transform: uppercase;
    color: #4a5260;
    margin-bottom: 1.2rem;
    display: flex;
    align-items: center;
    gap: 10px;
}
.section-label::after {
    content: '';
    flex: 1;
    height: 1px;
    background: rgba(255,255,255,0.06);
}

/* ── Overall score ── */
.score-hero {
    text-align: center;
    padding: 1.5rem 0;
}
.score-number {
    font-family: 'Cormorant Garamond', serif;
    font-size: 7rem;
    font-weight: 300;
    line-height: 1;
    background: linear-gradient(135deg, #c9a84c 20%, #e8d5a0 70%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}
.score-denom { font-size: 2rem; opacity: 0.4; }
.score-label {
    font-size: 0.6rem;
    font-weight: 700;
    letter-spacing: 0.35em;
    text-transform: uppercase;
    color: #4a5260;
    margin-top: 0.3rem;
}
.shape-badge {
    display: inline-block;
    margin-top: 1rem;
    padding: 0.3rem 1.2rem;
    background: rgba(201,168,76,0.1);
    border: 1px solid rgba(201,168,76,0.25);
    border-radius: 20px;
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.15em;
    color: #c9a84c;
}

/* ── Feature bars ── */
.feature-row {
    margin-bottom: 1.2rem;
}
.feature-name {
    font-size: 0.68rem;
    font-weight: 700;
    letter-spacing: 0.15em;
    text-transform: uppercase;
    color: #9ca3af;
    margin-bottom: 0.3rem;
    display: flex;
    justify-content: space-between;
}
.feature-desc {
    font-size: 0.6rem;
    color: #4a5260;
    margin-top: 0.2rem;
    letter-spacing: 0.05em;
}
.bar-wrap {
    height: 5px;
    background: rgba(255,255,255,0.05);
    border-radius: 3px;
    overflow: hidden;
}
.bar-fill-green { background: linear-gradient(90deg, #166534, #4ade80); height: 100%; border-radius: 3px; }
.bar-fill-gold  { background: linear-gradient(90deg, #854d0e, #c9a84c); height: 100%; border-radius: 3px; }
.bar-fill-red   { background: linear-gradient(90deg, #7f1d1d, #e05c5c); height: 100%; border-radius: 3px; }

/* ── Hairstyle items ── */
.hair-item {
    padding: 0.75rem 1rem;
    background: rgba(255,255,255,0.03);
    border: 1px solid rgba(255,255,255,0.06);
    border-left: 3px solid #c9a84c;
    border-radius: 8px;
    margin-bottom: 0.6rem;
    font-size: 0.78rem;
    color: #e8e4dc;
}
.hair-avoid {
    border-left-color: #e05c5c;
    background: rgba(224,92,92,0.04);
    border-color: rgba(224,92,92,0.15);
    color: #e05c5c;
}

/* ── GPT review ── */
.gpt-box {
    background: rgba(201,168,76,0.04);
    border: 1px solid rgba(201,168,76,0.15);
    border-radius: 12px;
    padding: 1.5rem 1.8rem;
    font-size: 0.82rem;
    line-height: 1.8;
    color: #c8c4bc;
}
.gpt-section {
    margin-bottom: 1rem;
}
.gpt-heading {
    font-size: 0.6rem;
    font-weight: 700;
    letter-spacing: 0.25em;
    text-transform: uppercase;
    color: #c9a84c;
    margin-bottom: 0.4rem;
}

/* ── Step indicator ── */
.step-indicator {
    display: flex;
    gap: 0.5rem;
    justify-content: center;
    margin-bottom: 1.5rem;
}
.step-dot {
    width: 32px; height: 4px;
    border-radius: 2px;
    background: rgba(255,255,255,0.1);
}
.step-dot-active  { background: #c9a84c; }
.step-dot-done    { background: #4ade80; }

/* ── Guide overlay text ── */
.guide-text {
    text-align: center;
    font-size: 0.7rem;
    font-weight: 600;
    letter-spacing: 0.15em;
    text-transform: uppercase;
    padding: 0.6rem 1rem;
    border-radius: 8px;
    margin-top: 0.8rem;
}
.guide-ready   { color: #4ade80; background: rgba(74,222,128,0.08); border: 1px solid rgba(74,222,128,0.2); }
.guide-waiting { color: #4ec9c9; background: rgba(78,201,201,0.08); border: 1px solid rgba(78,201,201,0.2); }
.guide-error   { color: #e05c5c; background: rgba(224,92,92,0.08); border: 1px solid rgba(224,92,92,0.2); }

/* ── Buttons ── */
.stButton > button {
    background: linear-gradient(135deg, #c9a84c, #a07830) !important;
    color: #0a0800 !important;
    font-family: 'Syne', sans-serif !important;
    font-weight: 700 !important;
    font-size: 0.72rem !important;
    letter-spacing: 0.2em !important;
    text-transform: uppercase !important;
    border: none !important;
    border-radius: 10px !important;
    padding: 0.7rem 2rem !important;
    box-shadow: 0 4px 20px rgba(201,168,76,0.3) !important;
    transition: all 0.2s !important;
    width: 100% !important;
}
.stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 28px rgba(201,168,76,0.4) !important;
}
.stTextInput > div > div > input {
    background: #0d0f14 !important;
    border: 1px solid rgba(255,255,255,0.1) !important;
    border-radius: 8px !important;
    color: #e8e4dc !important;
    font-family: 'Syne', sans-serif !important;
}

/* ── Divider ── */
hr { border-color: rgba(255,255,255,0.06) !important; }

/* ── Spinner ── */
.stSpinner > div { border-top-color: #c9a84c !important; }
</style>
""", unsafe_allow_html=True)

# ── Helpers ───────────────────────────────────────────────
def lm(landmarks, idx, w, h):
    p = landmarks[idx]
    return p.x * w, p.y * h

def dist(a, b):
    return math.hypot(a[0]-b[0], a[1]-b[1])

def clamp(v, lo=0.0, hi=10.0):
    return round(max(lo, min(hi, float(v))), 2)

# ── Scoring functions ──────────────────────────────────────
def face_shape(lms, w, h):
    fl  = dist(lm(lms,FOREHEAD_TOP,w,h), lm(lms,CHIN_BOTTOM,w,h))
    fw  = dist(lm(lms,LEFT_TEMPLE, w,h), lm(lms,RIGHT_TEMPLE,w,h))
    cw  = dist(lm(lms,LEFT_CHEEK,  w,h), lm(lms,RIGHT_CHEEK, w,h))
    jaw = dist(lm(lms,LEFT_JAW,    w,h), lm(lms,RIGHT_JAW,   w,h))
    if cw == 0: return "Oval"
    fl_r=fl/cw; fw_r=fw/cw; jw_r=jaw/cw
    if fl_r<1.05:                  return "Round"
    if jw_r>0.85 and fw_r>0.85:   return "Square"
    if fw_r>0.85 and jw_r<0.75:   return "Heart"
    if cw>fw and fl_r>1.2:         return "Diamond"
    return "Oval"

def golden_score(lms, w, h):
    fl=dist(lm(lms,FOREHEAD_TOP,w,h),lm(lms,CHIN_BOTTOM,w,h))
    cw=dist(lm(lms,LEFT_CHEEK,w,h),lm(lms,RIGHT_CHEEK,w,h))
    nh=dist(lm(lms,NOSE_TIP,w,h),lm(lms,NOSE_BASE,w,h))
    mh=dist(lm(lms,UPPER_LIP,w,h),lm(lms,CHIN_BOTTOM,w,h))
    es=dist(lm(lms,LEFT_EYE_IN,w,h),lm(lms,RIGHT_EYE_IN,w,h))
    ew=dist(lm(lms,LEFT_EYE_OUT,w,h),lm(lms,LEFT_EYE_IN,w,h))
    ratios=[]
    if cw>0: ratios.append(fl/cw)
    if nh>0: ratios.append(mh/nh)
    if ew>0: ratios.append(es/ew)
    if not ratios: return 5.0
    return clamp(sum(max(0.0,1-abs(r-GOLDEN_RATIO)/GOLDEN_RATIO) for r in ratios)/len(ratios)*10)

def symmetry_score(lms, w, h):
    pairs=[(LEFT_EYE_OUT,RIGHT_EYE_OUT),(LEFT_EYE_IN,RIGHT_EYE_IN),
           (LEFT_BROW_ARC,RIGHT_BROW_ARC),(LEFT_CHEEK,RIGHT_CHEEK),
           (LEFT_LIP,RIGHT_LIP),(LEFT_JAW,RIGHT_JAW),(LEFT_TEMPLE,RIGHT_TEMPLE)]
    mid=(lm(lms,LEFT_CHEEK,w,h)[0]+lm(lms,RIGHT_CHEEK,w,h)[0])/2
    fw=dist(lm(lms,LEFT_CHEEK,w,h),lm(lms,RIGHT_CHEEK,w,h))
    if fw==0: return 5.0
    asym=[abs(abs(lm(lms,l,w,h)[0]-mid)-abs(lm(lms,r,w,h)[0]-mid))/fw for l,r in pairs]
    return clamp(10*max(0,1-(sum(asym)/len(asym))*8))

def jaw_score_front(lms, w, h):
    cw    =dist(lm(lms,LEFT_CHEEK,w,h),lm(lms,RIGHT_CHEEK,w,h))
    jaw_w =dist(lm(lms,LEFT_JAW,w,h),lm(lms,RIGHT_JAW,w,h))
    face_h=dist(lm(lms,FOREHEAD_TOP,w,h),lm(lms,CHIN_BOTTOM,w,h))
    chin_w=dist(lm(lms,JAW_CHIN_L,w,h),lm(lms,JAW_CHIN_R,w,h))
    if cw==0 or jaw_w==0 or face_h==0: return 5.0
    taper   =jaw_w/cw
    taper_s =max(0,10-abs(taper-0.68)*28)
    chin_s  =max(0,10-abs(chin_w/(jaw_w or 1)-0.40)*20)
    jl_s    =max(0,10-abs(jaw_w/(face_h or 1)-0.60)*18)
    return clamp(taper_s*0.55+chin_s*0.25+jl_s*0.20)

def jaw_score_side(lms, w, h):
    near_jaw =lm(lms,JAW_L2,w,h)
    far_jaw  =lm(lms,JAW_R2,w,h)
    near_chin=lm(lms,JAW_CHIN_L,w,h)
    far_chin =lm(lms,JAW_CHIN_R,w,h)
    near_chk =lm(lms,LEFT_CHEEK,w,h)
    chin     =lm(lms,CHIN_BOTTOM,w,h)
    fore     =lm(lms,FOREHEAD_TOP,w,h)
    face_h=dist(fore,chin)
    if face_h==0: return 5.0
    jaw_asym=abs(near_jaw[1]-far_jaw[1])/face_h
    asym_s  =max(0,10-abs(jaw_asym-0.09)*50)
    near_drop=abs(near_jaw[1]-near_chk[1])/face_h
    drop_s  =max(0,10-abs(near_drop-0.23)*25)
    chin_w  =dist(near_chin,far_chin)/face_h
    chin_s  =max(0,10-abs(chin_w-0.23)*25)
    return clamp(asym_s*0.45+drop_s*0.35+chin_s*0.20)

def eye_score(lms, w, h):
    li=lm(lms,LEFT_EYE_IN,w,h);  lo=lm(lms,LEFT_EYE_OUT,w,h)
    ri=lm(lms,RIGHT_EYE_IN,w,h); ro=lm(lms,RIGHT_EYE_OUT,w,h)
    lew,rew=dist(li,lo),dist(ri,ro)
    if lew==0 or rew==0: return 5.0
    aew=(lew+rew)/2
    r_s=max(0,10-abs(dist(li,ri)/aew-1.0)*6)
    sym=max(0,10-abs(lew-rew)/(aew or 1)*15)
    aln=max(0,10-abs(li[1]-ri[1])/(aew or 1)*10)
    return clamp(r_s*0.5+sym*0.25+aln*0.25)

def nose_score(lms, w, h):
    nl=lm(lms,129,w,h); nr=lm(lms,358,w,h)
    fw=dist(lm(lms,LEFT_CHEEK,w,h),lm(lms,RIGHT_CHEEK,w,h))
    fh=dist(lm(lms,FOREHEAD_TOP,w,h),lm(lms,CHIN_BOTTOM,w,h))
    if fw==0 or fh==0: return 5.0
    nw=dist(nl,nr)
    nh=dist(lm(lms,NOSE_BASE,w,h),lm(lms,FOREHEAD_TOP,w,h))
    return clamp((max(0,10-abs(nw/fw-0.275)*30)+max(0,10-abs(nh/fh-0.50)*15))/2)

def lip_score(lms, w, h):
    mw=dist(lm(lms,LEFT_LIP,w,h),lm(lms,RIGHT_LIP,w,h))
    lec=((lm(lms,LEFT_EYE_IN,w,h)[0]+lm(lms,LEFT_EYE_OUT,w,h)[0])/2,
         (lm(lms,LEFT_EYE_IN,w,h)[1]+lm(lms,LEFT_EYE_OUT,w,h)[1])/2)
    rec=((lm(lms,RIGHT_EYE_IN,w,h)[0]+lm(lms,RIGHT_EYE_OUT,w,h)[0])/2,
         (lm(lms,RIGHT_EYE_IN,w,h)[1]+lm(lms,RIGHT_EYE_OUT,w,h)[1])/2)
    pd=dist(lec,rec)
    if pd==0: return 5.0
    return clamp(10-abs(mw/pd-1.0)*8)

def eyebrow_score(lms, w, h):
    l_inner=lm(lms,LEFT_BROW_IN, w,h); l_peak=lm(lms,LEFT_BROW_ARC,w,h); l_outer=lm(lms,LEFT_BROW_OUT,w,h)
    r_inner=lm(lms,RIGHT_BROW_IN,w,h); r_peak=lm(lms,RIGHT_BROW_ARC,w,h); r_outer=lm(lms,RIGHT_BROW_OUT,w,h)
    eye_w=dist(lm(lms,LEFT_EYE_IN,w,h),lm(lms,LEFT_EYE_OUT,w,h))
    if eye_w==0: return 5.0
    # Arch height
    l_arch=(l_inner[1]-l_peak[1])/(eye_w or 1)
    r_arch=(r_inner[1]-r_peak[1])/(eye_w or 1)
    arch_s=(max(0,10-abs(l_arch-0.40)*15)+max(0,10-abs(r_arch-0.40)*15))/2
    # Arch symmetry
    sym_s=max(0,10-abs(l_arch-r_arch)*20)
    # Brow-eye distance
    l_eye_top=lm(lms,LEFT_EYE_OUT,w,h); r_eye_top=lm(lms,RIGHT_EYE_OUT,w,h)
    avg_dist=((l_eye_top[1]-l_peak[1])+(r_eye_top[1]-r_peak[1]))/2/(eye_w or 1)
    dist_s=max(0,10-abs(avg_dist-0.70)*10)
    # Width ratio
    l_bw=dist(l_inner,l_outer)/(dist(lm(lms,LEFT_EYE_IN,w,h),lm(lms,LEFT_EYE_OUT,w,h)) or 1)
    r_bw=dist(r_inner,r_outer)/(dist(lm(lms,RIGHT_EYE_IN,w,h),lm(lms,RIGHT_EYE_OUT,w,h)) or 1)
    bw_s=max(0,10-abs((l_bw+r_bw)/2-1.1)*12)
    return clamp(arch_s*0.35+sym_s*0.30+dist_s*0.20+bw_s*0.15)

def hairstyle_score(lms, w, h):
    face_h    =dist(lm(lms,FOREHEAD_TOP,w,h),lm(lms,CHIN_BOTTOM,w,h))
    brow_y    =(lm(lms,LEFT_BROW_ARC,w,h)[1]+lm(lms,RIGHT_BROW_ARC,w,h)[1])/2
    fore_top_y=lm(lms,FOREHEAD_TOP,w,h)[1]
    fore_h    =abs(brow_y-fore_top_y)
    cheek_w   =dist(lm(lms,LEFT_CHEEK,w,h),lm(lms,RIGHT_CHEEK,w,h))
    fore_w    =dist(lm(lms,LEFT_TEMPLE,w,h),lm(lms,RIGHT_TEMPLE,w,h))
    if face_h==0 or cheek_w==0: return 5.0
    fore_s=max(0,10-abs(fore_h/face_h-0.315)*40)
    fw_s  =max(0,10-abs(fore_w/cheek_w-0.88)*25)
    return clamp(fore_s*0.55+fw_s*0.45)

def analyse_front(lms, w, h):
    return dict(
        shape    =face_shape(lms,w,h),
        golden   =golden_score(lms,w,h),
        symmetry =symmetry_score(lms,w,h),
        jaw_front=jaw_score_front(lms,w,h),
        eyes     =eye_score(lms,w,h),
        nose     =nose_score(lms,w,h),
        lips     =lip_score(lms,w,h),
        eyebrows =eyebrow_score(lms,w,h),
        hairstyle=hairstyle_score(lms,w,h),
    )

def analyse_side(lms, w, h):
    return dict(jaw_side=jaw_score_side(lms,w,h))

def combine_scores(front, side):
    jaw=front["jaw_front"]*0.5+side["jaw_side"]*0.5
    overall=clamp(
        front["golden"]*0.18+front["symmetry"]*0.22+jaw*0.18+
        front["eyes"]*0.14+front["eyebrows"]*0.10+
        front["nose"]*0.08+front["lips"]*0.06+front["hairstyle"]*0.04
    )
    return dict(shape=front["shape"],overall=overall,golden=front["golden"],
                symmetry=front["symmetry"],jaw=jaw,eyes=front["eyes"],
                eyebrows=front["eyebrows"],nose=front["nose"],
                lips=front["lips"],hairstyle=front["hairstyle"])

# ── Face detection ─────────────────────────────────────────
@st.cache_resource
def load_detector():
    if not os.path.exists(MODEL_PATH):
        return None
    opts = FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=VisionRunningMode.IMAGE, num_faces=1,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return FaceLandmarker.create_from_options(opts)

def detect_landmarks(detector, img_rgb):
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)
    result = detector.detect(mp_img)
    if result.face_landmarks:
        return result.face_landmarks[0]
    return None

def draw_landmarks_on_image(img_bgr, landmarks):
    out = img_bgr.copy()
    h, w = out.shape[:2]
    for lmk in landmarks:
        x, y = int(lmk.x*w), int(lmk.y*h)
        cv2.circle(out, (x,y), 1, (0,200,140), -1)
    return out

def check_front_alignment(lms, w, h):
    nx,ny=lm(lms,NOSE_TIP,w,h)
    cx,cy=w/2,h/2
    if abs(nx-cx)/w>0.12:     return False,"Move face to centre ↔"
    if abs(ny-cy)/h>0.15:     return False,"Move face to centre ↕"
    fh=dist(lm(lms,FOREHEAD_TOP,w,h),lm(lms,CHIN_BOTTOM,w,h))
    if fh<h*0.28:              return False,"Move closer to camera"
    if fh>h*0.85:              return False,"Move farther from camera"
    le=lm(lms,LEFT_EYE_OUT,w,h); re=lm(lms,RIGHT_EYE_OUT,w,h)
    dx=abs(le[0]-re[0]) or 1
    if math.degrees(math.atan(abs(le[1]-re[1])/dx))>8:
                               return False,"Straighten your head"
    if abs(nx-(le[0]+re[0])/2)/(dx or 1)>0.15:
                               return False,"Face camera directly"
    return True,"Perfect alignment ✓"

def check_side_alignment(lms, w, h):
    nx,ny=lm(lms,NOSE_TIP,w,h)
    le=lm(lms,LEFT_EYE_OUT,w,h); re=lm(lms,RIGHT_EYE_OUT,w,h)
    eye_mid=(le[0]+re[0])/2
    eye_dx=abs(le[0]-re[0]) or 1
    fh=dist(lm(lms,FOREHEAD_TOP,w,h),lm(lms,CHIN_BOTTOM,w,h))
    if fh<h*0.22: return False,"Move closer to camera"
    offset=abs(nx-eye_mid)/eye_dx
    if offset<0.30: return False,"Turn head ~45° to one side"
    if offset>1.10: return False,"Too far — turn back slightly"
    return True,"Perfect angle ✓"

# ── GPT Review ─────────────────────────────────────────────
def gpt_review(scores, api_key):
    if not OPENAI_AVAILABLE or not api_key or api_key=="YOUR_OPENAI_API_KEY_HERE":
        return None
    prompt = f"""You are an expert aesthetic analyst. A person's face was geometrically analysed.
Scores out of 10:

Face Shape:    {scores['shape']}
Overall:       {scores['overall']}/10
Golden Ratio:  {scores['golden']}/10  — how close proportions are to phi=1.618
Symmetry:      {scores['symmetry']}/10 — left/right facial balance
Jawline:       {scores['jaw']}/10     — combined front+side taper and projection
Eyes:          {scores['eyes']}/10    — spacing, alignment, size symmetry
Eyebrows:      {scores['eyebrows']}/10 — arch height, symmetry, brow-eye distance
Nose:          {scores['nose']}/10    — width and height proportions
Lips:          {scores['lips']}/10    — width vs inter-pupil distance
Hairstyle Fit: {scores['hairstyle']}/10 — forehead proportion harmony

Write a structured personal review with EXACTLY these 5 sections, each starting with the label on its own line:

OVERALL VERDICT
(2-3 sentences. Direct and honest. Don't sugarcoat but don't be cruel. Mention their overall tier.)

STRONGEST FEATURES
(Their top 2-3 scoring features. Be specific — explain WHY each feature scores well geometrically and what it means aesthetically.)

IMPROVEMENT PRIORITIES
(Top 3 things to improve. For each: name the issue, explain exactly why it matters, give ONE very specific actionable tip — mention actual products, techniques, or timelines. No generic advice.)

HAIRSTYLE RECOMMENDATIONS
(For {scores['shape']} face shape specifically. Name 3 specific hairstyles and briefly explain why each works for this shape. Name 1 to avoid and why.)

3-MONTH GLOW-UP PLAN
(Month 1, Month 2, Month 3 with specific actions each month. Focus only on their lowest-scoring areas. Make it realistic and achievable.)

Keep each section concise. Total under 500 words. Write like a knowledgeable friend who tells the truth."""

    try:
        client=OpenAI(api_key=api_key)
        resp=client.chat.completions.create(
            model="gpt-4o",
            messages=[{"role":"user","content":prompt}],
            max_tokens=700, temperature=0.7,
        )
        return resp.choices[0].message.content.strip()
    except Exception as e:
        return f"GPT error: {e}"

# ── UI Helpers ─────────────────────────────────────────────
def score_color(s):
    if s>=7: return "#4ade80"
    if s>=5: return "#c9a84c"
    return "#e05c5c"

def score_bar_class(s):
    if s>=7: return "bar-fill-green"
    if s>=5: return "bar-fill-gold"
    return "bar-fill-red"

def render_feature_bar(name, score, desc):
    pct = int(score/10*100)
    color = score_color(score)
    bar_class = score_bar_class(score)
    st.markdown(f"""
    <div class="feature-row">
        <div class="feature-name">
            <span>{name}</span>
            <span style="color:{color};font-size:0.9rem;font-weight:800;">{score:.1f}</span>
        </div>
        <div class="bar-wrap">
            <div class="{bar_class}" style="width:{pct}%;transition:width 1s ease;"></div>
        </div>
        <div class="feature-desc">{desc}</div>
    </div>
    """, unsafe_allow_html=True)

def render_gpt_review(text):
    sections = {
        "OVERALL VERDICT":           "◈  OVERALL VERDICT",
        "STRONGEST FEATURES":        "◈  STRONGEST FEATURES",
        "IMPROVEMENT PRIORITIES":    "◈  IMPROVEMENT PRIORITIES",
        "HAIRSTYLE RECOMMENDATIONS": "◈  HAIRSTYLE RECOMMENDATIONS",
        "3-MONTH GLOW-UP PLAN":      "◈  3-MONTH GLOW-UP PLAN",
    }
    html = '<div class="gpt-box">'
    current_section = None
    current_lines = []

    for line in text.split("\n"):
        matched = None
        for key in sections:
            if key in line.upper():
                matched = key
                break
        if matched:
            if current_section and current_lines:
                html += f'<div class="gpt-section"><div class="gpt-heading">{sections[current_section]}</div>'
                html += "<br>".join(l for l in current_lines if l.strip())
                html += "</div>"
            current_section = matched
            current_lines = []
        elif line.strip():
            current_lines.append(line.strip())

    if current_section and current_lines:
        html += f'<div class="gpt-section"><div class="gpt-heading">{sections.get(current_section, current_section)}</div>'
        html += "<br>".join(l for l in current_lines if l.strip())
        html += "</div>"

    html += "</div>"
    st.markdown(html, unsafe_allow_html=True)

def img_to_base64(img_bgr):
    _, buf = cv2.imencode(".jpg", img_bgr)
    return base64.b64encode(buf).decode()

def pil_to_cv2(pil_img):
    return cv2.cvtColor(np.array(pil_img.convert("RGB")), cv2.COLOR_RGB2BGR)

def cv2_to_pil(cv2_img):
    return Image.fromarray(cv2.cvtColor(cv2_img, cv2.COLOR_BGR2RGB))

# ── Session state init ─────────────────────────────────────
for key, val in {
    "stage": 1,
    "front_data": None,
    "front_img": None,
    "side_img": None,
    "results": None,
    "api_key": "",
}.items():
    if key not in st.session_state:
        st.session_state[key] = val

# ── HEADER ────────────────────────────────────────────────
st.markdown("""
<div class="visage-header">
    <div class="visage-title">VI<span>S</span>AGE</div>
    <div class="visage-sub">AI · Face Analysis · Glow-Up Advisor</div>
</div>
""", unsafe_allow_html=True)

# ── Check model ────────────────────────────────────────────
if not os.path.exists(MODEL_PATH):
    st.error(f"❌ `{MODEL_PATH}` not found. Place it in the same folder as app.py")
    st.markdown("**Download:** https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task")
    st.stop()

detector = load_detector()
if detector is None:
    st.error("Failed to load face detector.")
    st.stop()

# ── MAIN LAYOUT ────────────────────────────────────────────
left_col, right_col = st.columns([1.1, 0.9], gap="large")

with left_col:

    # API key input
    st.markdown('<div class="section-label">OpenAI API Key</div>', unsafe_allow_html=True)
    api_key = st.text_input("", placeholder="sk-...", type="password",
                             value=st.session_state.api_key, label_visibility="collapsed")
    st.session_state.api_key = api_key

    st.markdown("<br>", unsafe_allow_html=True)

    # Step indicator
    s1 = "step-dot-done" if st.session_state.stage > 1 else ("step-dot-active" if st.session_state.stage==1 else "step-dot")
    s2 = "step-dot-done" if st.session_state.results else ("step-dot-active" if st.session_state.stage==2 else "step-dot")
    st.markdown(f"""
    <div class="step-indicator">
        <div class="step-dot {s1}"></div>
        <div class="step-dot {s2}"></div>
    </div>
    """, unsafe_allow_html=True)

    if st.session_state.stage == 1:
        st.markdown('<div class="section-label">Step 1 · Front Face Photo</div>', unsafe_allow_html=True)
        st.markdown("""
        <div class="card" style="font-size:0.75rem;color:#6b7280;line-height:1.8;">
            📸 &nbsp;Face camera directly<br>
            👁️ &nbsp;Both eyes visible<br>
            💡 &nbsp;Good lighting, no glasses<br>
            📐 &nbsp;Head straight, not tilted
        </div>
        """, unsafe_allow_html=True)

        front_upload = st.camera_input("", label_visibility="collapsed", key="cam_front")

        if front_upload:
            pil_img = Image.open(front_upload)
            cv2_img = pil_to_cv2(pil_img)
            h, w = cv2_img.shape[:2]
            rgb = cv2.cvtColor(cv2_img, cv2.COLOR_BGR2RGB)
            lms = detect_landmarks(detector, rgb)

            if lms is None:
                st.markdown('<div class="guide-text guide-error">❌ No face detected — check lighting and position</div>', unsafe_allow_html=True)
            else:
                aligned, msg = check_front_alignment(lms, w, h)
                if aligned:
                    annotated = draw_landmarks_on_image(cv2_img, lms)
                    st.image(cv2_to_pil(annotated), use_container_width=True)
                    st.markdown(f'<div class="guide-text guide-ready">✓ {msg}</div>', unsafe_allow_html=True)
                    st.markdown("<br>", unsafe_allow_html=True)
                    if st.button("✓  CAPTURE FRONT  →  PROCEED TO STEP 2"):
                        st.session_state.front_data = analyse_front(lms, w, h)
                        st.session_state.front_img  = annotated
                        st.session_state.stage      = 2
                        st.rerun()
                else:
                    st.image(pil_img, use_container_width=True)
                    st.markdown(f'<div class="guide-text guide-waiting">⟳ {msg}</div>', unsafe_allow_html=True)

    elif st.session_state.stage == 2:
        st.markdown('<div class="section-label">Step 2 · Side Face (45° Angle)</div>', unsafe_allow_html=True)
        st.markdown("""
        <div class="card" style="font-size:0.75rem;color:#6b7280;line-height:1.8;">
            🔄 &nbsp;Turn head ~45° to either side<br>
            📐 &nbsp;Aim for a 3/4 profile view<br>
            👁️ &nbsp;Both eyes should still be visible<br>
            💡 &nbsp;Keep same lighting as step 1
        </div>
        """, unsafe_allow_html=True)

        side_upload = st.camera_input("", label_visibility="collapsed", key="cam_side")

        if side_upload:
            pil_img = Image.open(side_upload)
            cv2_img = pil_to_cv2(pil_img)
            h, w = cv2_img.shape[:2]
            rgb = cv2.cvtColor(cv2_img, cv2.COLOR_BGR2RGB)
            lms = detect_landmarks(detector, rgb)

            if lms is None:
                st.markdown('<div class="guide-text guide-error">❌ No face detected — stay in frame</div>', unsafe_allow_html=True)
            else:
                aligned, msg = check_side_alignment(lms, w, h)
                if aligned:
                    annotated = draw_landmarks_on_image(cv2_img, lms)
                    st.image(cv2_to_pil(annotated), use_container_width=True)
                    st.markdown(f'<div class="guide-text guide-ready">✓ {msg}</div>', unsafe_allow_html=True)
                    st.markdown("<br>", unsafe_allow_html=True)
                    if st.button("⬡  ANALYSE MY FACE"):
                        side_data = analyse_side(lms, w, h)
                        st.session_state.side_img = annotated
                        st.session_state.results  = combine_scores(st.session_state.front_data, side_data)
                        st.session_state.stage    = 3
                        st.rerun()
                else:
                    st.image(pil_img, use_container_width=True)
                    st.markdown(f'<div class="guide-text guide-waiting">⟳ {msg}</div>', unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("← Retake Front Photo"):
            st.session_state.stage      = 1
            st.session_state.front_data = None
            st.rerun()

    elif st.session_state.stage == 3:
        st.markdown('<div class="section-label">Captured Photos</div>', unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        with c1:
            if st.session_state.front_img is not None:
                st.image(cv2_to_pil(st.session_state.front_img),
                         caption="Front", use_container_width=True)
        with c2:
            if st.session_state.side_img is not None:
                st.image(cv2_to_pil(st.session_state.side_img),
                         caption="Side", use_container_width=True)

        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("↺  Start New Analysis"):
            st.session_state.stage      = 1
            st.session_state.front_data = None
            st.session_state.front_img  = None
            st.session_state.side_img   = None
            st.session_state.results    = None
            st.rerun()

# ── RIGHT COLUMN: Results ──────────────────────────────────
with right_col:
    if st.session_state.results is None:
        st.markdown("""
        <div class="card" style="text-align:center;padding:4rem 2rem;margin-top:2rem;">
            <div style="font-size:3rem;opacity:0.15;margin-bottom:1rem;">◈</div>
            <div style="font-family:'Cormorant Garamond',serif;font-size:1.4rem;font-weight:300;
                        font-style:italic;color:#4a5260;margin-bottom:0.5rem;">
                Awaiting Analysis
            </div>
            <div style="font-size:0.65rem;letter-spacing:0.2em;text-transform:uppercase;color:#2a3040;">
                Complete both steps to see your results
            </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        r = st.session_state.results

        # ── Overall score card ──
        overall_color = score_color(r["overall"])
        st.markdown(f"""
        <div class="card card-gold">
            <div class="score-hero">
                <div class="score-number" style="color:{overall_color};">
                    {r['overall']:.1f}<span class="score-denom">/10</span>
                </div>
                <div class="score-label">Overall Score</div>
                <div class="shape-badge">{r['shape']} Face Shape</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # ── Feature breakdown ──
        st.markdown('<div class="section-label">Feature Breakdown</div>', unsafe_allow_html=True)
        st.markdown('<div class="card">', unsafe_allow_html=True)

        features = [
            ("Golden Ratio",  r["golden"],   "Proportions vs φ = 1.618"),
            ("Symmetry",      r["symmetry"], "Left / right facial balance"),
            ("Jawline",       r["jaw"],      "Front taper + 3/4 profile"),
            ("Eyes",          r["eyes"],     "Spacing, alignment, size"),
            ("Eyebrows",      r["eyebrows"], "Arch, symmetry, placement"),
            ("Nose",          r["nose"],     "Width & height proportions"),
            ("Lips",          r["lips"],     "Width vs inter-pupil distance"),
            ("Hairstyle Fit", r["hairstyle"],"Forehead proportion harmony"),
        ]
        for name, score, desc in features:
            render_feature_bar(name, score, desc)

        st.markdown('</div>', unsafe_allow_html=True)

        # ── Hairstyle guide ──
        shape = r["shape"]
        hair_recs = {
            "Oval":    ["Quiff — height adds drama without disrupting balance",
                        "Undercut — clean sides let face proportions shine",
                        "Slick Back — exposes forehead-to-chin harmony"],
            "Round":   ["High Fade — vertical volume elongates the face",
                        "Pompadour — height on top counters face width",
                        "Side Part — asymmetry adds angular definition"],
            "Square":  ["Textured Crop — soft texture relaxes strong angles",
                        "Crew Cut — structured and clean, enhances definition",
                        "Faux Hawk — central volume draws eye upward"],
            "Heart":   ["Fringe / Curtain Bangs — reduces forehead dominance",
                        "Medium Length — jaw-level hair adds lower-face width",
                        "Side-Swept — shifts attention from wide forehead"],
            "Diamond": ["Layered Mid-length — adds width at forehead and jaw",
                        "Volume at temples — balances prominent cheekbones",
                        "Side Part with volume — softens angular face width"],
        }
        avoid_recs = {
            "Oval":    ("Very long flat styles", "elongates an already long face"),
            "Round":   ("Buzz cut / centre part", "accentuates roundness with no counterbalance"),
            "Square":  ("Blunt fringe", "emphasises the strong horizontal jaw line"),
            "Heart":   ("Short sides + tall top", "amplifies the wide forehead"),
            "Diamond": ("Sleek flat styles", "draws attention to widest cheekbone point"),
        }

        st.markdown('<div class="section-label">Hairstyle Guide</div>', unsafe_allow_html=True)
        st.markdown('<div class="card">', unsafe_allow_html=True)
        for rec in hair_recs.get(shape, hair_recs["Oval"]):
            st.markdown(f'<div class="hair-item">▸ &nbsp;{rec}</div>', unsafe_allow_html=True)
        avoid_style, avoid_reason = avoid_recs.get(shape, ("", ""))
        st.markdown(f'<div class="hair-item hair-avoid">✗ &nbsp;Avoid <b>{avoid_style}</b> — {avoid_reason}</div>', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

        # ── GPT Review ──
        st.markdown('<div class="section-label">AI Review · GPT-4o</div>', unsafe_allow_html=True)

        if not st.session_state.api_key:
            st.markdown("""
            <div class="card" style="text-align:center;color:#4a5260;font-size:0.75rem;padding:2rem;">
                Enter your OpenAI API key above to get a personalised AI review
            </div>
            """, unsafe_allow_html=True)
        else:
            if "gpt_result" not in st.session_state or st.session_state.get("gpt_for") != str(r):
                with st.spinner("Generating AI review..."):
                    gpt_text = gpt_review(r, st.session_state.api_key)
                    st.session_state.gpt_result = gpt_text
                    st.session_state.gpt_for    = str(r)

            gpt_text = st.session_state.get("gpt_result", "")
            if gpt_text:
                if gpt_text.startswith("GPT error"):
                    st.error(gpt_text)
                else:
                    render_gpt_review(gpt_text)
            else:
                st.warning("GPT review unavailable. Check your API key.")