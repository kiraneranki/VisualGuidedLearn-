#!/usr/bin/env python3
"""
video_temporal_guardrails.py
============================
Run the pipeline from the article
  "Language-Guided Temporal Understanding of Long-Form and Streaming Video"
on YOUR OWN video file.
"""
from __future__ import annotations
import argparse, csv, json, math, os, re, shutil, subprocess, sys, tempfile, time, unicodedata
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Tuple
import numpy as np

try:
    import cv2
except ImportError:
    sys.exit("OpenCV is required: pip install opencv-python")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

def unit(x, axis=-1):
    x = np.asarray(x, dtype=np.float32)
    return x / (np.linalg.norm(x, axis=axis, keepdims=True) + 1e-9)

# =============================================================================
# 1. Frame sampling
# =============================================================================
def sample_frames(path: str, fps: float, max_side: int = 448):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        sys.exit(f"Cannot open video: {path}")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    n_src = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    step = max(1, int(round(src_fps / fps)))
    frames, times, i = [], [], 0
    while True:
        ok = cap.grab()
        if not ok: break
        if i % step == 0:
            ok, fr = cap.retrieve()
            if not ok: break
            s = max_side / max(fr.shape[:2])
            if s < 1:
                fr = cv2.resize(fr, (int(fr.shape[1] * s), int(fr.shape[0] * s)), interpolation=cv2.INTER_AREA)
            frames.append(fr); times.append(i / src_fps)
        i += 1
    cap.release()
    meta = dict(src_fps=src_fps, n_src_frames=n_src or i, width=W, height=H,
                duration_s=(n_src or i) / src_fps, sampled=len(frames), sample_fps=src_fps / step)
    return frames, np.array(times), meta

# =============================================================================
# 2. Encoders
# =============================================================================
class Encoder:
    name = "base"
    supports_text = False
    def images(self, frames): raise NotImplementedError
    def texts(self, texts): raise NotImplementedError

class HistEncoder(Encoder):
    name = "hist"
    def images(self, frames):
        out = []
        for f in frames:
            hsv = cv2.cvtColor(f, cv2.COLOR_BGR2HSV)
            h = cv2.calcHist([hsv], [0, 1, 2], None, [8, 4, 4], [0, 180, 0, 256, 0, 256]).flatten()
            g = cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (8, 8)).flatten().astype(np.float32) / 255.0
            v = np.concatenate([np.sqrt(h / (h.sum() + 1e-9)), 0.5 * (g - g.mean())])
            out.append(v)
        return unit(np.array(out))

class ClipEncoder(Encoder):
    name = "clip"
    supports_text = True
    def __init__(self, model="ViT-B-32", pretrained="laion2b_s34b_b79k", device=None, batch=32):
        import torch, open_clip
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model, _, self.prep = open_clip.create_model_and_transforms(model, pretrained=pretrained, device=self.device)
        self.tok = open_clip.get_tokenizer(model)
        self.model.eval(); self.batch = batch
        self.name = f"clip:{model}/{pretrained}"
    def images(self, frames):
        from PIL import Image
        outs = []
        with self.torch.no_grad():
            for i in range(0, len(frames), self.batch):
                ims = [self.prep(Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))) for f in frames[i:i + self.batch]]
                x = self.torch.stack(ims).to(self.device)
                outs.append(self.model.encode_image(x).float().cpu().numpy())
        return unit(np.concatenate(outs))
    def texts(self, texts):
        with self.torch.no_grad():
            t = self.tok(texts).to(self.device)
            return unit(self.model.encode_text(t).float().cpu().numpy())

def make_encoder(kind):
    if kind in ("clip", "auto"):
        try: return ClipEncoder()
        except Exception as e:
            if kind == "clip": sys.exit(f"CLIP unavailable: {e}")
            log("Falling back to histogram encoder (no text queries).")
    return HistEncoder()

# =============================================================================
# 3. Online segmentation (CUSUM) + budgeted memory
# =============================================================================
class StreamMemory:
    def __init__(self, budget=64, h=12.0, k=6.0, w=8, eta=0.002, mode="z", hist=600, floor=1e-3, min_len=2):
        self.budget, self.h, self.k, self.w, self.eta, self.mode = budget, h, k, w, eta, mode
        self.hist, self.floor, self.min_len = hist, floor, min_len
        self.mem: List[list] = []
        self.cur = None; self.g = 0.0; self.buf = []; self.cps: List[int] = []; self.novelty = []; self.score = []
        self._past: List[float] = []

    def _stat(self, d):
        if self.mode == "abs": return d
        past = self._past[-self.hist:]
        if len(past) < 10: return 0.0
        med = float(np.median(past)); mad = float(np.median(np.abs(np.array(past) - med)))
        return (d - med) / (1.4826 * mad + self.floor)

    def push(self, t, v):
        if self.cur is None:
            self.cur = [t, t + 1, v.copy(), 1]; self.buf = [v]; self.novelty.append(0.0); self.score.append(0.0); return
        ref = unit(np.mean(self.buf[-self.w:], axis=0))
        d = 1.0 - float(ref @ v); self.novelty.append(d)
        x = self._stat(d); self.score.append(x)
        self.g = max(0.0, self.g + x - self.k)
        if self.g > self.h and self.cur[3] >= self.min_len:
            self.mem.append(self.cur); self.cps.append(t)
            self.cur = [t, t + 1, v.copy(), 1]; self.buf = [v]; self.g = 0.0
            self._compress()
        else:
            self.cur[1] = t + 1; self.cur[2] = self.cur[2] + v; self.cur[3] += 1; self.buf.append(v)
            self._past.append(d)

    def _compress(self):
        while len(self.mem) > self.budget:
            M = unit(np.array([m[2] for m in self.mem]))
            sims = np.sum(M[:-1] * M[1:], axis=1)
            lens = np.array([m[3] for m in self.mem])
            i = int(np.argmax(sims - self.eta * (lens[:-1] + lens[1:])))
            a, b = self.mem[i], self.mem[i + 1]
            self.mem[i] = [a[0], b[1], a[2] + b[2], a[3] + b[3]]
            del self.mem[i + 1]

    def segments(self): return self.mem + ([self.cur] if self.cur else [])

def calibrate_cusum(V, warmup, w=8):
    n = min(len(V), max(w + 5, warmup))
    d = []
    for t in range(w, n):
        ref = unit(V[t - w:t].mean(0)); d.append(1 - float(ref @ V[t]))
    d = np.array(d) if d else np.array([0.05])
    med = float(np.median(d)); mad = float(np.median(np.abs(d - med))) + 1e-6
    kappa = med + 3.0 * 1.4826 * mad
    h = max(2.0 * (kappa - med), float(np.quantile(d, 0.995) - med))
    return dict(kappa=kappa, h=h, novelty_median=med, novelty_mad=mad, warmup_frames=int(n))

# =============================================================================
# 4. Grounding and Helper Logic
# =============================================================================
def max_subarray(scores, tau):
    best, cur, bs, be, s0 = -1e18, 0.0, 0, 1, 0
    for i, x in enumerate(scores - tau):
        if cur <= 0: cur, s0 = x, i
        else: cur += x
        if cur > best: best, bs, be = cur, s0, i + 1
    return bs, be

def ground_memory(segs, q, eps_z=0.5):
    E = unit(np.array([m[2] for m in segs])); s = E @ q
    z = (s - s.mean()) / (s.std() + 1e-9)
    j = int(np.argmax(z)); a, b = j, j + 1
    while a > 0 and z[a - 1] > z[j] - eps_z: a -= 1
    while b < len(z) and z[b] > z[j] - eps_z: b += 1
    return segs[a][0], segs[b - 1][1], float(s[j]), float(z[j])

def ground_offline(V, q, quant=0.985):
    s = V @ q; a, b = max_subarray(s, np.quantile(s, quant) - 0.01)
    return a, b, float(s[a:b].mean())

def ground_uniform(V, q, budget):
    n = len(V); stride = max(1, math.ceil(n / budget)); idx = np.arange(0, n, stride)
    s = V[idx] @ q; tau = np.quantile(s, 0.97) if len(s) > 30 else s.max() - 0.01
    a, b = max_subarray(s, tau - 0.01)
    return int(idx[a]), int(min(n, idx[b - 1] + stride)), float(s[a:b].mean())

def iou(a, b):
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0])); union = max(a[1], b[1]) - min(a[0], b[0])
    return inter / union if union > 0 else 0.0

# =============================================================================
# 5. Tracking and Association (Kalman RTS Fallback)
# =============================================================================
def detect_people(frames, every=1):
    hog = cv2.HOGDescriptor(); hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
    dets = []
    for i, f in enumerate(frames):
        if i % every: dets.append([]); continue
        rects, weights = hog.detectMultiScale(f, winStride=(8, 8), padding=(8, 8), scale=1.05)
        H, W = f.shape[:2]
        dets.append([((x + w / 2) / W, (y + h / 2) / H, float(wt)) for (x, y, w, h), wt in
                     zip(rects, np.ravel(weights) if len(weights) else []) if float(wt) > 0.5])
    return dets

def associate(dets, gate=0.12, max_miss=10, min_len=8):
    tracks, active, nid = [], [], 0
    for t, ds in enumerate(dets):
        used = set()
        for tr in active:
            last = tr["obs"][-1][1:3] if tr["obs"] else None
            best, bj = gate, None
            for j, d in enumerate(ds):
                if j in used or last is None: continue
                dist = math.hypot(d[0] - last[0], d[1] - last[1])
                if dist < best: best, bj = dist, j
            if bj is not None:
                used.add(bj); tr["obs"].append((t, ds[bj][0], ds[bj][1])); tr["miss"] = 0
            else:
                tr["miss"] += 1
        for j, d in enumerate(ds):
            if j not in used:
                nid += 1; active.append(dict(id=f"ID-{nid:02d}", obs=[(t, d[0], d[1])], miss=0))
        done = [tr for tr in active if tr["miss"] > max_miss]
        tracks += done; active = [tr for tr in active if tr["miss"] <= max_miss]
    tracks += active
    return [tr for tr in tracks if len(tr["obs"]) >= min_len]

def kalman_rts(obs, T0, T1, q=1e-4, r=0.02**2):
    F = np.array([[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]], float)
    Hm = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], float)
    Q = np.diag([q, q, q / 4, q / 4]); R = np.eye(2) * r
    om = {t: np.array([x, y]) for t, x, y in obs}
    n = T1 - T0 + 1
    x = np.array([obs[0][1], obs[0][2], 0, 0], float); P = np.eye(4) * 0.01
    xf, Pf, xp, Pp = np.zeros((n, 4)), np.zeros((n, 4, 4)), np.zeros((n, 4)), np.zeros((n, 4, 4))
    for i in range(n):
        x = F @ x; P = F @ P @ F.T + Q; xp[i], Pp[i] = x, P
        z = om.get(T0 + i)
        if z is not None:
            S = Hm @ P @ Hm.T + R; K = P @ Hm.T @ np.linalg.inv(S)
            x = x + K @ (z - Hm @ x); P = (np.eye(4) - K @ Hm) @ P
        xf[i], Pf[i] = x, P
    xs = xf.copy()
    for i in range(n - 2, -1, -1):
        G = Pf[i] @ F.T @ np.linalg.inv(Pp[i + 1]); xs[i] = xf[i] + G @ (xs[i + 1] - xp[i + 1])
    return xf[:, :2], xs[:, :2]

# =============================================================================
# 6. Speech (ASR) and OCR
# =============================================================================
@dataclass
class Word:
    start: float
    end: float
    word: str
    source: str = "asr"

def extract_audio(video, wav):
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", video, "-vn", "-ac", "1", "-ar", "16000", wav]
    return subprocess.run(cmd).returncode == 0 and os.path.exists(wav) and os.path.getsize(wav) > 1000

def run_asr(video, kind, model_size, language):
    if kind == "none": return []
    tmp = tempfile.mkdtemp(); wav = os.path.join(tmp, "audio.wav")
    if not shutil.which("ffmpeg") or not extract_audio(video, wav): return []
    words = []
    for k in ([kind] if kind != "auto" else ["faster-whisper", "whisper"]):
        try:
            if k == "faster-whisper":
                from faster_whisper import WhisperModel
                m = WhisperModel(model_size, device="auto", compute_type="int8")
                segs, _ = m.transcribe(wav, word_timestamps=True, language=language)
                for s in segs:
                    for w in (s.words or []): words.append(Word(float(w.start), float(w.end), w.word.strip()))
                return words
        except Exception:
            pass
    return []

def run_ocr(frames, times, every_s, langs):
    try: import easyocr
    except ImportError: return []
    reader = easyocr.Reader(langs, gpu=False, verbose=False)
    out, last = [], -1e9
    for f, t in zip(frames, times):
        if t - last < every_s: continue
        last = t
        for _, text, conf in reader.readtext(f):
            if conf > 0.4:
                for tk in text.split(): out.append(Word(float(t), float(t) + every_s, tk, "ocr"))
    return out

# =============================================================================
# 7. Guardrail Engine
# =============================================================================
DEFAULT_LEX = {"damn": 1, "hell": 1, "crap": 1, "fuck": 3, "fucking": 3, "shit": 3, "bitch": 3}
LEET = str.maketrans({"@": "a", "4": "a", "1": "i", "!": "i", "3": "e", "0": "o", "$": "s", "5": "s"})

class Guardrail:
    def __init__(self, lexicon: Dict[str, int]):
        self.lex = {k.lower(): int(v) for k, v in lexicon.items()}
    @staticmethod
    def normalize(w):
        w = unicodedata.normalize("NFKC", w.lower()).translate(LEET)
        return re.sub(r"[^a-z]", "", w)
    def detect(self, tokens: List[str]) -> List[int]:
        flags = [0] * len(tokens)
        for i, t in enumerate(tokens):
            norm = self.normalize(t)
            if norm in self.lex: flags[i] = self.lex[norm]
        return flags

class Anonymizer:
    def __init__(self, extra=()): self.map = {}; self.names = {n.strip().lower() for n in extra}
    def run(self, words: List[Word]):
        out = []
        for w in words:
            tok = w.word; core = tok.lower().strip(".,!?;:")
            if "@" in tok and "." in tok: tok = "[EMAIL]"
            elif core in self.names: tok = "[PERSON]"
            out.append(Word(w.start, w.end, tok, w.source))
        return out, {}

DEFAULT_CTX = dict(intercept=-3.4, severity=1.3, targeted=1.9, educational=-2.5, exclamatory=-0.55)
ACTIONS = ["pass", "log", "caption-mask", "audio-bleep", "delay+review", "cut-segment"]
LAT_MS = np.array([0, 0, 40, 120, 4000, 250]); RESID = np.array([1.0, 0.95, 0.45, 0.1, 0.05, 0.0])
HARM = {1: 0.4, 2: 1.5, 3: 5.0}

def context_features(tokens, i, edu_channel=False, starts=None):
    excl = tokens[i].endswith("!")
    return dict(targeted=0, educational=int(edu_channel), exclamatory=int(excl))

def harm_posterior(sev, f, coef=DEFAULT_CTX):
    z = coef["intercept"] + coef["severity"] * sev + coef["targeted"] * f["targeted"] + \
        coef["educational"] * f["educational"] + coef["exclamatory"] * f["exclamatory"]
    return 1 / (1 + math.exp(-z))

def choose_action(p, sev, gamma, lam, lmax_ms):
    cost = p * gamma * HARM[sev] * RESID + lam * (np.array([0, 0.01, 0.06, 0.15, 0.35, 1.0]))
    cost = np.where(LAT_MS <= lmax_ms, cost, np.inf)
    return int(np.argmin(cost))

# =============================================================================
# 8. Rendering Redactions
# =============================================================================
def render_redacted(video, out_path, bleeps):
    cap = cv2.VideoCapture(video); fps = cap.get(cv2.CAP_PROP_FPS) or 25
    W, H = int(cap.get(3)), int(cap.get(4))
    tmpv = out_path + ".noaudio.mp4"
    wr = cv2.VideoWriter(tmpv, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    while True:
        ok, fr = cap.read()
        if not ok: break
        wr.write(fr)
    cap.release(); wr.release()
    if bleeps:
        en = "+".join(f"between(t,{x:.3f},{y:.3f})" for x, y in bleeps)
        fc = f"[1:a]volume=0:enable='{en}'[a0];[2:a]volume=0.25,volume=0:enable='not({en})'[b];[a0][b]amix=inputs=2[a]"
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", tmpv, "-i", video, "-f", "lavfi", "-i", "sine=frequency=1000",
               "-filter_complex", fc, "-map", "0:v", "-map", "[a]", "-c:v", "libx264", "-c:a", "aac", out_path]
    else:
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", tmpv, "-i", video, "-map", "0:v", "-map", "1:a?",
               "-c:v", "libx264", "-c:a", "aac", out_path]
    subprocess.run(cmd); os.remove(tmpv)
    return out_path

# =============================================================================
# 9. Main Pipeline Orchestration
# =============================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", default="vtg_out")
    ap.add_argument("--queries", nargs="*", default=[])
    ap.add_argument("--fps", type=float, default=1.0)
    ap.add_argument("--budget", type=int, default=64)
    ap.add_argument("--encoder", choices=["auto", "clip", "hist"], default="auto")
    ap.add_argument("--asr", choices=["auto", "none"], default="auto")
    ap.add_argument("--asr-model", default="small")
    ap.add_argument("--language", default=None)
    ap.add_argument("--render-redacted", action="store_true")
    ap.add_argument("--audience-minors", action="store_true")
    ap.add_argument("--latency-ms", type=float, default=500)
    ap.add_argument("--lam", type=float, default=1.0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    
    log(f"Analyzing video: {a.video}")
    frames, times, meta = sample_frames(a.video, a.fps)
    if len(frames) < 10: sys.exit("Video too short!")
    
    enc = make_encoder(a.encoder)
    V = enc.images(frames)
    mem = StreamMemory(budget=a.budget)
    for i, v in enumerate(V): mem.push(i, v)
    segs = mem.segments()
    sec = lambda idx: float(times[min(idx, len(times) - 1)])
    
    report = {"video": os.path.basename(a.video), "change_points": len(mem.cps), "segments_kept": len(segs)}
    
    if a.queries and enc.supports_text:
        Q = enc.texts(a.queries)
        report["grounding"] = []
        for qt, qv in zip(a.queries, Q):
            a0, b0, sc, zc = ground_memory(segs, qv)
            report["grounding"].append({"query": qt, "start": sec(a0), "end": sec(b0)})
            log(f"Grounding: {qt} -> {sec(a0):.1f}s to {sec(b0):.1f}s")
            
    words = run_asr(a.video, a.asr, a.asr_model, a.language)
    anon = Anonymizer(); words, _ = anon.run(words)
    guard = Guardrail(DEFAULT_LEX); gamma = 2.5 if a.audience_minors else 1.0
    events, bleeps = [], []
    
    ws = [w for w in words if w.source == "asr"]; toks = [w.word for w in ws]
    flags = guard.detect(toks)
    for i, sev in enumerate(flags):
        if not sev: continue
        f = context_features(toks, i)
        p = harm_posterior(sev, f)
        act = choose_action(p, sev, gamma, a.lam, a.latency_ms)
        events.append({"time": ws[i].start, "word": ws[i].word, "action": ACTIONS[act]})
        if ACTIONS[act] in ("audio-bleep", "delay+review"):
            bleeps.append((ws[i].start - 0.05, ws[i].end + 0.05))
            
    if a.render_redacted:
        log("Rendering redacted output...")
        render_redacted(a.video, os.path.join(a.out, "redacted.mp4"), bleeps)
        
    with open(os.path.join(a.out, "report.json"), "w") as f:
        json.dump(report, f, indent=2)
    log("Pipeline completed successfully!")

if __name__ == "__main__":
    main()
