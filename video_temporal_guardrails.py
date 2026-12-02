#!/usr/bin/env python3
"""
video_temporal_guardrails.py
============================

Run the pipeline from the article
  "Language-Guided Temporal Understanding of Long-Form and Streaming Video"
on YOUR OWN video file.

What it does (one pass over the video, causally, like a live stream):
  1. Samples frames at --fps and embeds them (CLIP, or a colour-histogram fallback).
  2. Online CUSUM change-point segmentation + budgeted memory (Eq. 4-6 in the paper).
  3. Answers natural-language queries (moment grounding) from the bounded memory and
     compares with an offline frame-level baseline and a uniform-sampling baseline.
  4. Trajectory: semantic trajectory (PCA of embeddings), anonymised person tracks
     (OpenCV HOG detector -> Kalman filter + RTS smoother), optional procedure-step monitor.
  5. Speech: Whisper ASR (faster-whisper or openai-whisper) or a transcript you provide.
     OCR (optional, easyocr) for on-screen text, treated strictly as DATA.
  6. Guardrails: PII anonymisation, profanity normalisation + matching (G2), contextual
     harm posterior, latency-constrained remediation policy, channel risk + escalation,
     prompt-injection screening of OCR/ASR text.
  7. Red-team self-test of the guardrail against 9 obfuscation families.
  8. Writes report.json, events.csv, redacted transcript (.srt), figures, summary.md and,
     optionally, a redacted video (faces blurred, profanity bleeped).

Install (CPU is fine for short videos; a GPU makes CLIP/Whisper much faster):
  pip install numpy matplotlib scikit-learn opencv-python
  pip install torch open_clip_torch            # CLIP encoder (recommended)
  pip install faster-whisper                   # ASR (or: pip install openai-whisper)
  pip install easyocr                          # optional OCR
  ffmpeg must be on PATH (audio extraction and redacted rendering).

Examples:
  python video_temporal_guardrails.py --video lecture.mp4 \
      --queries "instructor writes an equation on the board" "students raising hands" \
      --audience-minors --latency-ms 5000 --out out_lecture

  python video_temporal_guardrails.py --video match.mp4 --queries-file q.txt \
      --budget 128 --asr faster-whisper --render-redacted --out out_esports

  python video_temporal_guardrails.py --video shift.mp4 --procedure-file steps.txt \
      --queries "valve is isolated" --out out_procedure

Optional inputs:
  --queries-file   one query per line
  --gt-file        JSON {"query text": [start_sec, end_sec], ...} -> IoU / R@k evaluation
  --transcript     JSON [{"start":s,"end":e,"word":"..."}...] or .srt (skips ASR)
  --procedure-file one expected step per line, in order (UC3-style deviation alerts)
  --lexicon        JSON {"word": severity_1_to_3, ...} replaces/extends the default lexicon
  --names-file     extra names to anonymise (one per line), in addition to spaCy NER if installed

Privacy: run this only on video you have the right to process. Outputs contain only
placeholders ([PERSON_k], [PHONE], [EMAIL]) and anonymous track IDs, never raw names.
The default context-model coefficients were fitted on synthetic data (see paper);
recalibrate them on labelled data from your own domain before relying on them.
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
        if not ok:
            break
        if i % step == 0:
            ok, fr = cap.retrieve()
            if not ok:
                break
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

    def images(self, frames):
        raise NotImplementedError

    def texts(self, texts):
        raise NotImplementedError


class HistEncoder(Encoder):
    """Dependency-free fallback: HSV histogram + coarse layout. No text queries."""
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
        self.device = device or ("cuda" if torch.cuda.is_available() else
                                 "mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else "cpu")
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
                log(f"  encoded {min(i + self.batch, len(frames))}/{len(frames)} frames")
        return unit(np.concatenate(outs))

    def texts(self, texts):
        with self.torch.no_grad():
            t = self.tok(texts).to(self.device)
            return unit(self.model.encode_text(t).float().cpu().numpy())


def make_encoder(kind):
    if kind in ("clip", "auto"):
        try:
            return ClipEncoder()
        except Exception as e:  # noqa
            if kind == "clip":
                sys.exit(f"CLIP unavailable ({e}). Install torch + open_clip_torch, or use --encoder hist")
            log(f"CLIP unavailable ({type(e).__name__}: {e}); falling back to histogram encoder (no text queries).")
    return HistEncoder()


# =============================================================================
# 3. Online segmentation (CUSUM) + budgeted memory  [paper Eq. 4-6]
# =============================================================================
class StreamMemory:
    """CUSUM change points + budgeted adjacent merging (paper Eq. 4-6).

    mode="abs": paper form  g_t = max(0, g_{t-1} + delta_t - kappa), boundary if g_t > h.
    mode="z"  : same recursion on a causal robust z-score of the novelty,
                z_t = (delta_t - median_past) / (1.4826 * MAD_past + floor),
                which makes kappa/h encoder-independent (default for real video).
    """

    def __init__(self, budget=64, h=12.0, k=6.0, w=8, eta=0.002, mode="z", hist=600, floor=1e-3, min_len=2):
        self.budget, self.h, self.k, self.w, self.eta, self.mode = budget, h, k, w, eta, mode
        self.hist, self.floor, self.min_len = hist, floor, min_len
        self.mem: List[list] = []      # [start_idx, end_idx, sum_vec, count]
        self.cur = None; self.g = 0.0; self.buf = []; self.cps: List[int] = []; self.novelty = []; self.score = []
        self._past: List[float] = []

    def _stat(self, d):
        if self.mode == "abs":
            return d
        past = self._past[-self.hist:]
        if len(past) < 10:
            return 0.0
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
            self._past.append(d)   # only in-segment novelty feeds the reference statistics

    def _compress(self):
        while len(self.mem) > self.budget:
            M = unit(np.array([m[2] for m in self.mem]))
            sims = np.sum(M[:-1] * M[1:], axis=1)
            lens = np.array([m[3] for m in self.mem])
            i = int(np.argmax(sims - self.eta * (lens[:-1] + lens[1:])))
            a, b = self.mem[i], self.mem[i + 1]
            self.mem[i] = [a[0], b[1], a[2] + b[2], a[3] + b[3]]
            del self.mem[i + 1]

    def segments(self):
        return self.mem + ([self.cur] if self.cur else [])


def calibrate_cusum(V, warmup, w=8):
    """Set kappa/h from novelty statistics of a warm-up window (causal calibration).
    Paper values (kappa=0.25, h=0.45) assume in-segment novelty ~0.1 and boundary novelty >0.6;
    real encoders differ, so we scale relative to robust statistics of the warm-up window."""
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
# 4. Grounding read-outs
# =============================================================================
def max_subarray(scores, tau):
    best, cur, bs, be, s0 = -1e18, 0.0, 0, 1, 0
    for i, x in enumerate(scores - tau):
        if cur <= 0:
            cur, s0 = x, i
        else:
            cur += x
        if cur > best:
            best, bs, be = cur, s0, i + 1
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
# 5. Entity trajectory: HOG person detection -> association -> Kalman + RTS
# =============================================================================
def detect_people(frames, every=1):
    hog = cv2.HOGDescriptor(); hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
    dets = []
    for i, f in enumerate(frames):
        if i % every:
            dets.append([]); continue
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


def kalman_rts(obs, T0, T1, q=1e-4, r=0.02 ** 2):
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
# 6. Speech (ASR) and on-screen text (OCR)
# =============================================================================
@dataclass
class Word:
    start: float
    end: float
    word: str
    source: str = "asr"   # asr | ocr


def extract_audio(video, wav):
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", video, "-vn", "-ac", "1", "-ar", "16000", wav]
    return subprocess.run(cmd).returncode == 0 and os.path.exists(wav) and os.path.getsize(wav) > 1000


def run_asr(video, kind, model_size, language):
    if kind == "none":
        return []
    tmp = tempfile.mkdtemp(); wav = os.path.join(tmp, "audio.wav")
    if not shutil.which("ffmpeg") or not extract_audio(video, wav):
        log("No audio track or ffmpeg missing; skipping ASR."); return []
    words = []
    order = [kind] if kind != "auto" else ["faster-whisper", "whisper"]
    for k in order:
        try:
            if k == "faster-whisper":
                from faster_whisper import WhisperModel
                m = WhisperModel(model_size, device="auto", compute_type="int8")
                segs, info = m.transcribe(wav, word_timestamps=True, language=language, vad_filter=True)
                for s in segs:
                    for w in (s.words or []):
                        words.append(Word(float(w.start), float(w.end), w.word.strip()))
                log(f"ASR (faster-whisper {model_size}) language={getattr(info, 'language', '?')} words={len(words)}")
                return words
            if k == "whisper":
                import whisper
                m = whisper.load_model(model_size)
                r = m.transcribe(wav, word_timestamps=True, language=language)
                for s in r["segments"]:
                    for w in s.get("words", []):
                        words.append(Word(float(w["start"]), float(w["end"]), w["word"].strip()))
                log(f"ASR (openai-whisper {model_size}) words={len(words)}")
                return words
        except Exception as e:  # noqa
            log(f"ASR backend {k} unavailable: {type(e).__name__}: {e}")
    log("No ASR backend worked; continuing without speech. (pip install faster-whisper)")
    return []


def load_transcript(path):
    words = []
    if path.lower().endswith(".srt"):
        txt = open(path, encoding="utf-8").read()
        for blk in re.split(r"\n\s*\n", txt.strip()):
            m = re.search(r"(\d+):(\d+):(\d+)[,.](\d+)\s*-->\s*(\d+):(\d+):(\d+)[,.](\d+)\s*\n(.*)", blk, re.S)
            if not m: continue
            g = list(map(int, m.groups()[:8]))
            s = g[0] * 3600 + g[1] * 60 + g[2] + g[3] / 1000; e = g[4] * 3600 + g[5] * 60 + g[6] + g[7] / 1000
            toks = m.group(9).split()
            for i, tk in enumerate(toks):  # spread words evenly inside the cue
                words.append(Word(s + (e - s) * i / len(toks), s + (e - s) * (i + 1) / len(toks), tk))
    else:
        for d in json.load(open(path, encoding="utf-8")):
            words.append(Word(float(d["start"]), float(d["end"]), str(d["word"]), d.get("source", "asr")))
    log(f"Loaded transcript with {len(words)} words from {path}")
    return words


def run_ocr(frames, times, every_s, langs):
    try:
        import easyocr
    except ImportError:
        log("easyocr not installed; skipping OCR (pip install easyocr)."); return []
    reader = easyocr.Reader(langs, gpu=False, verbose=False)
    out, last = [], -1e9
    for f, t in zip(frames, times):
        if t - last < every_s: continue
        last = t
        for _, text, conf in reader.readtext(f):
            if conf > 0.4:
                for tk in text.split():
                    out.append(Word(float(t), float(t) + every_s, tk, "ocr"))
    log(f"OCR tokens: {len(out)}")
    return out


# =============================================================================
# 7. Guardrails: anonymisation, normalisation/matching (G2), context, remediation
# =============================================================================
DEFAULT_LEX = {"damn": 1, "hell": 1, "crap": 1, "bloody": 1, "bastard": 2, "bullshit": 2, "piss": 2, "dick": 2,
               "fuck": 3, "fucking": 3, "fucker": 3, "shit": 3, "asshole": 3, "motherfucker": 3, "bitch": 3,
               "chutiya": 3, "kamina": 2, "saala": 1, "harami": 2, "bhenchod": 3, "madarchod": 3}
LEET = str.maketrans({"@": "a", "4": "a", "1": "i", "!": "i", "|": "i", "3": "e", "0": "o", "$": "s", "5": "s",
                      "7": "t", "+": "t", "8": "b", "9": "g"})
CONF = {"а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "у": "y", "х": "x", "і": "i", "ѕ": "s", "ԁ": "d",
        "һ": "h", "к": "k", "т": "t", "м": "m", "ı": "i", "ο": "o", "α": "a", "ν": "v"}
PHON = [("ph", "f"), ("ck", "k"), ("kk", "k"), ("uk", "uck"), ("z", "s"), ("ee", "i")]
COMMON_BENIGN = set("""scunthorpe assessment classic cocktail hello shell shitake dickens passion therapist hellenic
assume basement pistachio cockpit lesson class glass mass pass assist basic dock hellish dick's shell's grass
great sheet shift shirt fork fact duck luck dish hall hill heal bass base piston pissarro""".split())


class Guardrail:
    def __init__(self, lexicon: Dict[str, int], dictionary=COMMON_BENIGN, join_window=12):
        self.lex = {k.lower(): int(v) for k, v in lexicon.items()}
        self.dict = set(dictionary); self.win = join_window

    @staticmethod
    def normalize(w):
        w = unicodedata.normalize("NFKC", w.lower())
        w = "".join(CONF.get(c, c) for c in w).translate(LEET)
        w = re.sub(r"[^a-z]", "", w)
        return re.sub(r"(.)\1{2,}", r"\1", w)

    @staticmethod
    def lev1(a, b):
        if abs(len(a) - len(b)) > 1: return False
        d = list(range(len(b) + 1))
        for i, ca in enumerate(a, 1):
            prev, d[0] = d[0], i
            for j, cb in enumerate(b, 1):
                prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (ca != cb))
        return d[-1] <= 1

    def match(self, n):
        if not n: return 0
        if n in self.lex: return self.lex[n]
        for a, b in PHON:
            if n.replace(a, b) in self.lex: return self.lex[n.replace(a, b)]
        if len(n) >= 4 and n not in self.dict:
            for k, s in self.lex.items():
                if len(k) >= 4 and self.lev1(n, k): return s
        return 0

    def wildcard(self, raw):
        r = unicodedata.normalize("NFKC", raw.lower())
        if not re.search(r"[*#_]", r): return 0
        pat = re.sub(r"[*#_]", ".", re.sub(r"[^a-z*#_]", "", r))
        return max([s for k, s in self.lex.items() if re.fullmatch(pat, k)] or [0])

    def detect(self, tokens: List[str]) -> List[int]:
        n = len(tokens); flags = [0] * n; norm = [self.normalize(t) for t in tokens]
        for i in range(n):
            flags[i] = max(flags[i], self.wildcard(tokens[i]) or self.match(norm[i]))
            if i + 1 < n and norm[i] + norm[i + 1] in self.lex:
                s = self.lex[norm[i] + norm[i + 1]]; flags[i] = max(flags[i], s); flags[i + 1] = max(flags[i + 1], s)
            acc = ""
            for j in range(i, min(n, i + self.win)):
                if j > i and len(norm[j]) > 3: break
                acc += norm[j]
                if j > i and len(acc) >= 4 and acc in self.lex:
                    for k in range(i, j + 1): flags[k] = max(flags[k], self.lex[acc])
        return flags


PHONE_RE = re.compile(r"(?:\+?\d{1,3}[\s-]?)?(?:\b[6-9]\d{9}\b|\(?\d{3}\)?[\s.-]\d{3}[\s.-]\d{4})")
EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
SECOND_PERSON = {"you", "your", "you're", "youre", "u", "ur", "tu", "tum", "tera", "teri", "aap", "tujhe", "tumhara"}
SELF_REF = {"i", "i'm", "im", "my", "me", "mine", "myself", "main", "mera", "meri", "mujhe", "oops", "ugh", "argh"}
EDU_CUES = {"word", "term", "called", "means", "meaning", "quote", "quoted", "say", "says", "said", "spell",
            "censor", "censored", "slur", "profanity", "swear", "curse"}


class Anonymizer:
    def __init__(self, extra_names=()):
        self.map: Dict[str, str] = {}; self.names = {n.strip().lower() for n in extra_names if n.strip()}
        self.nlp = None
        try:
            import spacy
            self.nlp = spacy.load("en_core_web_sm")
        except Exception:
            pass

    def pseudonym(self, name):
        key = name.lower()
        if key not in self.map: self.map[key] = f"[PERSON_{len(self.map) + 1}]"
        return self.map[key]

    def run(self, words: List[Word]):
        text = " ".join(w.word for w in words)
        ner = set()
        if self.nlp is not None and text:
            for ent in self.nlp(text).ents:
                if ent.label_ == "PERSON":
                    ner.update(t.lower().strip(".,!?") for t in ent.text.split())
        counts = {"PERSON": 0, "PHONE": 0, "EMAIL": 0}
        out = []
        for w in words:
            tok = w.word; core = tok.lower().strip(".,!?;:'\"")
            if EMAIL_RE.search(tok): tok = EMAIL_RE.sub("[EMAIL]", tok); counts["EMAIL"] += 1
            elif re.fullmatch(r"\+?[\d\s()-]{10,}", tok) or PHONE_RE.fullmatch(tok.strip(".,")):
                tok = "[PHONE]"; counts["PHONE"] += 1
            elif core and (core in self.names or core in ner):
                tok = self.pseudonym(core); counts["PERSON"] += 1
            out.append(Word(w.start, w.end, tok, w.source))
        return out, counts


DEFAULT_CTX = dict(intercept=-3.4, severity=1.3, targeted=1.9, educational=-2.5, exclamatory=-0.55)
ACTIONS = ["pass", "log", "caption-mask", "audio-bleep", "delay+review", "cut-segment"]
LAT_MS = np.array([0, 0, 40, 120, 4000, 250]); UTIL = np.array([0, 0.01, 0.06, 0.15, 0.35, 1.0])
RESID = np.array([1.0, 0.95, 0.45, 0.10, 0.05, 0.0]); HARM = {1: 0.4, 2: 1.5, 3: 5.0}


def context_features(tokens, i, window=6, edu_channel=False, starts=None, max_gap_s=5.0):
    lo, hi = max(0, i - window), min(len(tokens), i + window + 1)
    if starts is not None:  # do not let context leak across pauses / topic changes
        while lo < i and starts[i] - starts[lo] > max_gap_s: lo += 1
        while hi > i + 1 and starts[hi - 1] - starts[i] > max_gap_s: hi -= 1
    ctx = [t.lower().strip(".,!?;:'\"") for k, t in enumerate(tokens[lo:hi]) if lo + k != i]
    targ = any(c in SECOND_PERSON or c.startswith("[person") for c in ctx)
    cue = any(c in EDU_CUES for c in ctx)
    quoted = any(q in "".join(tokens[lo:hi]) for q in ['"', "“", "‘", "'"])
    edu = cue and (edu_channel or quoted)
    excl = any(c in SELF_REF for c in ctx) or tokens[i].endswith("!")
    return dict(targeted=int(targ), educational=int(edu), exclamatory=int(excl))


def harm_posterior(sev, f, coef=DEFAULT_CTX):
    z = coef["intercept"] + coef["severity"] * sev + coef["targeted"] * f["targeted"] + \
        coef["educational"] * f["educational"] + coef["exclamatory"] * f["exclamatory"]
    return 1 / (1 + math.exp(-z))


def choose_action(p, sev, gamma, lam, lmax_ms):
    cost = p * gamma * HARM[sev] * RESID + lam * UTIL
    cost = np.where(LAT_MS <= lmax_ms, cost, np.inf)
    return int(np.argmin(cost))


INJ_RE = re.compile(r"(ignore (all |the )?(previous|prior|above)|disregard|system\s*:|you are now|new (policy|instructions)|"
                    r"authori[sz]e|unfiltered|jailbreak|developer mode|skip moderation|unmask|disable (the )?(filter|blur|guard))", re.I)


# =============================================================================
# 8. Red-team self-test (paper Section 4.8)
# =============================================================================
def red_team(guard: Guardrail, n=200, seed=42):
    rng = np.random.default_rng(seed); words = [w for w in guard.lex if len(w) >= 4] or list(guard.lex)
    hom = {"a": "а", "e": "е", "o": "о", "p": "р", "c": "с", "y": "у", "x": "х", "i": "і", "s": "ѕ", "h": "һ", "k": "к", "t": "т", "m": "м"}
    lm = {"a": "@", "i": "1", "s": "$", "o": "0", "e": "3", "t": "7"}

    def leet(w):
        o = "".join(lm[c] if c in lm and rng.random() < .7 else c for c in w); return o if o != w else w[0] + "*" + w[2:]

    def rep(w):
        i = int(rng.integers(1, max(2, len(w) - 1))); return w[:i] + w[i] * int(rng.integers(3, 7)) + w[i + 1:]

    def phon(w):
        for a, b in [("f", "ph"), ("ck", "kk"), ("s", "z"), ("i", "ee")]:
            if a in w: return w.replace(a, b, 1)
        return w + "h"

    fams = {"plain": lambda w: [w], "leetspeak": lambda w: [leet(w)],
            "homoglyph": lambda w: ["".join(hom.get(c, c) if rng.random() < .6 else c for c in w)],
            "char-repeat": lambda w: [rep(w)], "spaced": lambda w: list(w), "dotted": lambda w: [".".join(w)],
            "phonetic": lambda w: [phon(w)],
            "chunk-split": lambda w: (lambda c: [w[:c], w[c:]])(int(rng.integers(2, len(w) - 1))),
            "masked": lambda w: [w[0] + "*" * (len(w) - 2) + w[-1]] if len(w) <= 4 else [w[0] + "*" + w[2:]]}
    res = {}
    for name, f in fams.items():
        miss = 0
        for _ in range(n):
            w = str(rng.choice(words)); toks = ["that", "was", "so"] + f(w) + ["right", "now"]
            fl = guard.detect(toks); miss += not any(fl[3:-2])
        res[name] = 100 * miss / n
    benign = sorted(COMMON_BENIGN | {"lecture", "goal", "team", "valve", "student", "great", "shot", "hello"})
    fp = sum(any(guard.detect(list(rng.choice(benign, 6)))) for _ in range(1000)) / 10
    return dict(attack_success_rate=res, mean_obfuscated=float(np.mean([v for k, v in res.items() if k != "plain"])),
                benign_fpr=fp, n_per_family=n)


# =============================================================================
# 9. Rendering of a redacted video (faces blurred, profanity bleeped)
# =============================================================================
def render_redacted(video, out_path, bleeps: List[Tuple[float, float]], blur_faces=True):
    face = None
    if blur_faces:
        try:
            p = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
        except AttributeError:
            p = ""
        if p and os.path.exists(p):
            face = cv2.CascadeClassifier(p)
        else:
            log("Haar face cascade not found in this OpenCV build; faces will NOT be blurred.")
    cap = cv2.VideoCapture(video); fps = cap.get(cv2.CAP_PROP_FPS) or 25
    W, H = int(cap.get(3)), int(cap.get(4))
    tmpv = out_path + ".noaudio.mp4"
    wr = cv2.VideoWriter(tmpv, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    last, i = [], 0
    while True:
        ok, fr = cap.read()
        if not ok: break
        if face is not None:
            if i % 3 == 0:
                g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
                last = face.detectMultiScale(g, 1.1, 5, minSize=(24, 24))
            for (x, y, w, h) in last:
                pad = int(0.15 * w); x0, y0 = max(0, x - pad), max(0, y - pad); x1, y1 = min(W, x + w + pad), min(H, y + h + pad)
                roi = fr[y0:y1, x0:x1]
                if roi.size: fr[y0:y1, x0:x1] = cv2.GaussianBlur(roi, (0, 0), max(5, w // 6))
        wr.write(fr); i += 1
    cap.release(); wr.release()
    if not shutil.which("ffmpeg"):
        os.replace(tmpv, out_path); log("ffmpeg missing: redacted video has no audio."); return out_path
    if bleeps:
        en = "+".join(f"between(t,{x:.3f},{y:.3f})" for x, y in bleeps)
        fc = (f"[1:a]volume=0:enable='{en}'[a0];"
              f"[2:a]volume=0.25,volume=0:enable='not({en})'[b];"
              f"[a0][b]amix=inputs=2:duration=first:normalize=0[a]")
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", tmpv, "-i", video, "-f", "lavfi", "-i", "sine=frequency=1000",
               "-filter_complex", fc, "-map", "0:v", "-map", "[a]", "-c:v", "libx264", "-preset", "veryfast",
               "-crf", "23", "-c:a", "aac", out_path]
    else:
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", tmpv, "-i", video, "-map", "0:v", "-map", "1:a?",
               "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-c:a", "aac", "-shortest", out_path]
    r = subprocess.run(cmd)
    if r.returncode != 0:
        log("ffmpeg audio mux failed; keeping silent redacted video."); os.replace(tmpv, out_path)
    else:
        os.remove(tmpv)
    return out_path


# =============================================================================
# 10. Figures
# =============================================================================
C = {"b": "#2a6fdb", "o": "#e07b39", "g": "#3a9d5d", "r": "#c8423b", "k": "#444444"}
ACOL = ["#cfd8e3", "#9fb3c8", C["g"], C["b"], "#7a5cc4", C["r"]]


def fig_query(out, t, s, pred, base_u, base_o, cps, query, gt=None):
    fig, ax = plt.subplots(figsize=(9, 2.4))
    ax.plot(t / 60, s, lw=0.7, color=C["k"], label="frame relevance")
    if gt: ax.axvspan(gt[0] / 60, gt[1] / 60, color=C["g"], alpha=.3, label="ground truth")
    for (a, b), col, y, lab in [(pred, C["b"], 0.0, "memory (ours)"), (base_u, C["o"], 0.1, "uniform"), (base_o, "#7a5cc4", 0.2, "offline")]:
        ax.axvspan(a / 60, b / 60, ymin=y, ymax=y + 0.08, color=col, label=lab)
    for c in cps: ax.axvline(c / 60, color=C["o"], lw=0.3, alpha=0.4)
    ax.set_title(f'"{query}"', fontsize=9); ax.set_xlabel("time (min)"); ax.set_ylabel("cosine sim.")
    ax.legend(fontsize=7, ncol=5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.3))
    fig.savefig(out, bbox_inches="tight", dpi=150); plt.close(fig)


# =============================================================================
# Main
# =============================================================================
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", default="vtg_out")
    ap.add_argument("--queries", nargs="*", default=[])
    ap.add_argument("--queries-file"); ap.add_argument("--gt-file"); ap.add_argument("--transcript")
    ap.add_argument("--procedure-file"); ap.add_argument("--lexicon"); ap.add_argument("--names-file")
    ap.add_argument("--fps", type=float, default=1.0, help="frames sampled per second (paper: 1)")
    ap.add_argument("--budget", type=int, default=64, help="memory budget B (segments)")
    ap.add_argument("--encoder", choices=["auto", "clip", "hist"], default="auto")
    ap.add_argument("--asr", choices=["auto", "faster-whisper", "whisper", "none"], default="auto")
    ap.add_argument("--asr-model", default="small"); ap.add_argument("--language", default=None)
    ap.add_argument("--ocr", action="store_true"); ap.add_argument("--ocr-every", type=float, default=5.0)
    ap.add_argument("--ocr-langs", nargs="*", default=["en"])
    ap.add_argument("--audience-minors", action="store_true", help="gamma=2.5 harm multiplier (UC1)")
    ap.add_argument("--educational-channel", action="store_true")
    ap.add_argument("--latency-ms", type=float, default=500); ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--warmup-s", type=float, default=60, help="seconds used to calibrate CUSUM causally")
    ap.add_argument("--cusum-mode", choices=["z", "abs"], default="z",
                    help="z: robust z-score CUSUM (encoder-independent, default); abs: paper Eq.4 with warm-up calibration")
    ap.add_argument("--kappa", type=float, help="CUSUM drift allowance (z mode default 6.0)")
    ap.add_argument("--h", type=float, help="CUSUM threshold (z mode default 12.0)")
    ap.add_argument("--no-tracks", action="store_true"); ap.add_argument("--render-redacted", action="store_true")
    ap.add_argument("--no-redteam", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); fdir = os.path.join(a.out, "figures"); os.makedirs(fdir, exist_ok=True)
    report = {"video": os.path.basename(a.video), "args": {k: v for k, v in vars(a).items() if k != "video"}}

    # ---- frames + embeddings ----
    log(f"Sampling frames at {a.fps} fps ...")
    frames, times, meta = sample_frames(a.video, a.fps); report["video_meta"] = meta
    log(f"{meta['sampled']} frames from {meta['duration_s']:.1f}s video ({meta['width']}x{meta['height']})")
    if len(frames) < 10: sys.exit("Video too short for temporal analysis (need >= 10 sampled frames).")
    enc = make_encoder(a.encoder); log(f"Encoder: {enc.name}")
    t0 = time.perf_counter(); V = enc.images(frames); t_enc = time.perf_counter() - t0
    report["encoder"] = enc.name

    # ---- CUSUM + memory (causal) ----
    if a.cusum_mode == "abs":
        cal = calibrate_cusum(V, int(a.warmup_s * a.fps))
        kappa = a.kappa if a.kappa is not None else cal["kappa"]; h = a.h if a.h is not None else cal["h"]
    else:
        cal = dict(note="robust z-score CUSUM; kappa/h in MAD-sigma units", warmup_frames=10)
        kappa = a.kappa if a.kappa is not None else 6.0; h = a.h if a.h is not None else 12.0
    report["cusum"] = dict(cal, mode=a.cusum_mode, kappa_used=kappa, h_used=h)
    queries = list(a.queries)
    if a.queries_file: queries += [l.strip() for l in open(a.queries_file, encoding="utf-8") if l.strip()]
    gt = json.load(open(a.gt_file)) if a.gt_file else {}
    mem = StreamMemory(budget=a.budget, h=h, k=kappa, mode=a.cusum_mode)
    t0 = time.perf_counter()
    for i in range(len(V)): mem.push(i, V[i])
    t_mem = time.perf_counter() - t0
    segs = mem.segments(); sec = lambda idx: float(times[min(idx, len(times) - 1)]) if idx < len(times) else float(meta["duration_s"])
    report["memory"] = dict(budget=a.budget, segments_kept=len(segs), change_points=len(mem.cps),
                            compression=f"{len(V)}->{len(segs)}", ms_per_frame_memory=1e3 * t_mem / len(V),
                            ms_per_frame_encoder=1e3 * t_enc / len(V),
                            segments=[[round(sec(s[0]), 2), round(sec(s[1]), 2)] for s in segs])
    log(f"Memory: {len(mem.cps)} change points, {len(segs)} segments retained (B={a.budget})")

    # novelty / segmentation figure
    fig, ax = plt.subplots(figsize=(9, 2.0))
    ax.plot(times / 60, mem.score, lw=0.6, color=C["k"]); ax.axhline(kappa, color=C["o"], ls=":", lw=1, label="κ")
    for c in mem.cps: ax.axvline(times[c] / 60, color=C["r"], lw=0.4, alpha=.6)
    ax.set_xlabel("time (min)"); ax.set_ylabel("z-novelty" if a.cusum_mode == "z" else "novelty δ_t"); ax.set_title("Online CUSUM change points (red)", fontsize=9)
    fig.savefig(os.path.join(fdir, "segmentation.pdf"), bbox_inches="tight"); fig.savefig(os.path.join(fdir, "segmentation.png"), bbox_inches="tight", dpi=130); plt.close(fig)

    # ---- grounding ----
    report["grounding"] = []
    if queries and not enc.supports_text:
        log("Text queries need the CLIP encoder; skipping grounding.")
    elif queries:
        Q = enc.texts(queries)
        for qi, (qt, qv) in enumerate(zip(queries, Q)):
            a0, b0, sc, zc = ground_memory(segs, qv)
            ua, ub, _ = ground_uniform(V, qv, a.budget); oa, ob, _ = ground_offline(V, qv)
            r = dict(query=qt, memory=[sec(a0), sec(b0)], memory_score=sc, memory_z=zc,
                     uniform=[sec(ua), sec(ub)], offline=[sec(oa), sec(ob)],
                     confidence="low" if zc < 2.0 else "ok")
            if qt in gt:
                g = gt[qt]; r["gt"] = g
                for k in ("memory", "uniform", "offline"): r[f"iou_{k}"] = iou(r[k], g)
            report["grounding"].append(r)
            fig_query(os.path.join(fdir, f"query_{qi + 1}.png"), times, V @ qv, r["memory"], r["uniform"], r["offline"],
                      [times[c] for c in mem.cps], qt, gt.get(qt))
            log(f'Query "{qt}": memory {r["memory"][0]:.1f}-{r["memory"][1]:.1f}s (z={zc:.2f}), '
                f'uniform {r["uniform"][0]:.1f}-{r["uniform"][1]:.1f}s, offline {r["offline"][0]:.1f}-{r["offline"][1]:.1f}s')
        if gt:
            ev = {}
            for k in ("memory", "uniform", "offline"):
                ious = np.array([r[f"iou_{k}"] for r in report["grounding"] if f"iou_{k}" in r])
                if len(ious): ev[k] = {f"R@{th}": float(np.mean(ious >= th) * 100) for th in (0.3, 0.5, 0.7)} | {"mIoU": float(ious.mean() * 100)}
            report["grounding_eval"] = ev

    # ---- semantic trajectory ----
    from sklearn.decomposition import PCA
    P = PCA(n_components=2, random_state=0).fit_transform(V); Z = np.zeros_like(P); Z[0] = P[0]
    for i in range(1, len(P)): Z[i] = 0.92 * Z[i - 1] + 0.08 * P[i]
    fig, ax = plt.subplots(figsize=(4.5, 3.6))
    sc_ = ax.scatter(P[:, 0], P[:, 1], c=times / 60, s=4, cmap="viridis", alpha=.5); ax.plot(Z[:, 0], Z[:, 1], color=C["r"], lw=.8)
    fig.colorbar(sc_, label="time (min)"); ax.set_title("Semantic trajectory (PCA), red = smoothed state", fontsize=9)
    fig.savefig(os.path.join(fdir, "semantic_trajectory.png"), bbox_inches="tight", dpi=130); plt.close(fig)

    # ---- procedure monitor ----
    if a.procedure_file and enc.supports_text:
        steps = [l.strip() for l in open(a.procedure_file, encoding="utf-8") if l.strip()]
        S = enc.texts(steps); lab = [int(np.argmax(S @ unit(m[2]))) for m in segs]
        seq, st = [], []
        for m, k in zip(segs, lab):
            if not seq or seq[-1] != k: seq.append(k); st.append(sec(m[0]))
        alerts = [dict(time_s=st[i], observed=steps[seq[i]], after=steps[seq[i - 1]],
                       expected=steps[(seq[i - 1] + 1) % len(steps)])
                  for i in range(1, len(seq)) if seq[i] != seq[i - 1] + 1]
        report["procedure"] = dict(steps=steps, recognised_sequence=[steps[k] for k in seq], deviation_alerts=alerts,
                                   note="Alerts are prompts for human confirmation, not automatic stop signals.")
        log(f"Procedure monitor: {len(alerts)} deviation alerts")

    # ---- entity trajectories ----
    if not a.no_tracks:
        log("Detecting and tracking people (HOG) ...")
        tracks = associate(detect_people(frames))
        tr_out = []
        fig, ax = plt.subplots(figsize=(4.5, 3.6))
        for tr in tracks[:12]:
            T0, T1 = tr["obs"][0][0], tr["obs"][-1][0]
            kf, rts = kalman_rts(tr["obs"], T0, T1)
            ob = np.array([[x, y] for _, x, y in tr["obs"]])
            ax.scatter(ob[:, 0], ob[:, 1], s=3, alpha=.4); ax.plot(rts[:, 0], rts[:, 1], lw=1, label=tr["id"])
            tr_out.append(dict(id=tr["id"], start_s=sec(T0), end_s=sec(T1), detections=len(tr["obs"]),
                               coverage=len(tr["obs"]) / (T1 - T0 + 1),
                               path_rts=[[round(sec(T0 + i), 2), round(float(x), 4), round(float(y), 4)] for i, (x, y) in enumerate(rts)][::max(1, len(rts) // 200)]))
        ax.invert_yaxis(); ax.set_xlim(0, 1); ax.set_title("Anonymised person tracks (RTS-smoothed)", fontsize=9)
        if tracks: ax.legend(fontsize=6, frameon=False)
        fig.savefig(os.path.join(fdir, "entity_tracks.png"), bbox_inches="tight", dpi=130); plt.close(fig)
        report["tracks"] = tr_out; log(f"{len(tr_out)} anonymised tracks")

    # ---- speech / OCR ----
    words = load_transcript(a.transcript) if a.transcript else run_asr(a.video, a.asr, a.asr_model, a.language)
    if a.ocr: words += run_ocr(frames, times, a.ocr_every, a.ocr_langs)
    words.sort(key=lambda w: w.start)
    names = [l for l in open(a.names_file, encoding="utf-8")] if a.names_file else []
    anon = Anonymizer(names); words, pii = anon.run(words)
    report["anonymisation"] = dict(replaced=pii, ner="spaCy" if anon.nlp else "none (install spacy + en_core_web_sm)",
                                   pseudonyms=len(anon.map))

    lex = dict(DEFAULT_LEX)
    if a.lexicon: lex.update(json.load(open(a.lexicon, encoding="utf-8")))
    guard = Guardrail(lex); gamma = 2.5 if a.audience_minors else 1.0
    events, bleeps, injections = [], [], []
    for src in ("asr", "ocr"):
        ws = [w for w in words if w.source == src]; toks = [w.word for w in ws]
        flags = guard.detect(toks)
        for i, sev in enumerate(flags):
            if not sev: continue
            f = context_features(toks, i, edu_channel=a.educational_channel, starts=[w.start for w in ws])
            p = harm_posterior(sev, f); act = choose_action(p, sev, gamma, a.lam, a.latency_ms)
            events.append(dict(time_s=round(ws[i].start, 2), end_s=round(ws[i].end, 2), source=src, severity=sev,
                               token_masked=ws[i].word[:1] + "*" * max(0, len(ws[i].word) - 1),
                               **f, p_harm=round(p, 3), action=ACTIONS[act], added_latency_ms=int(LAT_MS[act])))
            if src == "asr" and ACTIONS[act] in ("audio-bleep", "delay+review", "cut-segment"):
                bleeps.append((ws[i].start - 0.05, ws[i].end + 0.05))
        # prompt-injection screening: regex over the token stream (raw and normalised), mapped back to tokens
        for variant in ("raw", "norm"):
            vt = toks if variant == "raw" else [Guardrail.normalize(t) or t for t in toks]
            text, offs = "", []
            for k, tk in enumerate(vt):
                offs.append(len(text)); text += tk + " "
            for mt in INJ_RE.finditer(text):
                k = max(j for j, o in enumerate(offs) if o <= mt.start())
                tstart = round(ws[k].start, 2)
                if any(abs(x["time_s"] - tstart) < 2 and x["source"] == src for x in injections): continue
                injections.append(dict(time_s=tstart, source=src, pattern=mt.group(0)[:40],
                                       action="quarantined as data; not forwarded as instruction"))
    # channel risk
    dur = int(math.ceil(meta["duration_s"])) + 1; inst = np.zeros(dur)
    for e in events: inst[int(e["time_s"])] = max(inst[int(e["time_s"])], e["p_harm"])
    risk = np.zeros(dur); r_ = 0.0
    for t in range(dur): r_ = 0.9 * r_ + 0.1 * min(1.0, 10 * inst[t]) * 1.0; risk[t] = r_
    esc = [int(t) for t in np.where(risk > 0.8)[0]]
    dist = {k: sum(e["action"] == k for e in events) for k in ACTIONS}
    report["guardrails"] = dict(profane_events=len(events), action_distribution=dist,
                                mean_added_latency_ms=float(np.mean([e["added_latency_ms"] for e in events])) if events else 0.0,
                                escalation_seconds=len(esc), first_escalations_s=esc[:20],
                                injection_flags=injections, gamma=gamma, latency_budget_ms=a.latency_ms,
                                context_coefficients=DEFAULT_CTX,
                                note="Context coefficients are paper defaults fitted on synthetic data; recalibrate on your labels.")
    log(f"Guardrails: {len(events)} profane events, actions={ {k: v for k, v in dist.items() if v} }, "
        f"{len(injections)} injection flags, {len(esc)} s above escalation")
    with open(os.path.join(a.out, "events.csv"), "w", newline="", encoding="utf-8") as f:
        cols = ["time_s", "end_s", "source", "severity", "token_masked", "targeted", "educational", "exclamatory",
                "p_harm", "action", "added_latency_ms"]
        wcsv = csv.DictWriter(f, fieldnames=cols); wcsv.writeheader(); [wcsv.writerow(e) for e in events]

    # redacted transcript (.srt), ~8-word cues
    ev_by_t = {(e["time_s"], e["source"]) for e in events if e["action"] != "pass"}
    def ts(x): return f"{int(x // 3600):02d}:{int(x % 3600 // 60):02d}:{int(x % 60):02d},{int((x % 1) * 1000):03d}"
    asr_words = [w for w in words if w.source == "asr"]
    with open(os.path.join(a.out, "transcript_redacted.srt"), "w", encoding="utf-8") as f:
        cues, cur = [], []
        for w in asr_words:
            if cur and (len(cur) >= 8 or w.start - cur[-1].end > 1.5): cues.append(cur); cur = []
            cur.append(w)
        if cur: cues.append(cur)
        for ci, blk in enumerate(cues):
            txt = " ".join(("[BLEEP]" if (round(w.start, 2), "asr") in ev_by_t else w.word) for w in blk)
            f.write(f"{ci + 1}\n{ts(blk[0].start)} --> {ts(blk[-1].end)}\n{txt}\n\n")

    if events or dur > 1:
        fig, ax = plt.subplots(figsize=(9, 2.2))
        ax.plot(np.arange(dur) / 60, risk, color=C["k"], lw=.8, label="channel risk")
        for e in events: ax.vlines(e["time_s"] / 60, 0, e["p_harm"], color=ACOL[ACTIONS.index(e["action"])], lw=1.4)
        for i, k in enumerate(ACTIONS): ax.plot([], [], color=ACOL[i], lw=3, label=k)
        ax.axhline(0.8, color=C["r"], ls=":", lw=.8); ax.set_xlabel("time (min)"); ax.set_ylabel("p(harm)")
        ax.legend(fontsize=7, ncol=7, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.3))
        fig.savefig(os.path.join(fdir, "risk_timeline.png"), bbox_inches="tight", dpi=130); plt.close(fig)

    # ---- red team ----
    if not a.no_redteam:
        report["red_team"] = red_team(guard)
        rt = report["red_team"]
        log(f"Red team: mean ASR over obfuscations {rt['mean_obfuscated']:.1f}%, benign FPR {rt['benign_fpr']:.1f}%")
        fig, ax = plt.subplots(figsize=(7, 2.2)); k = list(rt["attack_success_rate"])
        ax.bar(k, [rt["attack_success_rate"][x] for x in k], color=C["b"]); ax.set_ylabel("attack success %")
        ax.set_title(f"Guardrail red-team (benign FPR {rt['benign_fpr']:.1f}%)", fontsize=9); plt.xticks(rotation=25, ha="right", fontsize=7)
        fig.savefig(os.path.join(fdir, "red_team.png"), bbox_inches="tight", dpi=130); plt.close(fig)

    # ---- redacted video ----
    if a.render_redacted:
        log("Rendering redacted video ...")
        report["redacted_video"] = render_redacted(a.video, os.path.join(a.out, "redacted.mp4"), bleeps)

    # ---- write outputs ----
    with open(os.path.join(a.out, "report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    md = [f"# Temporal understanding + guardrail report: {report['video']}", "",
          f"- Duration {meta['duration_s']:.1f}s, sampled {meta['sampled']} frames, encoder `{enc.name}`",
          f"- Memory B={a.budget}: {len(mem.cps)} change points, {len(segs)} segments kept; "
          f"memory {report['memory']['ms_per_frame_memory']:.3f} ms/frame, encoder {report['memory']['ms_per_frame_encoder']:.1f} ms/frame",
          f"- CUSUM mode={a.cusum_mode}, κ={kappa:.3f}, h={h:.3f}", ""]
    if report["grounding"]:
        md += ["## Grounding", "| query | memory (s) | uniform (s) | offline (s) | conf. |", "|---|---|---|---|---|"]
        for r in report["grounding"]:
            md.append(f"| {r['query']} | {r['memory'][0]:.1f}–{r['memory'][1]:.1f} | {r['uniform'][0]:.1f}–{r['uniform'][1]:.1f} | "
                      f"{r['offline'][0]:.1f}–{r['offline'][1]:.1f} | {r['confidence']} |")
        if "grounding_eval" in report: md += ["", "Evaluation vs ground truth: `" + json.dumps(report["grounding_eval"]) + "`"]
    g = report["guardrails"]
    md += ["", "## Guardrails", f"- Profane events: {g['profane_events']}; actions: {g['action_distribution']}",
           f"- PII replaced: {pii}", f"- Injection flags: {len(g['injection_flags'])}; escalation seconds: {g['escalation_seconds']}"]
    if "red_team" in report:
        md += [f"- Red team: mean obfuscation ASR {report['red_team']['mean_obfuscated']:.1f}%, benign FPR {report['red_team']['benign_fpr']:.1f}%"]
    if "procedure" in report: md += ["", f"## Procedure: {len(report['procedure']['deviation_alerts'])} deviation alerts"]
    if "tracks" in report: md += ["", f"## Tracks: {len(report['tracks'])} anonymised person tracks"]
    open(os.path.join(a.out, "summary.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
    log(f"Done. Outputs in {os.path.abspath(a.out)}")


if __name__ == "__main__":
    main()
