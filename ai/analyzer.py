import threading, time, traceback
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from ai.config import AI_MODES, AI_BACKENDS, DEFAULT_MODEL, DEFAULT_EMBED_MODEL, DEFAULT_PROMPT, env_api_key
from ai.backends import OpenRouterClient, CloudVisionBackend, LocalQwenBackend, BackendError, encode_jpeg, parse_json
from ai.motion import MotionDetector
from ai.index import VideoIndex, HashEmbedder, HASH_EMBED_MODEL, doc_text
from ai.rag import RAGEngine, fmt_ts

SEGMENT_SECONDS = 300 # roll frame observations up into a segment summary every 5 minutes of footage
SEGMENT_MAX_FRAMES = 40
MOTION_CHECK_INTERVAL = 0.2 # live streams: run the motion detector at most 5x per second
NOTIFY_COOLDOWN = 60
CONTEXT_SAMPLE_INTERVAL = 1.0 # keep a small low-res frame every second as temporal context
CONTEXT_FRAMES = 3            # earlier frames sent alongside the current one so the model sees movement
CONTEXT_WINDOW = 12           # seconds of history the context frames are taken from
SCENE_REFRESH = 6 * 3600      # re-learn the static scene profile (lighting, parked cars) every 6 hours

SEGMENT_PROMPT = """These are timestamped AI observations from security camera "{cam}" between {start} and {end}:
{lines}
Reconstruct what happened in this period the way a person who watched the whole recording would tell it: follow each person/vehicle
from arrival to departure, connect related observations into one event, and point out anything unusual.
Return ONLY JSON: {{"summary": "2-3 sentence account for the activity log",
 "narrative": "chronological story of the period with times",
 "events": ["one line per distinct event with its time, e.g. '14:02 courier in yellow vest leaves parcel at door and drives off in white van'"],
 "tags": ["lowercase keywords"], "risk": "none|low|medium|high"}}"""

def time_of_day(h):
  return "night" if h < 5 or h >= 22 else "early morning" if h < 8 else "morning" if h < 12 else "afternoon" if h < 17 else "evening"

HINT_COLORS = {"person": (0, 200, 255), "car": (255, 128, 0), "truck": (255, 0, 128), "bus": (255, 0, 255), "bicycle": (0, 255, 0), "motorcycle": (0, 255, 128)}

def draw_hints(frame, hints):
  """draw detector boxes labelled '<class> #<track id>' so the vision model can refer to and follow the same objects across frames"""
  import cv2
  if not hints: return frame
  out = frame.copy()
  h, w = out.shape[:2]
  th = max(2, w // 640)
  scale = max(0.5, w / 1600)
  for d in hints:
    x1, y1, x2, y2 = (int(d["box"][0] * w), int(d["box"][1] * h), int(d["box"][2] * w), int(d["box"][3] * h))
    color = HINT_COLORS.get(d["label"], (0, 255, 255))
    cv2.rectangle(out, (x1, y1), (x2, y2), color, th)
    text = f"{d['label']} #{d['id']}"
    (tw, tht), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, th // 2 + 1)
    ty = y1 - 4 if y1 - tht - 8 > 0 else y2 + tht + 4
    cv2.rectangle(out, (x1, ty - tht - 4), (x1 + tw + 4, ty + 4), color, -1)
    cv2.putText(out, text, (x1 + 2, ty), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), th // 2 + 1, cv2.LINE_AA)
  return out

def describe_hints(hints):
  # YOLO/OC-SORT tracks -> short text the vision model can use as grounding
  out = []
  for h in hints[:15]:
    x1, y1, x2, y2 = h["box"]
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    pos = ("top" if cy < 0.33 else "middle" if cy < 0.66 else "bottom") + "-" + ("left" if cx < 0.33 else "center" if cx < 0.66 else "right")
    out.append(f"{h['label']} #{h['id']} ({h['conf']:.0%}) at {pos}")
  return ", ".join(out)

class AISettings:
  def __init__(self, gs=None):
    g = lambda k, d: getattr(gs, k, d) if gs is not None else d
    self.mode = g("ai_mode", "off") if g("ai_mode", "off") in AI_MODES else "off"
    self.backend = g("ai_backend", "cloud") if g("ai_backend", "cloud") in AI_BACKENDS else "cloud"
    self.api_key = g("openrouter_key", None) or env_api_key()
    self.model = g("ai_model", None) or DEFAULT_MODEL
    self.embed_model = g("ai_embed_model", None) or DEFAULT_EMBED_MODEL
    self.prompt = g("ai_prompt", None) or DEFAULT_PROMPT
    self.motion_sensitivity = float(g("ai_motion_sensitivity", 50) or 50)
    self.motion_cooldown = max(float(g("ai_motion_cooldown", 2) or 2), 0.5)
    self.notify = bool(g("ai_notify", False))
    self.rerank = bool(g("ai_rerank", True))

class CamState:
  def __init__(self, sensitivity):
    self.motion = MotionDetector(sensitivity)
    self.last_analysis = float("-inf")
    self.last_motion_check = 0.0
    self.motion_active = False
    self.last_frame_id = None
    self.inflight = False
    self.pending = None
    self.last_summary = None
    self.last_notify = 0.0
    self.segment = []
    self.folder = None
    self.buffer = deque(maxlen=int(CONTEXT_WINDOW / CONTEXT_SAMPLE_INTERVAL) + 4) # (clock, small jpeg)
    self.last_buffer_clock = float("-inf")
    self.memory = deque(maxlen=3) # (time label, summary) of the latest observations
    self.entities = []            # entities still in view after the last observation
    self.scene = None             # (profile, updated)
    self.stats = {"analysed": 0, "dropped": 0, "errors": 0, "last_latency": None, "last_error": None, "last_time": None, "queued": 0}

class Job:
  def __init__(self, cam, frame, folder, t_offset, mode, motion, vod, clock=0.0, context=(), hints=None):
    self.cam, self.frame, self.folder, self.t_offset, self.mode, self.motion, self.vod = cam, frame, folder, t_offset, mode, motion, vod
    self.ts = time.time()
    self.jpeg = None
    self.clock = clock
    self.context = list(context) # [(clock, jpeg)] earlier frames, oldest first
    self.hints = hints or []
    self.ai_frame = None # frame with detector boxes drawn on it, sent to the model instead of the clean one
    self.ai_jpeg = None

class AIAnalyzer:
  """Server-side AI frame analysis with three levels:
       realtime - one frame every 5s, interval - one frame every 10s, motion - frames only while motion is detected.
     Every analysis is stored in a VideoIndex and becomes searchable through the RAGEngine."""
  def __init__(self, base_dir, run_on_main=None, get_qwen=lambda: None, notifier=None, workers=4):
    self.base_dir = Path(base_dir)
    self.base_dir.mkdir(parents=True, exist_ok=True)
    self.index = VideoIndex(self.base_dir / "ai_index.db")
    self.hash = HashEmbedder()
    self.notifier = notifier
    self.lock = threading.RLock()
    self.cams = {}
    self.pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="ai")
    self.client = None
    self.cloud = None
    self.local = LocalQwenBackend(get_qwen, run_on_main or (lambda fn, *a: fn(*a)))
    self.settings = AISettings()
    self.rag = RAGEngine(self.index, lambda: self.client, lambda: list(self.cams.keys()), self.frame_url, self.read_image)

  # ---------- config ----------
  def configure(self, gs):
    s = AISettings(gs)
    with self.lock:
      self.settings = s
      if s.api_key:
        if self.client is None or (self.client.api_key, self.client.model, self.client.embed_model) != (s.api_key, s.model, s.embed_model):
          self.client = OpenRouterClient(s.api_key, s.model, s.embed_model)
          self.cloud = CloudVisionBackend(self.client)
      else:
        self.client = self.cloud = None
      for st in self.cams.values(): st.motion.set_sensitivity(s.motion_sensitivity)

  def cloud_ready(self): return self.client is not None

  def _state(self, cam):
    with self.lock:
      if cam not in self.cams: self.cams[cam] = CamState(self.settings.motion_sensitivity)
      return self.cams[cam]

  def cam_mode(self, cam_settings=None):
    m = (cam_settings or {}).get("ai_mode")
    return m if m in AI_MODES else self.settings.mode

  # ---------- frame intake (called from the capture loop, must stay cheap) ----------
  def offer_frame(self, cam, frame, folder, t_offset, frame_id=None, vod=False, cam_settings=None, force=False, hints=None):
    """hints: optional detector tracks [{"label", "id", "conf", "box": (x1, y1, x2, y2) normalised 0-1}]"""
    mode = "manual" if force else self.cam_mode(cam_settings)
    if mode == "off" or frame is None: return False
    st = self._state(cam)
    if frame_id is not None and frame_id == st.last_frame_id and not force: return False
    st.last_frame_id = frame_id
    clock = t_offset if vod else time.time()
    if clock < st.last_analysis or clock < st.last_buffer_clock: # video restarted / clock went backwards
      st.last_analysis = st.last_buffer_clock = float("-inf")
      st.buffer.clear()
    if clock - st.last_buffer_clock >= CONTEXT_SAMPLE_INTERVAL:
      st.last_buffer_clock = clock
      st.buffer.append((clock, encode_jpeg(draw_hints(frame, hints), max_width=640, quality=70)))
    motion_score = None
    if mode in ("realtime", "interval"):
      due = clock - st.last_analysis >= AI_MODES[mode]
    elif mode == "motion":
      if vod or time.time() - st.last_motion_check >= MOTION_CHECK_INTERVAL:
        st.last_motion_check = time.time()
        st.motion_active, motion_score = st.motion.update(frame)
      due = st.motion_active and clock - st.last_analysis >= self.settings.motion_cooldown
    else:
      due = True
    if not due: return False
    prev, st.last_analysis = st.last_analysis, clock
    # earlier frames since the previous analysis (at most CONTEXT_WINDOW s back), evenly spaced, so the model sees the sequence
    older = [b for b in st.buffer if max(prev, clock - CONTEXT_WINDOW) <= b[0] < clock - 0.5]
    if len(older) > CONTEXT_FRAMES: older = [older[round(i * (len(older) - 1) / (CONTEXT_FRAMES - 1))] for i in range(CONTEXT_FRAMES)]
    job = Job(cam, frame.copy(), folder, t_offset, mode, motion_score if motion_score is not None else st.motion.last_score, vod,
              clock=clock, context=older, hints=hints)
    if hints: job.ai_frame = draw_hints(frame, hints)
    if vod:
      # recorded footage: keep every due frame, compress now so a long queue stays small in memory
      job.jpeg, job.frame = encode_jpeg(job.frame), None
      if job.ai_frame is not None: job.ai_jpeg, job.ai_frame = encode_jpeg(job.ai_frame), None
      with self.lock: st.stats["queued"] += 1
      self.pool.submit(self._run_job, job)
      return True
    with self.lock:
      if st.inflight:
        # live: never build a backlog, keep only the newest frame
        if st.pending is not None: st.stats["dropped"] += 1
        st.pending = job
        return True
      st.inflight = True
    self.pool.submit(self._run_job, job)
    return True

  # ---------- analysis ----------
  def _backend_chain(self):
    b = self.settings.backend
    chain = []
    if b in ("cloud", "cloud_fallback_local") and self.cloud: chain.append(self.cloud)
    if b == "local" or (b == "cloud_fallback_local" and self.local.available()): chain.append(self.local)
    return chain

  def _analyze(self, jpegs, context, labels):
    chain = self._backend_chain()
    if not chain: raise BackendError("no AI backend available (set an OpenRouter API key or enable local Qwen3VL)")
    err = None
    for be in chain:
      try: return be, be.analyze(jpegs, self.settings.prompt, context=context, labels=labels)
      except BackendError as e: err = e
    raise err

  def _scene(self, st, cam):
    if st.scene is None: st.scene = self.index.get_scene(cam)
    return st.scene

  def _build_context(self, st, job):
    """what a human operator would already know when looking at this moment"""
    lines = [f"Camera: {job.cam}"]
    if job.vod: lines.append(f"Source: recorded video, current position {job.t_offset:.0f}s")
    else:
      now = datetime.fromtimestamp(job.ts)
      lines.append(f"Local time: {now.strftime('%A %Y-%m-%d %H:%M:%S')} ({time_of_day(now.hour)})")
    profile, updated = self._scene(st, job.cam)
    if profile and time.time() - updated < SCENE_REFRESH: lines.append(f"Scene profile: {profile}")
    if job.mode == "motion": lines.append("This analysis was triggered by motion in the scene.")
    if st.memory:
      lines.append("Recent memory (oldest first):")
      lines += [f"- {t}: {s}" for t, s in st.memory]
    if st.entities:
      lines.append("Entities in view at the last observation: " + "; ".join(
        f"{e['id']} {e['type']}: {e['description']} ({e['action']}, {e['location']})" for e in st.entities))
    if job.hints:
      lines.append("Coloured boxes on the frames come from an automatic object detector and are labelled '<class> #<track id>'; the same "
                   "track id in different frames is the same object. Use them to follow objects and refer to them, but they can miss "
                   "objects or be wrong, so trust what you see. Currently tracked: " + describe_hints(job.hints))
    n = len(job.context) + 1
    labels = [f"Frame {i+1} of {n} ({job.clock - c:.0f}s before the latest frame, low resolution)" for i, (c, _) in enumerate(job.context)]
    labels.append(f"Frame {n} of {n} (latest frame, full resolution)" if n > 1 else "Latest frame")
    return "\n".join(lines), labels

  def _remember(self, st, job, a):
    d = a.get("details") or {}
    with self.lock:
      label = f"{job.t_offset:.0f}s" if job.vod else datetime.fromtimestamp(job.ts).strftime("%H:%M:%S")
      st.memory.append((label, d.get("narrative") or a["summary"]))
      st.entities = [e for e in d.get("entities", []) if e.get("status") != "left"][:10]
    profile, updated = self._scene(st, job.cam)
    if d.get("scene") and (not profile or time.time() - updated >= SCENE_REFRESH):
      self.index.set_scene(job.cam, d["scene"])
      st.scene = (d["scene"], time.time())

  def _embed(self, text):
    embs = {HASH_EMBED_MODEL: self.hash.embed([text])[0]}
    if self.client:
      try: embs[self.client.embed_model] = self.client.embed([text])[0]
      except BackendError as e: print("AI embedding failed:", e)
    return embs

  def frame_dir(self, cam, folder): return self.base_dir / "cameras" / cam / "ai_frames" / folder
  def frame_url(self, rel): return "/" + rel
  def read_image(self, rel): return (self.base_dir / "cameras" / rel).read_bytes()

  def _run_job(self, job):
    st = self._state(job.cam)
    t0 = time.time()
    try:
      if job.jpeg is None: job.jpeg, job.frame = encode_jpeg(job.frame), None
      if job.ai_jpeg is None and job.ai_frame is not None: job.ai_jpeg, job.ai_frame = encode_jpeg(job.ai_frame), None
      d = self.frame_dir(job.cam, job.folder)
      d.mkdir(parents=True, exist_ok=True)
      img = d / f"{job.t_offset:.1f}.jpg"
      img.write_bytes(job.jpeg)
      context, labels = self._build_context(st, job)
      backend, a = self._analyze([j for _, j in job.context] + [job.ai_jpeg or job.jpeg], context, labels)
      if not a["summary"]: raise BackendError("empty analysis")
      self._remember(st, job, a)
      rec = {"kind": "frame", "cam": job.cam, "folder": job.folder, "ts": job.ts, "t_start": job.t_offset, "t_end": job.t_offset,
             "image": str(img.relative_to(self.base_dir / "cameras")), "mode": job.mode, "backend": backend.name,
             "model": self.client.model if backend.name == "cloud" else "qwen3vl", "motion": job.motion, **a}
      rec["id"] = self.index.add(rec, self._embed(doc_text(rec)))
      with self.lock:
        st.last_summary = a["summary"]
        st.stats["analysed"] += 1
        st.stats["last_latency"] = round(time.time() - t0, 2)
        st.stats["last_time"] = job.ts
        st.stats["last_summary"] = a["summary"]
      self._add_to_segment(st, rec)
      if a["alert"] and self.settings.notify and self.notifier and time.time() - st.last_notify > NOTIFY_COOLDOWN:
        st.last_notify = time.time()
        body = a["summary"] + (f" {a['details']['assessment']}" if a.get("details", {}).get("assessment") else "")
        threading.Thread(target=self.notifier, args=(f"AI Alert ({job.cam})", body), daemon=True).start()
    except Exception as e:
      with self.lock:
        st.stats["errors"] += 1
        st.stats["last_error"] = str(e)[:300]
      if not isinstance(e, BackendError): traceback.print_exc()
      else: print(f"AI analysis failed for {job.cam}: {e}")
    finally:
      if job.vod:
        with self.lock: st.stats["queued"] -= 1
      else:
        with self.lock:
          nxt, st.pending = st.pending, None
          st.inflight = nxt is not None
        if nxt is not None: self.pool.submit(self._run_job, nxt)

  # ---------- hierarchical segment summaries ----------
  def _add_to_segment(self, st, rec):
    flushes = []
    with self.lock:
      if st.segment and (st.segment[0]["folder"] != rec["folder"] or rec["t_start"] < st.segment[-1]["t_start"]):
        flushes.append(st.segment) # new day / video restarted
        st.segment = []
      st.segment.append(rec)
      if rec["t_start"] - st.segment[0]["t_start"] >= SEGMENT_SECONDS or len(st.segment) >= SEGMENT_MAX_FRAMES:
        flushes.append(st.segment)
        st.segment = []
    for seg in flushes: # already on a worker thread, so summarise inline
      if len(seg) >= 2: self._summarise_segment(seg)

  def flush_segments(self):
    with self.lock:
      todo = [st.segment for st in self.cams.values() if len(st.segment) >= 2]
      for st in self.cams.values(): st.segment = []
    for seg in todo: self._summarise_segment(seg)

  def _summarise_segment(self, recs):
    cam, folder = recs[0]["cam"], recs[0]["folder"]
    when = (lambda r: f"video t={r['t_start']:.0f}s") if folder == "video" else (lambda r: f"{fmt_ts(r['ts'])} (t={r['t_start']:.0f}s)")
    lines = "\n".join(f"- {when(r)}: {(r.get('details') or {}).get('narrative') or r['summary']}" for r in recs)
    summary, tags, risk = None, [], max((r["risk"] for r in recs), key=["none", "low", "medium", "high"].index)
    details = {}
    if self.client:
      try:
        raw = self.client.chat([{"role": "user", "content": SEGMENT_PROMPT.format(cam=cam, start=when(recs[0]), end=when(recs[-1]), lines=lines)}],
                               max_tokens=2500, temperature=0.2, json_mode=True, reasoning="medium")
        p = parse_json(raw) or {}
        summary, tags = p.get("summary"), [str(t).lower() for t in p.get("tags", []) if t]
        details = {"narrative": str(p.get("narrative") or ""), "events": [str(e) for e in p.get("events", []) if e][:30]}
        if p.get("risk") in ("none", "low", "medium", "high"): risk = p["risk"]
      except BackendError as e: print("AI segment summary failed:", e)
    if not summary:
      summary = " ".join(dict.fromkeys(r["summary"] for r in recs))[:1000]
    if not tags: tags = list(dict.fromkeys(t for r in recs for t in r["tags"]))[:30]
    rec = {"kind": "segment", "cam": cam, "folder": folder, "ts": recs[0]["ts"], "t_start": recs[0]["t_start"], "t_end": recs[-1]["t_start"],
           "image": None, "mode": recs[0]["mode"], "backend": "cloud" if self.client else "local", "model": self.client.model if self.client else None,
           "summary": summary, "objects": list(dict.fromkeys(o for r in recs for o in r["objects"]))[:40],
           "activities": list(dict.fromkeys(o for r in recs for o in r["activities"]))[:40], "tags": tags,
           "people": max(r["people"] for r in recs), "vehicles": max(r["vehicles"] for r in recs), "risk": risk,
           "alert": any(r["alert"] for r in recs), "details": details}
    self.index.add(rec, self._embed(doc_text(rec) + " " + " ".join(details.get("events", []))))

  # ---------- event summaries for notifications (replaces qwen-only path) ----------
  def summarize_event(self, frames_bgr, prompt):
    jpegs = [encode_jpeg(f, max_width=960) for f in frames_bgr]
    err = None
    for be in self._backend_chain():
      try: return be.describe(jpegs, prompt)
      except BackendError as e: err = e
    raise err or BackendError("no AI backend available")

  # ---------- maintenance / status ----------
  def forget(self, cam, folder=None):
    n = self.index.delete(cam, folder)
    with self.lock:
      if folder is None: self.cams.pop(cam, None)
      elif cam in self.cams:
        st = self.cams[cam]
        st.segment, st.last_analysis, st.last_summary = [], float("-inf"), None
    return n

  def trigger(self, cam):
    with self.lock: self._state(cam).last_analysis = float("-inf")

  def status(self):
    with self.lock:
      cams = {c: {**st.stats, "inflight": st.inflight, "motion_active": st.motion_active, "motion_score": round(st.motion.last_score, 4)}
              for c, st in self.cams.items()}
      s = self.settings
      return {"mode": s.mode, "modes": {k: v for k, v in AI_MODES.items()}, "backend": s.backend, "model": s.model,
              "embed_model": s.embed_model, "cloud_ready": self.client is not None, "local_ready": self.local.available(),
              "motion_sensitivity": s.motion_sensitivity, "motion_cooldown": s.motion_cooldown,
              "cloud_stats": dict(self.client.stats) if self.client else None, "cameras": cams, "index": self.index.stats()}
