import base64, json, re, time, threading, urllib.request, urllib.error
import numpy as np
from ai.config import DEFAULT_MODEL, DEFAULT_EMBED_MODEL

OPENROUTER_URL = "https://openrouter.ai/api/v1"

OPERATOR_SYSTEM = """You are an experienced security-camera operator watching a camera feed. Interpret the footage the way an attentive human would:
understand the setting, follow each person/vehicle/animal across the frames, work out what they are doing and why, notice what changed,
and judge whether it is normal for this place and time of day. Frames are given in time order; use the differences between them to infer
movement and sequence of actions. Be factual: describe appearance (clothing, colours, vehicle type/colour) but never guess identities,
and say "unclear" rather than invent details hidden by distance, blur or darkness."""

FRAME_SCHEMA = """Respond with ONLY a JSON object, no markdown, with these keys:
{"summary": "1-2 sentence headline an operator would write in the log",
 "narrative": "3-6 sentences describing what happens across the frames, in order: who/what is where, where they move, what they do, any interactions",
 "scene": "{scene_hint}",
 "setting": {"location_type": "e.g. driveway, front porch, shop street", "lighting": "daylight|dusk|night-artificial|night-dark", "weather": "clear|rain|snow|fog|unclear"},
 "entities": [{"id": "short id like P1, V1 (reuse ids from the recent memory for the same entity)", "type": "person|vehicle|animal|object|group",
               "description": "appearance", "action": "what it is doing", "location": "where, relative to landmarks in the scene",
               "movement": "direction and pace, or stationary", "status": "new|still present|leaving|left"}],
 "interactions": ["entities interacting with each other or with the property, e.g. 'P1 tries the car door handle of V1'"],
 "changes": "what changed compared with the recent memory (arrivals, departures, objects moved/left/taken), or 'no change'",
 "people": <integer>, "vehicles": <integer>,
 "objects": ["short noun phrases"], "activities": ["short verb phrases"],
 "tags": ["single lowercase search keywords: object types, colours, actions, place, lighting, weather"],
 "assessment": "is this normal for this place and time? one or two sentences of reasoning",
 "risk": "none|low|medium|high",
 "alert": <true only if the owner should be notified now: break-in attempts, trespassing at night, tampering, fire, a fall/injury, aggression>,
 "confidence": "low|medium|high"}
List at most 10 entities, the most relevant first; describe a crowd as one "group" entity instead of listing every person."""

def encode_jpeg(frame_bgr, max_width=1280, quality=80):
  import cv2
  h, w = frame_bgr.shape[:2]
  if w > max_width: frame_bgr = cv2.resize(frame_bgr, (max_width, int(h * max_width / w)), interpolation=cv2.INTER_AREA)
  ok, buf = cv2.imencode(".jpg", frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
  if not ok: raise ValueError("jpeg encode failed")
  return buf.tobytes()

def parse_json(text):
  # models sometimes wrap json in ``` fences or add prose around it
  if text is None: return None
  text = text.strip()
  text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
  try: return json.loads(text)
  except Exception: pass
  m = re.search(r"\{.*\}", text, re.S)
  if m:
    try: return json.loads(m.group(0))
    except Exception: return None
  return None

def _as_list(v): return [str(x).strip() for x in v if str(x).strip()] if isinstance(v, list) else ([str(v)] if v else [])

def _as_int(v):
  try: return int(v)
  except Exception: return 0

def _clean_entity(e):
  if not isinstance(e, dict): return None
  out = {k: str(e.get(k) or "").strip()[:200] for k in ("id", "type", "description", "action", "location", "movement", "status")}
  return out if out["description"] or out["action"] else None

def normalize_analysis(raw_text):
  data = parse_json(raw_text)
  if not isinstance(data, dict):
    # a cut-off or non-JSON reply must never be stored as the summary
    text = (raw_text or "").strip()
    data = {"summary": "" if text.startswith("{") else text}
  risk = str(data.get("risk", "none")).lower()
  alert = data.get("alert")
  alert = alert if isinstance(alert, bool) else str(alert).lower() in ("true", "1", "yes")
  setting = data.get("setting") if isinstance(data.get("setting"), dict) else {}
  entities = data.get("entities") if isinstance(data.get("entities"), list) else []
  return {
    "summary": str(data.get("summary") or "").strip(),
    "objects": _as_list(data.get("objects")),
    "activities": _as_list(data.get("activities")),
    "people": _as_int(data.get("people")),
    "vehicles": _as_int(data.get("vehicles")),
    "tags": [t.lower() for t in _as_list(data.get("tags"))],
    "risk": risk if risk in ("none", "low", "medium", "high") else "none",
    "alert": alert,
    "details": {
      "narrative": str(data.get("narrative") or "").strip(),
      "scene": str(data.get("scene") or "").strip(),
      "setting": {k: str(setting.get(k) or "") for k in ("location_type", "lighting", "weather")},
      "entities": [e for e in map(_clean_entity, entities) if e][:15],
      "interactions": _as_list(data.get("interactions"))[:10],
      "changes": str(data.get("changes") or "").strip(),
      "assessment": str(data.get("assessment") or "").strip(),
      "confidence": str(data.get("confidence") or "").lower(),
    },
  }

class BackendError(Exception): pass

class OpenRouterClient:
  def __init__(self, api_key, model=DEFAULT_MODEL, embed_model=DEFAULT_EMBED_MODEL, timeout=90, retries=2, embed_dim=512):
    self.api_key, self.model, self.embed_model = api_key, model, embed_model
    self.timeout, self.retries, self.embed_dim = timeout, retries, embed_dim
    self.stats = {"requests": 0, "errors": 0, "prompt_tokens": 0, "completion_tokens": 0, "last_error": None}
    self._lock = threading.Lock()

  def _post(self, path, payload):
    body = json.dumps(payload).encode()
    headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json",
               "HTTP-Referer": "https://clearcam.org", "X-Title": "ArgusAI Camera"}
    last_err = None
    for attempt in range(self.retries + 1):
      req = urllib.request.Request(f"{OPENROUTER_URL}{path}", data=body, headers=headers, method="POST")
      try:
        with self._lock: self.stats["requests"] += 1
        with urllib.request.urlopen(req, timeout=self.timeout) as r: data = json.loads(r.read().decode())
        if "error" in data: raise BackendError(str(data["error"]))
        usage = data.get("usage") or {}
        with self._lock:
          self.stats["prompt_tokens"] += usage.get("prompt_tokens", 0) or 0
          self.stats["completion_tokens"] += usage.get("completion_tokens", 0) or 0
        return data
      except urllib.error.HTTPError as e:
        detail = e.read().decode(errors="ignore")[:300]
        last_err = BackendError(f"HTTP {e.code}: {detail}")
        if e.code in (400, 401, 402, 403, 404): break # retrying won't help
      except Exception as e:
        last_err = e if isinstance(e, BackendError) else BackendError(str(e))
      time.sleep(min(2 ** attempt, 8))
    with self._lock:
      self.stats["errors"] += 1
      self.stats["last_error"] = str(last_err)
    raise last_err

  def chat(self, messages, max_tokens=1500, temperature=0.2, json_mode=False, reasoning="low"):
    # on reasoning models max_tokens also pays for hidden reasoning, so budgets must leave room for both;
    # a cut-off answer is retried once with double the budget
    for budget in (max_tokens, max_tokens * 2):
      payload = {"model": self.model, "messages": messages, "max_tokens": budget, "temperature": temperature}
      if json_mode: payload["response_format"] = {"type": "json_object"}
      if reasoning: payload["reasoning"] = {"effort": reasoning}
      data = self._post("/chat/completions", payload)
      try:
        choice = data["choices"][0]
        content = choice["message"].get("content") or ""
      except (KeyError, IndexError): raise BackendError(f"unexpected response: {str(data)[:200]}")
      if choice.get("finish_reason") != "length": return content
    raise BackendError(f"response truncated at {max_tokens * 2} tokens")

  def vision(self, prompt, jpegs, max_tokens=3000, json_mode=True, system=None, labels=None, reasoning="low"):
    content = [{"type": "text", "text": prompt}]
    for i, jpg in enumerate(jpegs):
      if labels: content.append({"type": "text", "text": labels[i]})
      content.append({"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(jpg).decode(), "detail": "high"}})
    messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": content}]
    return self.chat(messages, max_tokens=max_tokens, json_mode=json_mode, reasoning=reasoning)

  def embed(self, texts):
    data = self._post("/embeddings", {"model": self.embed_model, "input": texts})
    vecs = [np.asarray(d["embedding"], dtype=np.float32) for d in sorted(data["data"], key=lambda d: d.get("index", 0))]
    # text-embedding-3 vectors are matryoshka, so truncating + renormalising keeps them useful and the index small
    out = []
    for v in vecs:
      v = v[:self.embed_dim] if self.embed_dim else v
      out.append(v / (np.linalg.norm(v) + 1e-8))
    return out

class CloudVisionBackend:
  name = "cloud"
  def __init__(self, client: OpenRouterClient): self.client = client

  def analyze(self, jpegs, prompt, context=None, labels=None):
    """context: text block with camera, time, scene profile, recent memory and detector hints"""
    scene_hint = ("empty string (the scene profile is already known)" if context and "Scene profile:" in context
                  else "2-3 sentences describing the permanent setting: place type, layout, fixed landmarks, entrances, parked/static objects")
    full = prompt + ("\n\n" + context if context else "") + "\n\n" + FRAME_SCHEMA.replace("{scene_hint}", scene_hint)
    return normalize_analysis(self.client.vision(full, jpegs, system=OPERATOR_SYSTEM, labels=labels))

  def describe(self, jpegs, prompt):
    labels = [f"Frame {i+1} of {len(jpegs)}" for i in range(len(jpegs))] if len(jpegs) > 1 else None
    return self.client.vision(prompt, jpegs, max_tokens=1500, json_mode=False, system=OPERATOR_SYSTEM, labels=labels).strip()

class LocalQwenBackend:
  # Qwen3VL runs through tinygrad, which must execute on the main thread, so calls go through run_on_main
  name = "local"
  def __init__(self, get_qwen, run_on_main):
    self.get_qwen, self.run_on_main = get_qwen, run_on_main
    self._lock = threading.Lock()

  def available(self): return self.get_qwen() is not None

  def _generate(self, jpegs, prompt):
    import cv2
    qwen = self.get_qwen()
    if qwen is None: raise BackendError("local Qwen3VL model not loaded (enable use_qwen)")
    frames = [cv2.cvtColor(cv2.imdecode(np.frombuffer(j, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB) for j in jpegs]
    frames = [cv2.resize(f, (qwen.res[1], qwen.res[0])) for f in frames]
    for i, f in enumerate(frames[:-1]): qwen.generate(image=f, reset=(i == 0))
    return qwen.generate(prompt=prompt, image=frames[-1], reset=(len(frames) == 1))

  def _run(self, jpegs, prompt):
    with self._lock: return self.run_on_main(self._generate, jpegs, prompt)

  def analyze(self, jpegs, prompt, context=None, labels=None):
    # the 2B/4B local model has a 2000 token context: one frame and a short request is all that fits
    text = self._run(jpegs[-1:], "Describe this CCTV frame in one or two sentences, listing people, vehicles and what they are doing.")
    out = normalize_analysis(text)
    if not out["tags"]: out["tags"] = sorted({w for w in re.findall(r"[a-z]{3,}", out["summary"].lower())} - STOPWORDS)[:20]
    return out

  def describe(self, jpegs, prompt): return (self._run(jpegs, prompt) or "").strip()

STOPWORDS = set("the and with this that there are has have from into onto for its it's was were been being image frame camera cctv shows showing visible scene".split())
