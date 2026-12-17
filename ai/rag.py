import base64, re, time
from datetime import datetime, timedelta
from ai.backends import parse_json, BackendError
from ai.index import HashEmbedder, HASH_EMBED_MODEL

RRF_K = 60
MOMENT_GAP = 30 # seconds: hits from the same camera closer than this are merged into one "moment"

def fmt_ts(ts): return datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S")

def _day_bounds(day):
  start = datetime.combine(day, datetime.min.time())
  return start.timestamp(), (start + timedelta(days=1)).timestamp() - 1

def heuristic_plan(query, cams, now=None):
  """offline query understanding: camera names and relative time phrases -> filters"""
  now = now or datetime.now()
  q = query.lower()
  plan = {"search_text": query, "keywords": [], "hyde": None, "cam": None, "ts_from": None, "ts_to": None}
  for c in sorted(cams, key=len, reverse=True):
    if c.lower() in q:
      plan["cam"] = c
      q = q.replace(c.lower(), " ")
      break
  today = now.date()
  day = None
  if "yesterday" in q or "last night" in q: day = today - timedelta(days=1)
  elif "today" in q or "this morning" in q or "this afternoon" in q or "this evening" in q or "tonight" in q: day = today
  if day is not None: plan["ts_from"], plan["ts_to"] = _day_bounds(day)
  parts = {"morning": (5, 12), "afternoon": (12, 17), "evening": (17, 22), "night": (21, 30)}
  for word, (h0, h1) in parts.items():
    if word in q and day is not None:
      base = datetime.combine(day, datetime.min.time())
      plan["ts_from"], plan["ts_to"] = (base + timedelta(hours=h0)).timestamp(), (base + timedelta(hours=h1)).timestamp()
      break
  m = re.search(r"(?:last|past)\s+(\d+)?\s*(minute|min|hour|hr|day)s?", q)
  if m:
    n = int(m.group(1) or 1)
    unit = {"minute": 60, "min": 60, "hour": 3600, "hr": 3600, "day": 86400}[m.group(2)]
    plan["ts_from"], plan["ts_to"] = now.timestamp() - n * unit, now.timestamp()
  return plan

PLAN_PROMPT = """You turn a natural-language search over home security camera footage into a retrieval plan.
Current local time: {now}. Cameras: {cams}.
Query: "{query}"
Return ONLY JSON:
{{"search_text": "the query rewritten as a plain visual description, without time or camera words",
 "keywords": ["5-12 lowercase keywords and synonyms, e.g. car -> car, vehicle, sedan"],
 "hyde": "one sentence describing what a CCTV frame matching this query would look like",
 "cam": "exact camera name if the query names one, else null",
 "time_from": "YYYY-MM-DD HH:MM:SS local time if the query implies a time range, else null",
 "time_to": "YYYY-MM-DD HH:MM:SS or null"}}"""

RERANK_PROMPT = """Rate how well each security camera observation matches the search query, from 0 (unrelated) to 10 (exact match).
Query: "{query}"
Observations:
{items}
Return ONLY JSON: {{"scores": {{"<id>": <score>, ...}}}}"""

ANSWER_SYSTEM = """You answer questions about a user's security camera footage. Use ONLY the numbered observations (and attached frames) provided.
Cite the observations you used like [1], [2]. Give times and camera names. If the observations don't contain the answer, say so plainly. Be concise."""

class RAGEngine:
  def __init__(self, index, get_client, get_cams, frame_url, read_image=None):
    self.index = index
    self.get_client = get_client # -> OpenRouterClient | None
    self.get_cams = get_cams
    self.frame_url = frame_url   # image rel path -> url
    self.read_image = read_image # image rel path -> jpeg bytes
    self.hash = HashEmbedder()

  # ---------- query understanding ----------
  def plan(self, query, use_llm=True):
    cams = list(self.get_cams())
    plan = heuristic_plan(query, cams)
    client = self.get_client()
    if not (use_llm and client): return plan
    try:
      raw = client.chat([{"role": "user", "content": PLAN_PROMPT.format(now=datetime.now().strftime("%Y-%m-%d %H:%M:%S (%A)"), cams=cams, query=query)}],
                        max_tokens=1500, temperature=0, json_mode=True)
      p = parse_json(raw) or {}
    except BackendError as e:
      print("AI query planning failed:", e)
      return plan
    if p.get("search_text"): plan["search_text"] = str(p["search_text"])
    if isinstance(p.get("keywords"), list): plan["keywords"] = [str(k).lower() for k in p["keywords"]][:15]
    if p.get("hyde"): plan["hyde"] = str(p["hyde"])
    if p.get("cam") in cams: plan["cam"] = p["cam"]
    for key, out in (("time_from", "ts_from"), ("time_to", "ts_to")):
      try:
        if p.get(key): plan[out] = datetime.strptime(str(p[key])[:19], "%Y-%m-%d %H:%M:%S").timestamp()
      except ValueError: pass
    return plan

  # ---------- retrieval ----------
  def _embed_query(self, model, texts):
    if model == HASH_EMBED_MODEL: return self.hash.embed(texts)
    client = self.get_client()
    if client and client.embed_model == model:
      try: return client.embed(texts)
      except BackendError as e: print("AI query embedding failed:", e)
    return []

  def retrieve(self, plan, filters, limit=100):
    lists = []
    kw_text = " ".join([plan["search_text"]] + plan.get("keywords", []))
    lists.append(self.index.keyword_search(kw_text, limit=limit, **filters))
    texts = [plan["search_text"]] + ([plan["hyde"]] if plan.get("hyde") else [])
    for model in self.index.embed_models():
      for qv in self._embed_query(model, texts):
        lists.append(self.index.vector_search(model, qv, limit=limit, **filters))
    # reciprocal rank fusion of keyword (BM25) and dense rankings
    fused = {}
    for ranked in lists:
      for rank, (oid, _) in enumerate(ranked):
        fused[oid] = fused.get(oid, 0.0) + 1.0 / (RRF_K + rank + 1)
    return sorted(fused.items(), key=lambda x: -x[1])

  def rerank(self, query, recs, top=25):
    client = self.get_client()
    if not client or not recs: return {}
    items = "\n".join(f"[{r['id']}] {r['cam']} {fmt_ts(r['ts'])}: {r['summary']} {(r.get('details') or {}).get('narrative', '')[:400]} "
                      f"(tags: {', '.join(r['tags'][:10])})" for r in recs[:top])
    try:
      raw = client.chat([{"role": "user", "content": RERANK_PROMPT.format(query=query, items=items)}], max_tokens=2000, temperature=0, json_mode=True)
      scores = (parse_json(raw) or {}).get("scores", {})
      return {int(k): float(v) for k, v in scores.items() if str(k).isdigit()}
    except (BackendError, ValueError, AttributeError) as e:
      print("AI rerank failed:", e)
      return {}

  def _thumb_for_segment(self, rec):
    frames = self.index.timeline(cam=rec["cam"], folder=rec["folder"], kind="frame", limit=500)
    inside = [f for f in frames if rec["t_start"] <= f["t_start"] <= rec["t_end"] and f["image"]]
    return inside[len(inside)//2]["image"] if inside else None

  def to_moments(self, scored):
    moments = []
    for rec, score in scored:
      for m in moments:
        if m["cam_name"] == rec["cam"] and m["folder"] == rec["folder"] and \
           rec["t_start"] <= m["t_end"] + MOMENT_GAP and rec["t_end"] >= m["timestamp"] - MOMENT_GAP:
          m["timestamp"], m["t_end"] = min(m["timestamp"], rec["t_start"]), max(m["t_end"], rec["t_end"])
          m["observations"] += 1
          for t in rec["tags"]:
            if t not in m["tags"]: m["tags"].append(t)
          if not m["url"] and rec["image"]: m["url"] = self.frame_url(rec["image"])
          break
      else:
        image = rec["image"] or (self._thumb_for_segment(rec) if rec["kind"] == "segment" else None)
        moments.append({"id": rec["id"], "kind": rec["kind"], "cam_name": rec["cam"], "folder": rec["folder"],
                        "timestamp": rec["t_start"], "t_end": rec["t_end"], "time": fmt_ts(rec["ts"]), "score": round(score, 4),
                        "summary": rec["summary"], "tags": list(rec["tags"]), "risk": rec["risk"], "alert": rec["alert"],
                        "narrative": (rec.get("details") or {}).get("narrative", ""), "assessment": (rec.get("details") or {}).get("assessment", ""),
                        "events": (rec.get("details") or {}).get("events", []),
                        "url": self.frame_url(image) if image else None, "image": image, "observations": 1})
    for m in moments: m["timestamp"] = max(int(m["timestamp"]), 0)
    return moments

  def search(self, query, cam=None, folder=None, ts_from=None, ts_to=None, top_k=20, use_llm=True, rerank=True):
    t0 = time.time()
    plan = self.plan(query, use_llm=use_llm)
    filters = {"cam": cam or plan["cam"], "folder": folder,
               "ts_from": ts_from if ts_from is not None else plan["ts_from"],
               "ts_to": ts_to if ts_to is not None else plan["ts_to"]}
    fused = self.retrieve(plan, filters)
    if not fused and (plan["ts_from"] or plan["cam"]) and not (cam or ts_from or ts_to):
      # the inferred filters may have been too strict, fall back to an unfiltered search
      filters = {"cam": cam, "folder": folder, "ts_from": None, "ts_to": None}
      fused = self.retrieve(plan, filters)
    fused = fused[:60]
    recs = self.index.get([oid for oid, _ in fused])
    ordered = [(recs[oid], s) for oid, s in fused if oid in recs]
    if ordered:
      top_rrf = ordered[0][1]
      ordered = [(r, s / top_rrf) for r, s in ordered] # normalise to 0..1
    if rerank and use_llm and ordered:
      rr = self.rerank(plan["search_text"], [r for r, _ in ordered])
      if rr:
        ordered = [(r, 0.75 * (rr.get(r["id"], 0) / 10) + 0.25 * s) for r, s in ordered]
        ordered = [(r, s) for r, s in ordered if rr.get(r["id"], 0) >= 2 or r["id"] not in rr]
        ordered.sort(key=lambda x: -x[1])
    moments = self.to_moments(ordered)[:top_k]
    return {"results": moments, "plan": {**plan, "filters": filters}, "took": round(time.time() - t0, 2)}

  # ---------- generation ----------
  def ask(self, question, cam=None, folder=None, ts_from=None, ts_to=None, top_k=8, with_images=True):
    res = self.search(question, cam=cam, folder=folder, ts_from=ts_from, ts_to=ts_to, top_k=top_k)
    moments = res["results"]
    client = self.get_client()
    if not moments:
      return {"answer": "I couldn't find any analysed footage matching that question.", "sources": [], "plan": res["plan"]}
    context = "\n".join(f"[{i+1}] camera={m['cam_name']} time={m['time']} (video {m['folder']} at {m['timestamp']}s-{int(m['t_end'])}s, "
                        f"{m['kind']}, {m['observations']} observation(s)): {m['summary']} {m['narrative']} "
                        + (f"Events: {'; '.join(m['events'])}. " if m['events'] else "") + (f"Assessment: {m['assessment']}" if m['assessment'] else "")
                        for i, m in enumerate(moments))
    if not client:
      lines = [f"[{i+1}] {m['time']} on {m['cam_name']}: {m['summary']}" for i, m in enumerate(moments[:3])]
      return {"answer": "Cloud AI is not configured, so here are the most relevant observations:\n" + "\n".join(lines),
              "sources": moments, "plan": res["plan"]}
    content = [{"type": "text", "text": f"Observations:\n{context}\n\nQuestion: {question}"}]
    if with_images and self.read_image:
      for i, m in enumerate(moments[:3]):
        if not m.get("image"): continue
        try: jpg = self.read_image(m["image"])
        except OSError: continue
        content.append({"type": "text", "text": f"Frame for observation [{i+1}]:"})
        content.append({"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(jpg).decode()}})
    try:
      answer = client.chat([{"role": "system", "content": ANSWER_SYSTEM}, {"role": "user", "content": content}], max_tokens=2500, temperature=0.2, reasoning="medium")
    except BackendError as e:
      answer = f"AI answer failed ({e}). Most relevant: {moments[0]['time']} on {moments[0]['cam_name']}: {moments[0]['summary']}"
    return {"answer": answer.strip(), "sources": moments, "plan": res["plan"]}
