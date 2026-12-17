import json, re, sqlite3, threading, time, zlib
import numpy as np

HASH_EMBED_MODEL = "local-hash-v1"

class HashEmbedder:
  """Dependency-free fallback embedder: feature-hashed word unigrams/bigrams + char trigrams.
  Much weaker than a neural embedder but gives fuzzy matching when no cloud model is available."""
  name = HASH_EMBED_MODEL
  def __init__(self, dim=512): self.dim = dim

  def embed(self, texts):
    out = []
    for t in texts:
      v = np.zeros(self.dim, np.float32)
      words = re.findall(r"[a-z0-9]+", t.lower())
      feats = words + [a + "_" + b for a, b in zip(words, words[1:])]
      feats += [w[i:i+3] for w in words if len(w) > 3 for i in range(len(w) - 2)]
      for f in feats:
        h = zlib.crc32(f.encode())
        v[h % self.dim] += 1.0 if (h >> 31) & 1 else -1.0
      out.append(v / (np.linalg.norm(v) + 1e-8))
    return out

def fts_query(text):
  # turn free text into a safe FTS5 OR query with prefix matching
  words = [w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) > 1]
  return " OR ".join(f'"{w}"*' for w in dict.fromkeys(words))

def doc_text(rec):
  d = rec.get("details") or {}
  ents = " ".join(f"{e.get('description', '')} {e.get('action', '')}" for e in d.get("entities", []))
  return " ".join([rec.get("summary", ""), d.get("narrative", ""), d.get("changes", ""), " ".join(d.get("interactions", [])), ents,
                   " ".join(rec.get("objects", [])), " ".join(rec.get("activities", [])), " ".join(rec.get("tags", []))])

class VideoIndex:
  """Searchable store of AI observations. Two granularities:
     kind='frame'   - one analysed frame
     kind='segment' - an LLM summary of several minutes of frame observations (hierarchical RAG)"""
  def __init__(self, path):
    self.path = str(path)
    self.lock = threading.RLock()
    self.conn = sqlite3.connect(self.path, check_same_thread=False, timeout=60, isolation_level=None)
    self.conn.execute("PRAGMA journal_mode=WAL")
    self.conn.executescript("""
      CREATE TABLE IF NOT EXISTS observations (
        id INTEGER PRIMARY KEY AUTOINCREMENT, kind TEXT, cam TEXT, folder TEXT, ts REAL, t_start REAL, t_end REAL,
        image TEXT, mode TEXT, backend TEXT, model TEXT, summary TEXT, objects TEXT, activities TEXT, tags TEXT,
        people INTEGER, vehicles INTEGER, risk TEXT, alert INTEGER, motion REAL);
      CREATE INDEX IF NOT EXISTS obs_cam_folder ON observations(cam, folder, t_start);
      CREATE INDEX IF NOT EXISTS obs_ts ON observations(ts);
      CREATE VIRTUAL TABLE IF NOT EXISTS obs_fts USING fts5(body, tokenize='porter unicode61');
      CREATE TABLE IF NOT EXISTS embeddings (obs_id INTEGER, model TEXT, vec BLOB, PRIMARY KEY (obs_id, model));
      CREATE TABLE IF NOT EXISTS scenes (cam TEXT PRIMARY KEY, profile TEXT, updated REAL);
    """)
    cols = {r[1] for r in self.conn.execute("PRAGMA table_info(observations)").fetchall()}
    if "details" not in cols: self.conn.execute("ALTER TABLE observations ADD COLUMN details TEXT") # databases from before scene understanding
    self._emb_cache = {} # model -> (ids array, matrix)

  def add(self, rec, embeddings=None):
    """rec: dict with kind, cam, folder, ts, t_start, t_end, image, mode, backend, model + analysis fields.
       embeddings: {model_name: np.ndarray}"""
    with self.lock:
      cur = self.conn.execute(
        """INSERT INTO observations (kind, cam, folder, ts, t_start, t_end, image, mode, backend, model, summary, objects,
           activities, tags, people, vehicles, risk, alert, motion, details) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (rec.get("kind", "frame"), rec["cam"], rec["folder"], rec.get("ts", time.time()), rec.get("t_start", 0), rec.get("t_end", rec.get("t_start", 0)),
         rec.get("image"), rec.get("mode"), rec.get("backend"), rec.get("model"), rec.get("summary", ""), json.dumps(rec.get("objects", [])),
         json.dumps(rec.get("activities", [])), json.dumps(rec.get("tags", [])), rec.get("people", 0), rec.get("vehicles", 0),
         rec.get("risk", "none"), int(bool(rec.get("alert"))), rec.get("motion"), json.dumps(rec.get("details") or {})))
      oid = cur.lastrowid
      self.conn.execute("INSERT INTO obs_fts (rowid, body) VALUES (?, ?)", (oid, doc_text(rec) + f" {rec['cam']}"))
      for model, vec in (embeddings or {}).items():
        self.conn.execute("INSERT OR REPLACE INTO embeddings VALUES (?,?,?)", (oid, model, np.asarray(vec, np.float32).tobytes()))
        self._emb_cache.pop(model, None)
      return oid

  def _row(self, r):
    keys = ["id", "kind", "cam", "folder", "ts", "t_start", "t_end", "image", "mode", "backend", "model", "summary", "objects",
            "activities", "tags", "people", "vehicles", "risk", "alert", "motion", "details"]
    d = dict(zip(keys, r))
    for k in ("objects", "activities", "tags"): d[k] = json.loads(d[k] or "[]")
    d["details"] = json.loads(d["details"] or "{}")
    d["alert"] = bool(d["alert"])
    return d

  def _filters(self, cam=None, folder=None, ts_from=None, ts_to=None, kind=None, alias=""):
    p = f"{alias}." if alias else ""
    where, args = [], []
    if cam: where.append(f"{p}cam=?"); args.append(cam)
    if folder: where.append(f"{p}folder=?"); args.append(folder)
    if ts_from is not None: where.append(f"{p}ts>=?"); args.append(ts_from)
    if ts_to is not None: where.append(f"{p}ts<=?"); args.append(ts_to)
    if kind: where.append(f"{p}kind=?"); args.append(kind)
    return where, args

  def get(self, ids):
    if not ids: return {}
    with self.lock:
      rows = self.conn.execute(f"SELECT * FROM observations WHERE id IN ({','.join('?'*len(ids))})", list(ids)).fetchall()
    return {r[0]: self._row(r) for r in rows}

  def timeline(self, cam=None, folder=None, ts_from=None, ts_to=None, kind=None, limit=200, offset=0):
    where, args = self._filters(cam, folder, ts_from, ts_to, kind)
    sql = "SELECT * FROM observations" + (" WHERE " + " AND ".join(where) if where else "") + " ORDER BY ts DESC LIMIT ? OFFSET ?"
    with self.lock: rows = self.conn.execute(sql, args + [limit, offset]).fetchall()
    return [self._row(r) for r in rows]

  def keyword_search(self, text, limit=100, **filters):
    q = fts_query(text)
    if not q: return []
    where, args = self._filters(alias="o", **filters)
    sql = ("SELECT o.id, bm25(obs_fts) AS s FROM obs_fts JOIN observations o ON o.id = obs_fts.rowid WHERE obs_fts MATCH ?"
           + "".join(" AND " + w for w in where) + " ORDER BY s LIMIT ?")
    with self.lock:
      try: rows = self.conn.execute(sql, [q] + args + [limit]).fetchall()
      except sqlite3.OperationalError: return []
    return [(oid, -s) for oid, s in rows] # bm25() is lower-is-better

  def _matrix(self, model):
    if model not in self._emb_cache:
      rows = self.conn.execute("SELECT obs_id, vec FROM embeddings WHERE model=?", (model,)).fetchall()
      if not rows: self._emb_cache[model] = (np.zeros(0, np.int64), np.zeros((0, 1), np.float32))
      else: self._emb_cache[model] = (np.array([r[0] for r in rows]), np.stack([np.frombuffer(r[1], np.float32) for r in rows]))
    return self._emb_cache[model]

  def embed_models(self):
    with self.lock: return [r[0] for r in self.conn.execute("SELECT DISTINCT model FROM embeddings").fetchall()]

  def vector_search(self, model, qvec, limit=100, **filters):
    with self.lock:
      ids, mat = self._matrix(model)
      if len(ids) == 0 or mat.shape[1] != len(qvec): return []
      where, args = self._filters(**filters)
      if where:
        allowed = {r[0] for r in self.conn.execute("SELECT id FROM observations WHERE " + " AND ".join(where), args).fetchall()}
        mask = np.fromiter((i in allowed for i in ids), bool, len(ids))
        ids, mat = ids[mask], mat[mask]
      if len(ids) == 0: return []
      sims = mat @ np.asarray(qvec, np.float32)
      top = np.argsort(-sims)[:limit]
      return [(int(ids[i]), float(sims[i])) for i in top]

  def get_scene(self, cam):
    with self.lock: r = self.conn.execute("SELECT profile, updated FROM scenes WHERE cam=?", (cam,)).fetchone()
    return (r[0], r[1]) if r else (None, 0.0)

  def set_scene(self, cam, profile):
    with self.lock: self.conn.execute("INSERT OR REPLACE INTO scenes VALUES (?,?,?)", (cam, profile, time.time()))

  def delete(self, cam, folder=None):
    with self.lock:
      where, args = self._filters(cam=cam, folder=folder)
      ids = [r[0] for r in self.conn.execute("SELECT id FROM observations WHERE " + " AND ".join(where), args).fetchall()]
      for i in range(0, len(ids), 500):
        chunk = ids[i:i+500]
        marks = ",".join("?" * len(chunk))
        self.conn.execute(f"DELETE FROM obs_fts WHERE rowid IN ({marks})", chunk)
        self.conn.execute(f"DELETE FROM embeddings WHERE obs_id IN ({marks})", chunk)
        self.conn.execute(f"DELETE FROM observations WHERE id IN ({marks})", chunk)
      if folder is None: self.conn.execute("DELETE FROM scenes WHERE cam=?", (cam,))
      self._emb_cache.clear()
      return len(ids)

  def stats(self):
    with self.lock:
      rows = self.conn.execute("SELECT cam, kind, COUNT(*) FROM observations GROUP BY cam, kind").fetchall()
    out = {}
    for cam, kind, n in rows: out.setdefault(cam, {})[kind] = n
    return out
