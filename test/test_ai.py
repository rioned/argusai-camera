import json, os, sys, tempfile, time, unittest
from datetime import datetime
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent.parent))
os.environ["OPENROUTER_API_KEY"] = "" # keep tests offline, ignore any .env key
from ai.analyzer import AIAnalyzer, AISettings, SEGMENT_SECONDS
from ai.backends import normalize_analysis, parse_json, BackendError
from ai.index import VideoIndex, HashEmbedder, HASH_EMBED_MODEL
from ai.motion import MotionDetector
from ai.rag import heuristic_plan

class FakeClient:
  """stands in for OpenRouterClient so tests run offline"""
  model, embed_model, api_key = "fake/vision", "fake/embed", "k"
  def __init__(self): self.calls, self.stats, self.vision_calls = [], {}, []
  def vision(self, prompt, jpegs, max_tokens=400, json_mode=True, system=None, labels=None, reasoning="low"):
    self.calls.append("vision")
    self.vision_calls.append({"prompt": prompt, "jpegs": jpegs, "labels": labels})
    return json.dumps({"summary": "A man in a red jacket walks to the front door carrying a parcel.", "objects": ["man in red jacket", "parcel"],
                       "narrative": "P1 walks up the path, places a parcel by the door and walks back to the street.",
                       "scene": "Front garden with a path to a blue door and a hedge.",
                       "entities": [{"id": "P1", "type": "person", "description": "man in red jacket", "action": "delivering", "location": "door", "status": "leaving"},
                                    {"id": "O1", "type": "object", "description": "old box", "action": "removed", "location": "door", "status": "left"}],
                       "activities": ["delivering a package"], "people": 1, "vehicles": 0, "tags": ["person", "red", "parcel", "delivery"],
                       "risk": "low", "alert": False})
  def chat(self, messages, max_tokens=400, temperature=0.2, json_mode=False, reasoning="low"):
    self.calls.append("chat")
    text = json.dumps(messages)
    if "re-rank" in text or "Rate how well" in text: return json.dumps({"scores": {}})
    if "retrieval plan" in text: return json.dumps({"search_text": "parcel delivery", "keywords": ["parcel", "package"], "hyde": "a courier holding a box", "cam": None})
    if "Reconstruct what happened" in text: return json.dumps({"summary": "Courier delivered a parcel.", "tags": ["delivery"], "risk": "low"})
    return "A parcel was delivered [1]."
  def embed(self, texts): return HashEmbedder(64).embed(texts)

def make_analyzer(tmp, mode, client=True):
  class GS: pass
  gs = GS()
  gs.ai_mode, gs.ai_backend, gs.ai_motion_cooldown, gs.ai_motion_sensitivity = mode, "cloud", 1, 50
  a = AIAnalyzer(tmp, workers=1)
  a.configure(gs)
  if client:
    from ai.backends import CloudVisionBackend
    a.client = FakeClient()
    a.cloud = CloudVisionBackend(a.client)
  return a

def frame(val=0, box=None):
  f = np.full((240, 320, 3), val, np.uint8)
  if box: f[box[1]:box[3], box[0]:box[2]] = 255
  return f

class TestParsing(unittest.TestCase):
  def test_parse_fenced_json(self):
    self.assertEqual(parse_json('```json\n{"a": 1}\n```'), {"a": 1})
    self.assertEqual(parse_json('Sure! {"a": 2} hope that helps'), {"a": 2})
  def test_truncated_json_is_not_a_summary(self):
    self.assertEqual(normalize_analysis('{"summary": "A busy street", "objects": ["car", "bi')["summary"], "")

  def test_normalize(self):
    a = normalize_analysis('{"summary": "x", "people": "2", "alert": "true", "risk": "weird", "tags": ["Car"]}')
    self.assertEqual((a["people"], a["alert"], a["risk"], a["tags"]), (2, True, "none", ["car"]))
    self.assertEqual(normalize_analysis("plain text answer")["summary"], "plain text answer")

class TestModes(unittest.TestCase):
  def test_realtime_and_interval_vod(self):
    for mode, expected in (("realtime", 13), ("interval", 7)): # 60s of video at 1 fps -> every 5s / every 10s
      with tempfile.TemporaryDirectory() as tmp:
        a = make_analyzer(tmp, mode)
        n = sum(a.offer_frame("cam", frame(), "video", float(t), vod=True) for t in range(61))
        a.pool.shutdown(wait=True)
        self.assertEqual(n, expected, mode)
        self.assertEqual(a.index.stats()["cam"]["frame"], expected)

  def test_motion_only_when_moving(self):
    with tempfile.TemporaryDirectory() as tmp:
      a = make_analyzer(tmp, "motion")
      still = sum(a.offer_frame("cam", frame(), "video", t * 0.5, vod=True) for t in range(20))
      moving = sum(a.offer_frame("cam", frame(box=(10 + 12 * t, 50, 60 + 12 * t, 150)), "video", 10 + t * 0.5, vod=True) for t in range(10))
      a.pool.shutdown(wait=True)
      self.assertEqual(still, 0)
      self.assertGreaterEqual(moving, 3) # 5s of motion with 1s cooldown
      self.assertLessEqual(moving, 6)

  def test_live_never_backlogs(self):
    with tempfile.TemporaryDirectory() as tmp:
      a = make_analyzer(tmp, "realtime")
      slow = a.cloud.analyze
      a.cloud.analyze = lambda *x, **k: (time.sleep(0.3), slow(*x, **k))[1]
      st = a._state("cam")
      for i in range(5):
        st.last_analysis = float("-inf") # pretend 5s passed
        a.offer_frame("cam", frame(i), "2026-10-01", float(i), frame_id=i)
      time.sleep(1.2)
      a.pool.shutdown(wait=True)
      self.assertEqual(st.stats["analysed"] + st.stats["dropped"], 5)
      self.assertEqual(st.stats["analysed"], 2) # first job + newest pending, the rest dropped

  def test_per_camera_override_and_off(self):
    with tempfile.TemporaryDirectory() as tmp:
      a = make_analyzer(tmp, "off")
      self.assertFalse(a.offer_frame("cam", frame(), "video", 0.0, vod=True))
      self.assertTrue(a.offer_frame("cam", frame(), "video", 0.0, vod=True, cam_settings={"ai_mode": "interval"}))
      a.pool.shutdown(wait=True)

  def test_no_backend_records_error(self):
    with tempfile.TemporaryDirectory() as tmp:
      a = make_analyzer(tmp, "realtime", client=False)
      a.offer_frame("cam", frame(), "video", 0.0, vod=True)
      a.pool.shutdown(wait=True)
      self.assertEqual(a._state("cam").stats["errors"], 1)

class TestSceneUnderstanding(unittest.TestCase):
  def test_context_frames_memory_scene_and_boxes(self):
    with tempfile.TemporaryDirectory() as tmp:
      a = make_analyzer(tmp, "realtime")
      hints = [{"label": "person", "id": 7, "conf": 0.9, "box": (0.1, 0.2, 0.3, 0.8)}]
      for t in range(11): # 1 fps for 10s -> analyses at t=0, 5, 10
        a.offer_frame("cam", frame(t * 10), "video", float(t), vod=True, hints=hints)
      a.pool.shutdown(wait=True)
      calls = a.client.vision_calls
      self.assertEqual(len(calls), 3)
      self.assertEqual(len(calls[0]["jpegs"]), 1)          # nothing earlier to show yet
      self.assertEqual(len(calls[1]["jpegs"]), 4)          # 3 earlier frames + the current one
      self.assertIn("5s before", calls[1]["labels"][0])   # starts at the previously analysed frame
      self.assertIn("latest frame", calls[1]["labels"][-1])
      p = calls[1]["prompt"]
      self.assertIn("Scene profile: Front garden", p)       # learnt from the first analysis
      self.assertIn("P1 walks up the path", p)              # recent memory
      self.assertIn("P1 person: man in red jacket", p)      # entities still in view...
      self.assertNotIn("old box", p)                        # ...but not ones that left
      self.assertIn("person #7", p)                         # detector hints
      self.assertEqual(a.index.get_scene("cam")[0], "Front garden with a path to a blue door and a hedge.")
      r = a.index.timeline(kind="frame")[0]
      self.assertEqual(r["details"]["entities"][0]["id"], "P1")

  def test_boxes_drawn_for_ai_but_saved_image_clean(self):
    import cv2
    with tempfile.TemporaryDirectory() as tmp:
      a = make_analyzer(tmp, "realtime")
      a.offer_frame("cam", frame(0), "video", 0.0, vod=True, hints=[{"label": "car", "id": 3, "conf": 0.8, "box": (0.2, 0.2, 0.8, 0.8)}])
      a.pool.shutdown(wait=True)
      sent = cv2.imdecode(np.frombuffer(a.client.vision_calls[0]["jpegs"][-1], np.uint8), cv2.IMREAD_COLOR)
      saved = cv2.imread(str(Path(tmp) / "cameras" / a.index.timeline()[0]["image"]))
      self.assertGreater(sent.max(), 100)   # box + label drawn on the black frame sent to the model
      self.assertLess(saved.max(), 20)      # thumbnail stays clean

class TestRAG(unittest.TestCase):
  def setUp(self):
    self.tmp = tempfile.TemporaryDirectory()
    self.idx = VideoIndex(Path(self.tmp.name) / "i.db")
    h = HashEmbedder()
    docs = [("driveway", "A red hatchback parks on the driveway.", ["car", "red", "vehicle"]),
            ("door", "A courier in a yellow vest leaves a parcel at the front door.", ["person", "parcel", "delivery"]),
            ("door", "A fox walks across the lawn at night.", ["animal", "fox", "night"])]
    for i, (cam, s, tags) in enumerate(docs):
      rec = {"cam": cam, "folder": "2026-10-01", "ts": time.time() - 100 + i, "t_start": 100.0 * i, "summary": s, "tags": tags, "image": None}
      self.idx.add(rec, {HASH_EMBED_MODEL: h.embed([s + " " + " ".join(tags)])[0]})
  def tearDown(self): self.tmp.cleanup()

  def engine(self, client=None):
    from ai.rag import RAGEngine
    return RAGEngine(self.idx, lambda: client, lambda: ["driveway", "door"], lambda p: "/" + p)

  def test_hybrid_search_offline(self):
    res = self.engine().search("package delivered", use_llm=False)["results"]
    self.assertIn("parcel", res[0]["summary"])
    res = self.engine().search("red car", use_llm=False)["results"]
    self.assertEqual(res[0]["cam_name"], "driveway")

  def test_camera_filter_from_query(self):
    res = self.engine().search("anything on door camera", use_llm=False)["results"]
    self.assertTrue(res and all(r["cam_name"] == "door" for r in res))

  def test_ask_with_llm(self):
    out = self.engine(FakeClient()).ask("was a parcel delivered?", with_images=False)
    self.assertIn("[1]", out["answer"])
    self.assertTrue(out["sources"])

  def test_heuristic_time(self):
    now = datetime(2026, 10, 1, 15, 0)
    p = heuristic_plan("person yesterday evening", [], now)
    self.assertEqual(datetime.fromtimestamp(p["ts_from"]).hour, 17)
    self.assertEqual(datetime.fromtimestamp(p["ts_from"]).day, 30)
    p = heuristic_plan("cars in the last 2 hours", [], now)
    self.assertAlmostEqual(p["ts_to"] - p["ts_from"], 7200)

  def test_delete(self):
    self.assertEqual(self.idx.delete("door"), 2)
    self.assertEqual(self.idx.stats(), {"driveway": {"frame": 1}})

class TestSegments(unittest.TestCase):
  def test_segment_summary_created(self):
    with tempfile.TemporaryDirectory() as tmp:
      a = make_analyzer(tmp, "interval")
      for t in range(0, SEGMENT_SECONDS + 20, 10): a.offer_frame("cam", frame(), "video", float(t), vod=True)
      a.pool.shutdown(wait=True)
      self.assertEqual(a.index.stats()["cam"].get("segment"), 1)
      seg = a.index.timeline(kind="segment")[0]
      self.assertEqual(seg["summary"], "Courier delivered a parcel.")

class TestMotion(unittest.TestCase):
  def test_detector(self):
    m = MotionDetector(50)
    for _ in range(6): self.assertFalse(m.update(frame())[0])
    self.assertTrue(m.update(frame(box=(100, 100, 200, 200)))[0])

if __name__ == "__main__":
  unittest.main()
