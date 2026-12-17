import os
from pathlib import Path

ROOT_DIR = Path(__file__).parent.parent

# AI analysis levels. value = seconds between analysed frames, None = motion triggered
AI_MODES = {
  "off": None,
  "realtime": 5,   # level 1: analyse a frame every 5 seconds
  "interval": 10,  # level 2: analyse a frame every 10 seconds
  "motion": None,  # level 3: analyse frames only while motion is detected
}
AI_BACKENDS = ("cloud", "local", "cloud_fallback_local")

DEFAULT_MODEL = "openai/gpt-6-luna"
DEFAULT_EMBED_MODEL = "openai/text-embedding-3-small"
DEFAULT_PROMPT = ("You are a CCTV video analyst. Describe what is visible in this security camera frame "
                  "so it can be found later by search: people (count, clothing, actions), vehicles (type, colour, make if visible), "
                  "animals, packages, open doors/gates, lighting/weather, and anything unusual or suspicious.")

def load_dotenv(path=ROOT_DIR / ".env"):
  # minimal .env loader so secrets don't need to live in source or the settings db
  if not path.exists(): return
  for line in path.read_text().splitlines():
    line = line.strip()
    if not line or line.startswith("#") or "=" not in line: continue
    k, v = line.split("=", 1)
    os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))

load_dotenv()

def env_api_key(): return os.environ.get("OPENROUTER_API_KEY") or None
