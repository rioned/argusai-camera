<p align="center">
  <img src="images/logo.png" alt="ArgusAI Camera logo" width="120" />
</p>

<h1 align="center">ArgusAI Camera</h1>
<p align="center"><b>The all-seeing AI camera NVR — object detection, tracking, plain-English video search and AI scene understanding for any RTSP security camera.</b></p>

ArgusAI Camera turns an ordinary RTSP/IP camera into an intelligent security system. It records continuously, detects and tracks people, vehicles and objects with YOLOv9 + OC-SORT, describes what is happening in your scene with a vision-language model, and lets you search your footage in plain English — all on your own hardware.

<table align="center" cellspacing="0" cellpadding="0" style="border-collapse: collapse;">
<tr valign="top">
<td style="padding-right: 10px;">
<img src="images/server.PNG" alt="Server" width="400" /><br/>
<img src="images/det.jpg" alt="detection" width="400" />
</td>
<td>
<img src="images/zone.PNG" alt="Zone" width="400" />
</td>
</tr>

<tr>
  <td colspan="2" align="center">
    <img src="images/sonata.PNG" alt="Sonata" style="width:100%; max-width:1000px;" />
  </td>
</tr>
<tr>
  <td colspan="2" align="center" style="padding: 20px 0;">
    <div style="margin-bottom: 8px; font-weight: bold;">
      AI Notification Summaries with Qwen3 VL
    </div>
    <img src="images/notif.jpg" alt="Notification" width="400" />
  </td>
</tr>
<tr>
  <td colspan="2" align="center">
    <img src="images/hood.jpg" alt="Hood" width="300" />
  </td>
</tr>

<tr>
<td>
<img src="images/ios_live.PNG" alt="iOS Live" width="400" />
</td>
<td>
<img src="images/ios_events.PNG" alt="iOS Events" width="400" />
</td>
</tr>

<tr>
  <td align="center">
    <img src="images/fiesta_notif.PNG" alt="Fiesta Notification" width="400" />
  </td>
  <td align="center">
    <img src="images/fiesta_clip.PNG" alt="Fiesta Clip" width="400" />
  </td>
</tr>
<tr>
  <td align="center">
    <img src="images/fire_notif.jpg" alt="Fire Notification" width="400" />
  </td>
  <td align="center">
    <img src="images/fire_clip.jpg" alt="Fire Clip" width="400" />
  </td>
</tr>
</table>

## What it does

- **Live NVR** — records RTSP cameras, stores clips, deletes old footage on a configurable storage budget.
- **Object detection + tracking** — YOLOv9 detections with OC-SORT tracking, per-object zones, and labelled track IDs (`person #12`) kept consistent across frames.
- **AI frame analysis** — a vision model looks at your scene (current frame plus up to 3 earlier frames, detections drawn on top, local time of day, learned scene profile and recent observations) and returns a narrative, tracked entities, interactions, what changed, and whether the activity is normal for that place and time.
- **AI search (RAG)** — ask for footage in plain English ("courier with a parcel yesterday afternoon") or ask questions ("who came to the front door this morning?"). The LLM plans the query (keywords, camera, time range, HyDE description), retrieves with hybrid BM25 + vector search fused by reciprocal rank, re-ranks the hits and merges nearby moments into playable clips. Five-minute segment summaries keep longer activity searchable too.
- **Smart notifications** — AI-written event summaries with Qwen3 VL when an alert fires.
- **Web console + companion apps** — live view, events, playback and settings in the browser; native iOS and Android source included (see below).

## Requirements

- Mac or Linux (Windows: *ffmpeg fix needed*)
- ffmpeg
- Python 3.11 or later

## Run the NVR + inference from source

1. `pip install -r requirements.txt`
2. `python3 argusai.py`
3. open `http://localhost:8080` in your browser
4. *(optional)* enter your ArgusAI Camera user ID in the web UI settings to receive remote streams and notifications

- use `DEV=AMD` / `DEV=NV` `python3 argusai.py` if your CPU is being used instead of your GPU
- use `BEAM=2` `python3 argusai.py` for extra performance (longer wait on first run)

## Try it without a camera

Point ArgusAI Camera at a public RTSP/HLS test feed: `https://webcam.elcat.kg/Too-Ashu_Tunnel_North/index.m3u8` (from https://kg.camera).

## AI frame analysis + video search (server side)

1. put your OpenRouter key in a `.env` file next to `argusai.py`: `OPENROUTER_API_KEY=sk-or-...` (or enter it in Settings → OpenRouter API Key)
2. in Settings pick **AI Frame Analysis**:
   - **Level 1**: analyse a frame every 5 seconds
   - **Level 2**: analyse a frame every 10 seconds
   - **Level 3**: analyse frames only while motion is detected (sensitivity and interval are configurable)
3. each camera can override the level from the **AI Video Search** panel

- **Backends**: cloud (OpenRouter, default model `openai/gpt-6-luna`), local (Qwen3VL), or cloud with local fallback. Event notification summaries use the cloud model when it is configured.
- **API**: `GET /ai/status`, `GET /ai/timeline?cam=&folder=`, `GET /ai/analyze_now?cam=`, `POST /ai/search {"query", "cam", "from", "to"}`, `POST /ai/ask {"question", ...}`
- data lives in `data/ai_index.db` and `data/cameras/<cam>/ai_frames/`, and is removed with the recordings by storage cleanup

## Build the mobile apps from source

**iOS**

1. `git clone https://github.com/rioned/argusai-camera.git`
2. open `ios/argusai.xcodeproj`

Requirements: iOS 15 or newer, iPhone SE (1st gen) or newer (older iPhones *might* work), no external dependencies.

**Android**

1. open `android/argusai` in Android Studio
2. build and run (package `com.argusai.camera`)

## Remote access and notifications

ArgusAI Camera keeps working with the Clearcam cloud service for remote live view, push notifications and event clips (end-to-end encrypted). Sign up at [clearcam.org](https://www.clearcam.org) and enter the user ID shown in the app's settings into the web UI.

</br>
<table>
  <tr>
    <td><img src="images/recording.PNG" alt="Screenshot" width="300"/></td>
    <td><img src="images/browser_events.PNG" alt="Screenshot" width="300"/></td>
  </tr>
</table>
<img src="images/browser_playback.PNG" alt="Screenshot"/>

## Credits

ArgusAI Camera is a rebranded fork of [clearcam](https://github.com/roryclear/clearcam) by Rory Clear, licensed under GPL-3.0. Detection uses YOLOv9; tracking uses OC-SORT; on-device inference uses tinygrad; vision-language analysis uses Qwen3 VL or an OpenRouter-hosted model.
