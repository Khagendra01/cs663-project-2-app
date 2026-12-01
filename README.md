# Dog Training Assistant — Application (GitHub B)

CS663 Computer Vision, Project 2 · Group 5: Arnav Verma, Khagendra Khatri

This repository is the **application** half of the project: the Android app and
the Cloud Run backend it talks to. The models' training code, datasets and
offline testing live in GitHub A:
https://github.com/Khagendra01/cs663-project-2-vision

**Documentation Report (PDF):**
[CS663_Project2_Results_Report_Group5.pdf](https://github.com/Khagendra01/cs663-project-2-vision/blob/main/docs/CS663_Project2_Results_Report_Group5.pdf).
It covers the data, model results, system architecture, setup, testing, limits and how to reproduce
everything. It is rebuilt from `docs/build_report.py` in GitHub A.

The app watches a dog through the phone's camera and judges one training
attempt: did the dog Sit / Down / Stand when told, or hold a Stay for the
target time? It answers **SUCCESS**, **EARLY_BREAK** (with the second it
broke) or **UNCERTAIN** (it could not see well enough to judge). It also has the
fine-tuned Gemini check the frames the verdict rests on, and gives the trainer
one coaching tip.

---

## The three models and what each one does

All three run in the live loop on every attempt. Each has a job the
others cannot do.

| | Model | Purpose in the app | Input | Output | Where it runs | Customization | Next step |
|---|---|---|---|---|---|---|---|
| **C** | EfficientDet-Lite0 (COCO), int8, MediaPipe Tasks | Is a dog in view, and **where**? Without a dog, no frame is judged: an empty room cannot open READY or "hold" a Stay | One upright camera frame | Dog box + score | **On the phone**, every frame (~5 fps cap) | Pretrained, **not** fine-tuned. Accept rule tuned on our clips: COCO "dog" ≥ 0.25, or cat/horse/sheep/cow/bear ≥ 0.30 (EfficientDet often labels real dogs as other four-legged animals) | Dog found → Model A's reading counts. Box → tracked overlay + the crop Model B checks |
| **A** | MobileNetV3-Small, fine-tuned by us (GitHub A `model-a/`), LiteRT | Posture of the dog **every frame**, fast enough for timing | The whole frame at 224×224, the way it was trained. Judged only on frames where Model C found a dog | sitting / standing / lying_down / walking + softmax confidence | **On the phone**, every frame | Student fine-tuned on dataset v4 (1,000 verified images) | Temporal state machine (smoothing, 0.65 confidence gate, timing rules) → verdict |
| **B** | Gemini, fine-tuned on Vertex AI (GitHub A `gemini-finetune/`) | (1) **Checks the verdict**: re-reads the 2–3 decisive frames and says VERIFIED / DISPUTED / PARTLY CHECKED / NOT CHECKED; (2) **READY tie-break**: when Model A is unsure for 2 s before a start, B is asked once | One JPEG crop + the dataset prompt | One posture word | **Cloud** (`/api/fine-tuned-gemini` on our Cloud Run service) | Supervised fine-tuning on our labelled posture images (v2: dataset v4, tuning job 2177832170381377536, served since Nov 30, 2026) | Status line on the verdict card + attempt log |
| (base) | Gemini 3 Flash (base) | Coaching text only. It is told the verdict and must **not** re-judge it | Verdict facts + last frame | JSON: evidence summary, coaching tip, caution | Cloud (`/api/gemini`) | none (prompted) | Coaching card; falls back to a built-in tip on error |

Why this split: Model A has no "no dog" class, so it always names one of
the four postures, even for an empty room. That is why Model C gates it.
Gemini takes ~4–6 s per call, far too slow to judge timing frame by
frame, so it checks the result instead of producing it. When Model B
disagrees with the verdict on a decisive frame, the card says so instead
of hiding it.

```
camera ─► Model C (dog? where?) ─► Model A (posture of the frame, conf) ─► state machine ─► verdict
              on phone                       on phone                         on phone        │
                                                                                         ├─► Model B: VERIFIED / DISPUTED (cloud)
                                                                                         └─► base Gemini: coaching tip (cloud)
```

---

## Section 1 — App execution instructions

### What you need
- An Android phone with a 64-bit or 32-bit ARM CPU (nearly every phone), Android 7.0 (API 24)
  or newer, a camera, and internet for the Gemini parts. Models C and A run
  offline on the phone.
- The APK. It is built from source (see "Build from source" below); there is
  no published release. The build gives `app-debug.apk`, about 42.6 MB, with
  both on-device models inside. `DogBackendLab.apk` in the repo root (38,705
  bytes) is the **old v1 build** from the Week 11 lab: it has no on-device
  models and is not this app.
- No accounts or keys: the backend is already deployed.

### Use it
1. Install the APK and open **Dog Training Assistant**. Allow the camera.
2. Pick a command (Sit / Down / Stand / Stay / Walk). For Stay, also pick the
   posture to hold and the duration (5 / 10 / 20 s).
3. Point the phone at the dog, side-on, whole dog in frame. Hold the phone
   upright (portrait); landscape frames are rotated back for the models.
   A box appears on the dog: green = Model A confident, orange = unsure,
   yellow = detector briefly lost it and the box is held.
4. **START** unlocks ("READY" cue + vibration) once the dog has been in the
   required starting posture for 0.6 s. Tap START, then give your command.
   A long press on START starts without waiting for READY.
5. The app speaks/vibrates when the target is reached and at the verdict. The
   card shows the verdict, timing, the Model B check, and a coaching tip.
   **Share log** sends the attempt's per-frame CSV + JSON summary.
6. **Model lab** (button at the bottom) runs one photo through Model C + A
   on the phone, then sends it to the tuned Model B and to the base Gemini 3
   Flash (`gemini-3-flash-preview`) that the app uses for coaching. That
   base is not `gemini-3.5-flash`, the model Model B was tuned from, so
   Model lab is a side-by-side look, not a like-for-like base vs tuned test.
   The base vs tuned comparison is the offline v4 test in GitHub A
   (`gemini-finetune/results/v4-eval-2026-11-30/`).

### Build from source
You need a JDK 17 to 21 and the Android SDK with **SDK Platform 35**
(Android 15), installed from Android Studio's SDK Manager. Gradle finds the
SDK through `ANDROID_HOME` or `android-app/local.properties`. That file is
gitignored, so a terminal build from a fresh clone fails with "SDK location
not found" until you either set `ANDROID_HOME` (below) or open `android-app/`
once in Android Studio, which writes `local.properties` with `sdk.dir=...`.
```bash
cd android-app
export JAVA_HOME="/Applications/Android Studio.app/Contents/jbr/Contents/Home"   # any JDK 17–21
export ANDROID_HOME="$HOME/Library/Android/sdk"   # macOS default; on Linux usually $HOME/Android/Sdk
./gradlew assembleDebug testDebugUnitTest
```
Output: `android-app/app/build/outputs/apk/debug/app-debug.apk`. Gradle 8.7 /
AGP 8.5.2, compileSdk 35, 16 KB page-size aligned (Android 15+ ready). Both
`.tflite` models ship in `app/src/main/assets/`. The unit tests cover the
state machine (`SequenceSessionTest`, 21 tests).

### Backend
Already deployed, nothing to run: Cloud Run service `cs663-gemini-service`,
`https://cs663-gemini-service-917815040923.us-central1.run.app`
(`GET /health` → `{"status":"ok","mockMode":false,"tunedConfigured":true,...}`).
It runs in project `cs663-dog-training`, region `us-central1`, revision
`cs663-gemini-service-00003-rms`, and calls Gemini through Vertex AI with the
service account's Application Default Credentials. The tuned endpoint is
Model B v2 (`.../endpoints/3106533764839243776`). The URL is prefilled and
editable in the app. To redeploy, run `cloud-run-backend/deploy.sh`; its
defaults are the deployed values. Locally it is a plain Node service
(`npm start`, listens on `$PORT`). Details and the env vars are in
`cloud-run-backend/README.md`. If the backend is
started with `MOCK_MODE=true`, the app shows "backend is in MOCK_MODE" instead of
treating stub replies as Gemini answers.

---

## Section 2 — Code description

`android-app/app/src/main/java/com/cs663/dogbackend/`:

- `SequenceActivity.java` — the training screen. CameraX preview +
  ImageAnalysis (frames made upright, including a phone held in landscape),
  one analysis thread that owns all model state, the READY gate, the attempt
  life cycle, and the post-verdict cloud checks. Each check is tagged with a
  generation number, so a late reply can never land on a newer attempt's card.
  It also has a debug-only replay mode (below).
- `DogDetector.java` — Model C wrapper (MediaPipe ObjectDetector, accept rule above).
- `PostureClassifier.java` — Model A wrapper (LiteRT Interpreter, 224×224 RGB 0–255 input).
- `VisionPipeline.java` — per frame: Model C → track the same dog (IoU, or
  nearest centre when it is the only animal) → padded crop for Model B →
  Model A on the whole frame. Model A on the crop is also logged, for
  comparison. If the detector misses for up to 1 s, the box is held for
  display only, and those frames count as "unclear" instead of being judged.
- `SequenceSession.java` — the temporal state machine (time-based, any fps):
  majority-vote smoothing, 0.65 confidence gate, 2 s settle grace, a break
  must persist 0.6 s, 1.5 s unclear = UNCERTAIN, and a 3 s response window
  for Sit/Down/Stand. The reach time and break time are taken from raw
  frames, not from the lagged smoothed stream.
- `GeminiClient.java` — HTTP client for both Gemini endpoints (timeouts, error
  classes, mock detection, label parsing).
- `OverlayView.java` — box + posture label over the preview.
- `Cues.java` — text-to-speech + vibration cues (READY, GO, reached, verdict).
- `FrameLog.java` — per-attempt CSV (one row per frame: box, both Model A
  readings, what was fed to the state machine, per-stage latency) + merged
  JSON summary, under `Android/data/com.cs663.dogbackend/files/logs/`.
- `MainActivity.java` — Model lab (single photo: on-device C + A, then tuned Model B and the base Gemini 3 Flash used for coaching).
- `cloud-run-backend/index.js` — `GET /health`, `POST /api/gemini`,
  `POST /api/fine-tuned-gemini`; body `{prompt, imageBase64, mimeType}` →
  `{text}`.
- `eval/model_c_recall.py` — offline check of Model C's accept rule on the
  six project clips (results in `eval/model_c_recall_results.md`).

### Replay mode (debug builds only; for repeatable testing without a dog)
Copy a folder of extracted frames to the app's private storage, then start an
attempt from adb:
```bash
adb push seq02_down_batumi_frames /data/local/tmp/dogreplay/seq02_down_batumi
```
```bash
adb shell run-as com.cs663.dogbackend sh -c "mkdir -p files/replay && cp -r /data/local/tmp/dogreplay/seq02_down_batumi files/replay/"
```
```bash
adb shell am start -S -n com.cs663.dogbackend/.SequenceActivity --es replay seq02_down_batumi --ei cmd 3 --ei stay 1 --ef fps 2 --ef clipFps 2 --ez autostart true
```
`cmd` is 0 Sit, 1 Down, 2 Stand, 3 Stay, 4 Walk; `stay` is 0 sitting, 1 lying
down, 2 standing. `clipFps` is the rate the frames were extracted at. All timing
rules run on clip time, so a slow device does not change the verdict.
`fps` is playback speed only.

---

## Section 3 — App start and results

Verified on Nov 25, 2026 on the Android emulator (Pixel 10 Pro image, arm64),
against the live Cloud Run backend, using replay mode on the project clips
(GitHub A `video-sequence-layer/video-sequences/`, 2 frames/s). **No physical
phone yet**: see Section 4.

**Full system, one attempt per row** (all three models, from camera frame to the
coaching tip):

| Clip | Command | Verdict | Timing | Model B check | On-device ms/frame (median / p90) |
|---|---|---|---|---|---|
| seq02 (dog lying, holds) | Stay: lying down, 5 s | **SUCCESS** | reached 0.5 s, held 5.0 s | VERIFIED 2/2 | 94 / 166 |
| seq05 (dog lying, panting) | Stay: lying down, 5 s | **SUCCESS** | reached 0.5 s, held 5.0 s | VERIFIED 2/2 | 114 / 128 |
| seq03 (dog walking) | Walk, 5 s | **SUCCESS** | held 6.5 s | VERIFIED 2/2 | 102 / 138 |
| splice: seq05 lying → seq01 standing | Stay: lying down, 5 s | **EARLY_BREAK** at 1.5 s | held 1.0 s | VERIFIED 3/3 | 149 / 335 |
| seq01 (dog standing) | Stand | never started | READY never opened | — | — |

- **What the rows show:**
  - Model B (tuned Gemini) answered in 2.7–4.8 s per frame. In these Nov 25
    runs the backend still called the earlier v1 model (dataset v3), before
    the Nov 30 swap to v2.
  - Base Gemini coaching returned valid JSON every time, in 3.1–8.4 s.
  - Every attempt wrote its CSV + JSON log.
- **The failure row is real:**
  - Model A reads the standing africanis dog as *sitting* with 91–99% confidence. So a Stand attempt never gets READY, which needs the dog standing first.
  - In the spliced break, the verdict is still right, because the dog left *lying down* either way. Model B, asked about the same frames, says *standing*: correct where Model A is not. Its check agrees with the verdict, but it exposes the wrong label in the log.

**Per-model offline checks behind two design choices** (scripts and full tables in `eval/`):

| Model | Check | Result | What changed in the app |
|---|---|---|---|
| C | Dog found per frame, 6 clips / 111 frames (all contain a dog) | COCO "dog"/"cat" only: **61%**. Any four-legged class: **96%** | Accept rule widened (seq01: 15% → 95%) |
| A | Whole image vs Model C crop, Model A's held-out test split (235 photos) | Whole image **75.3%**, padded crop 68.5% (walking 43/62 vs 17/62) | Model A judges the whole frame; Model C gates it |
| A | Same, 111 clip frames | Whole image **73.9%**, crop 62.2% | (same) |

**Nov 30 re-check with Model B v2.** The APK built from current `main` was
installed on the same emulator and run on one replay attempt (seq05, Stay:
lying down, 5 s): **SUCCESS**, held 5.0 s, Model B (v2 endpoint) VERIFIED 2/2
at 6.4–6.8 s per frame, coaching tip in 3.2 s. Emulator only.

Offline results on held-out photos (GitHub A). Models A and B v2 are both
scored on the same 235-image dataset v4 test split. That split is by
uploader, and 3 of the 235 test images have a cropped copy of the same photo
in train or validation (pairs listed in GitHub A `METHODOLOGY.md`, Section 2).
- Model B v2 (deployed): fine-tuned Gemini **210/235 = 89.4%** vs base
  `gemini-3.5-flash` 207/235 = 88.1%. Per class (tuned): sitting 62/62,
  standing 48/49, walking 38/62, lying down 62/62. Walking is weak for both,
  mostly read as standing.
- Model A: **74.9%** (176/235). The pretrained model (frozen ImageNet
  backbone, only the new head trained) scored 67.7% (159/235) on the same
  photos (GitHub A `model-a/pretrained_baseline.md`).
- Earlier v1 model (dataset v3), before the Nov 30 swap: tuned 88.4% (38/43)
  vs base 86.0% (37/43) on the 43-image v3 test split.

---

## Section 4 — Incomplete / known limits

Stated plainly:

1. **Not yet run on a physical phone.** Everything below Section 3 was run on
   the Android emulator (Apple-silicon Mac, Pixel 10 Pro image), which is far slower than a
   phone (≈1–1.5 analysed fps; Model C 100–270 ms/frame). The live camera
   path was checked only against the emulator's virtual scene (no dog → "No dog
   in view"). Real fps, real lighting and a real dog are untested until the demo.
2. **Model A misreads some standing dogs as sitting** with high confidence
   (91–99% on the africanis clip), so a Stand attempt with that dog cannot
   start. The state machine cannot fix a confident wrong label. Model B sees
   the same frames correctly, and when its answer contradicts what the verdict
   claims, the card says DISPUTED. But Model B never changes the verdict: the
   verdict is Model A's, and Model B's check is advisory.
3. **Model C is a pretrained COCO detector.** Accepting four-legged stand-in
   classes raised recall on our clips from 61% to 96% of frames, but a real
   cat or other pet in view could also be taken as "the dog". The tracker
   keeps following the first animal it locked onto.
4. **Model B is still a single-image tune, not attempt-level.** It was
   retrained on dataset v4 on Nov 29 (job 2177832170381377536) and has been
   served since Nov 30, so Models A and B now share the same data. But it is
   tuned on one photo and one posture word per example, not on whole training
   attempts (issue #6). Its gain over the base model on the v4 test is small
   (+3 of 235).
5. **Cloud parts need internet** and take ~3–7 s per call (Model B v2 took
   6.4–6.8 s per frame in the Nov 30 emulator run). Without a
   connection, the verdict still works (on-device), and the card says the
   check was NOT CHECKED.
6. **Debug build only**, not signed for release. `DogBackendLab.apk` in the
   repo root is the old v1 build.
7. **Dataset bias:** all imagery is licensed stock, not our own dogs.

---

## Section 5 — YouTube demo

**Demo video:** <https://youtu.be/-kCnFCE31_k> (narrated, 4 min 34 s)

The real app on the Android emulator, with the live backend. The dog is Nicky
from the public training video "How to Teach Your Dog SIT and STAY" (Diamond
Dog Training), cut into attempts and fed to replay mode at 5 fps. It shows
Model lab on one photo, a Sit SUCCESS, a Sit judged wrongly as EARLY_BREAK
(the failure example), and Stay SUCCESS while sitting and while lying down,
each with the Model B check and a coaching tip. A physical-phone run is still
to come.

---

## Team contributions

| Member | Main technical contributions |
|---|---|
| Khagendra Khatri | Proposal; dataset collection and licensing v1–v4 (1,000 images, 250 per class, split by uploader); Model B: Gemini fine-tuning (v3 Job A, then v4 job 2177832170381377536) and its evaluation; Model A training (MobileNetV3Small, curves, TFLite export); Model C YOLOv8n study; Cloud Run backend and GCP project, including the Nov 30 swap to the v2 endpoint; first Android app (single-photo comparison, cloud Start Sequence mode, READY gate, JSON feedback contract); video sequence layer: state machine, 6 real-video sequences, 180-scenario Model B corpus; METHODOLOGY, TESTING and JOURNEY docs. |
| Arnav Verma | On-device three-model app: CameraX pipeline, Model C (EfficientDet-Lite0 via MediaPipe) and Model A (LiteRT) on the phone, Model B verdict check and base-Gemini coaching; time-based `SequenceSession` state machine with 21 JUnit tests; replay mode and the emulator runs; offline detector-recall and crop-vs-whole-frame checks; Python state-machine port to the app rules (42 tests) and the Nov 25 video re-run; report generator (`docs/build_report.py`) and the results report PDF; pretrained-vs-fine-tuned Model A test comparison; Nov 30 close-out doc fixes. |

---

Maintained by Group 5. Models, data, and testing evidence:
https://github.com/Khagendra01/cs663-project-2-vision
