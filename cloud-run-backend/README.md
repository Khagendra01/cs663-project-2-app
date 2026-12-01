# CS663 Week 11 Lab / Project 2: Cloud Run Backend

**Lab:** Lab Android Backend Integration to Tuned & Base Models
**Canvas:** https://csueb.instructure.com/courses/57037/assignments/675845 — due Fri Nov 6, 2026, 11:00pm, 30 points
**Lab guide:** `CS663_Lab_Android_Multi_Model_Cloud_Run_With_Deliverables.pdf` (11 pages, in the goal files folder)

## Status (Nov 30, 2026): deployed and live

| | |
|---|---|
| GCP project | `cs663-dog-training` (project number 917815040923) |
| Cloud Run service | `cs663-gemini-service`, region `us-central1` |
| Serving revision | `cs663-gemini-service-00003-rms` |
| URL | https://cs663-gemini-service-917815040923.us-central1.run.app |
| Base model | `gemini-3-flash-preview`, Vertex AI, location `global` |
| Tuned model (Model B v2) | `projects/917815040923/locations/us/endpoints/3106533764839243776`, Vertex AI, location `us` |
| Auth to Gemini | Vertex AI through Application Default Credentials (ADC) of the runtime service account `cs663-gemini-runtime` (`roles/aiplatform.user`). No API key is set on the service (`/health` reports `baseVia: vertex-global`). |
| Caller access | `--allow-unauthenticated`, so the browser test page and the Android app can call it without Google sign-in |

Model B v2 was tuned on dataset v4 (626 train / 139 val images), tuning job
2177832170381377536. On the 235-image v4 test set it scored 210/235 = 89.4%,
against 207/235 = 88.1% for the base `gemini-3.5-flash` it was tuned from
(details in GitHub A, `gemini-finetune/results/v4-eval-2026-11-30/`). The
service has called the v2 endpoint since Nov 30, 2026 (revision 00003-rms).
Before that it called the earlier v1 model (dataset v3), endpoint
`projects/917815040923/locations/us/endpoints/514008491845746688`.

`GET /health` on the live service returns:

```json
{"status":"ok","mockMode":false,"baseConfigured":true,"baseModel":"gemini-3-flash-preview","baseVia":"vertex-global","tunedConfigured":true,"tunedEndpoint":"set","tunedLocation":"us"}
```

## What this is

A Node.js + Express service, following lab guide §3, that the Android app calls over HTTPS:

| Endpoint | Model |
|---|---|
| `POST /api/gemini` (alias: `/api/base-gemini`) | Base Gemini (Vertex AI by default; Gemini Developer API if `GEMINI_API_KEY` is set) |
| `POST /api/fine-tuned-gemini` | Fine-tuned Gemini (Model B), Vertex AI endpoint via Cloud Run ADC |
| `GET /health` | Status: mock mode, base model and route, whether the tuned endpoint is set |
| `GET /` | Browser test page (pick an image + prompt, call both endpoints, compare results) |

Request body (both endpoints): `{ "prompt": "...", "imageBase64": "...", "mimeType": "image/jpeg" }`
Response: `{ "text": "..." }`
`mimeType` must be `image/jpeg`, `image/png`, or `image/webp`. A `data:` URI prefix on the image is stripped automatically. The Android client may send `text` instead of `prompt`.

## Environment variables

`index.js` reads these from the process environment. It does **not** load a
`.env` file; `.env.example` is only a reference list of the names and the
group's values.

| Variable | Default in `index.js` | Use |
|---|---|---|
| `GOOGLE_CLOUD_PROJECT` | `cs663-dog-training` | Vertex AI project for both clients |
| `BASE_MODEL` | `gemini-3-flash-preview` | Model name for `/api/gemini` |
| `BASE_VERTEX_LOCATION` | `global` | Vertex location for the base client |
| `TUNED_ENDPOINT` | `projects/917815040923/locations/us/endpoints/3106533764839243776` | Model B v2 endpoint for `/api/fine-tuned-gemini` |
| `TUNED_VERTEX_LOCATION` | taken from `TUNED_ENDPOINT` (`us`) | Vertex location for the tuned client |
| `VERTEX_LOCATION` | unset | Fallback for the tuned location if `TUNED_VERTEX_LOCATION` is not set |
| `GEMINI_API_KEY` | empty | If set, base Gemini goes through the Developer API with this key instead of Vertex |
| `MOCK_MODE` | `false` | `true` returns a labelled stub instead of calling Gemini |
| `PORT` | `8080` | Listen port (Cloud Run sets it) |

## Run locally

```sh
cd cloud-run-backend
npm install
MOCK_MODE=true npm start
# in another terminal:
curl http://localhost:8080/health
```

Mock mode returns a clearly labelled stub (`mock: true`) so the Android client and the browser test page can be exercised without Google Cloud access. **Mock output is not a lab deliverable and must not be used in the demo video.** The app detects it and shows "backend is in MOCK_MODE".

To call live Gemini from your machine, log in with ADC on an account that has Vertex AI access in `cs663-dog-training`, then start without mock mode:

```sh
gcloud auth application-default login
npm start
```

The defaults above point at the group's project and the v2 endpoint, so no other variables are needed.

## Deploy to Cloud Run

```sh
./deploy.sh
```

`deploy.sh` sets the gcloud project, enables Cloud Run / Cloud Build / Artifact Registry / Vertex AI, creates the runtime service account `cs663-gemini-runtime` with `roles/aiplatform.user` (skipped if it exists), and runs `gcloud run deploy cs663-gemini-service --source .` in `us-central1` with these env vars: `GOOGLE_CLOUD_PROJECT`, `BASE_VERTEX_LOCATION`, `TUNED_VERTEX_LOCATION`, `BASE_MODEL`, `TUNED_ENDPOINT`.

Its defaults are the deployed values (project `cs663-dog-training`, region `us-central1`, the v2 tuned endpoint), so a plain `./deploy.sh` reproduces the current service. Override any of them on the command line, for example `PROJECT_ID=... TUNED_ENDPOINT=projects/.../endpoints/... ./deploy.sh`. A redeploy creates a new revision; check `GET /health` afterwards.

`--allow-unauthenticated` is the group's choice so the test page and the app work without sign-in. The Gemini credentials stay server side in the service account, and the project's credits are limited, which bounds the exposure. The lab guide's stricter options (Firebase Authentication ID tokens + App Check, or a private service with an authorized caller) were not used.

## Files

- `index.js`: the service (adapted from lab guide §3.3, with the `/api/gemini` rename from §8, the alias, data-URI handling, and mock mode)
- `public/index.html`: browser test page
- `deploy.sh`: the Cloud Run deploy used for the live service
- `.env.example`: reference list of the environment variables `index.js` reads
- `package.json`, `.gitignore`
