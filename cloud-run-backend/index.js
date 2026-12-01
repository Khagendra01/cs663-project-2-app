// CS663 Week 11 Lab — Android Backend Integration to Tuned & Base Models
// Node.js + Express backend for Google Cloud Run.
//   POST /api/gemini            — base Gemini model
//   POST /api/fine-tuned-gemini — fine-tuned Gemini model (Model B v2, tuned on dataset v4,
//                                 tuning job 2177832170381377536, served since Nov 30, 2026)
// Alias: POST /api/base-gemini behaves exactly like /api/gemini (guide sample name).
// Both accept { "prompt": "...", "imageBase64": "...", "mimeType": "image/jpeg" }
// and return { "text": "..." }. Android client may send "text" instead of "prompt".
//
// Auth (lab guide 3.1):
//   Tuned: Vertex AI / Agent Platform via ADC from the Cloud Run service account.
//   Base: Vertex AI + ADC too (guide: this eliminates the AI Studio key).
//         If GEMINI_API_KEY is set it is used for base instead (Developer API).
// Why two Vertex locations: in project cs663-dog-training the base model
// gemini-3-flash-preview only answers via location "global" (verified Oct 30),
// while the tuned model only serves via its endpoint in location "us"
// (endpoint projects/917815040923/locations/us/endpoints/3106533764839243776, the v2 model;
// the earlier v1 endpoint 514008491845746688 was replaced on Nov 30, 2026).
// So base and tuned each get their own client with its own location.
// Mock mode: MOCK_MODE=true returns a stub flagged mock:true. Never for submission.

import express from "express";
import { GoogleGenAI } from "@google/genai";
import path from "node:path";
import { fileURLToPath } from "node:url";

const app = express();
app.use(express.json({ limit: "12mb" }));

const project = process.env.GOOGLE_CLOUD_PROJECT || "cs663-dog-training";
const baseModel = process.env.BASE_MODEL || "gemini-3-flash-preview";
const tunedEndpoint = process.env.TUNED_ENDPOINT || "projects/917815040923/locations/us/endpoints/3106533764839243776";
const apiKey = process.env.GEMINI_API_KEY || "";
const mockMode = process.env.MOCK_MODE === "true";

function locationFromEndpoint(ep) {
  const m = String(ep || "").match(/^projects\/[^/]+\/locations\/([^/]+)\//);
  return m ? m[1] : null;
}
const baseLocation = process.env.BASE_VERTEX_LOCATION || "global";
const tunedLocation = process.env.TUNED_VERTEX_LOCATION || process.env.VERTEX_LOCATION || locationFromEndpoint(tunedEndpoint) || "us";

const baseAI = apiKey
  ? new GoogleGenAI({ apiKey })
  : new GoogleGenAI({ vertexai: true, project, location: baseLocation });
const baseVia = apiKey ? "developer-api-key" : `vertex-${baseLocation}`;
const tunedAI = new GoogleGenAI({ vertexai: true, project, location: tunedLocation });

// Model B v3: whole-attempt reviewer (video-trained, Nov 30). Separate endpoint
// and input contract from v2: 6-15 ordered frames + the exact training prompt.
const attemptEndpoint = process.env.ATTEMPT_TUNED_ENDPOINT || "projects/917815040923/locations/us/endpoints/4234122521542131712";
const attemptEnabled = process.env.ATTEMPT_REVIEW_ENABLED !== "false";
const attemptAI = new GoogleGenAI({ vertexai: true, project, location: locationFromEndpoint(attemptEndpoint) || "us" });

function readInput(req) {
  const body = req.body || {};
  const promptRaw = body.prompt ?? body.text;
  let imageBase64 = body.imageBase64 ?? body.image ?? "";
  const mimeType = body.mimeType || "image/jpeg";
  if (typeof promptRaw !== "string" || !promptRaw.trim()) throw new Error("prompt must be a nonempty string");
  if (typeof imageBase64 !== "string" || !imageBase64.trim()) throw new Error("imageBase64 is required");
  const dataUri = imageBase64.match(/^data:[^;]+;base64,(.+)$/s);
  if (dataUri) imageBase64 = dataUri[1];
  if (!["image/jpeg", "image/png", "image/webp"].includes(mimeType)) throw new Error("unsupported mimeType");
  return { prompt: promptRaw.trim(), imageBase64, mimeType };
}

function partsFor({ prompt, imageBase64, mimeType }) {
  return [{ text: prompt }, { inlineData: { mimeType, data: imageBase64 } }];
}

async function runModel(ai, model, input) {
  const result = await ai.models.generateContent({
    model,
    contents: [{ role: "user", parts: partsFor(input) }],
  });
  return { text: result.text || "" };
}

function mockResponse(modelName, input) {
  return {
    text: `[MOCK - not a real Gemini response] Model ${modelName} received prompt "${input.prompt}" with a ${input.mimeType} image. Set MOCK_MODE=false to get a live response.`,
    mock: true,
    model: modelName,
  };
}

async function handleBase(req, res) {
  try {
    const input = readInput(req);
    if (mockMode) return res.json(mockResponse(baseModel, input));
    res.json(await runModel(baseAI, baseModel, input));
  } catch (err) {
    console.error("base error", err);
    res.status(400).json({ error: err.message || "Base request failed" });
  }
}

async function handleTuned(req, res) {
  try {
    const input = readInput(req);
    if (mockMode) return res.json(mockResponse(tunedEndpoint, input));
    if (!tunedEndpoint) return res.status(503).json({ error: "Tuned model not configured: set TUNED_ENDPOINT." });
    res.json(await runModel(tunedAI, tunedEndpoint, input));
  } catch (err) {
    console.error("tuned error", err);
    res.status(400).json({ error: err.message || "Tuned request failed" });
  }
}

app.post("/api/gemini", handleBase);
app.post("/api/base-gemini", handleBase);
app.post("/api/fine-tuned-gemini", handleTuned);

// POST /api/attempt-review — Model B v3 whole-attempt review.
// Body: { command, startPosture, targetPosture, frames: [{ tMs, imageBase64, mimeType }] }
// The phone's verdict is NOT sent: v3 judges independently; agreement is
// computed by the app. Returns { status, reviewVerdict, coachingNote, ... }.
const ATTEMPT_COMMANDS = new Set(["SIT", "DOWN", "STAY"]);
const MAX_ATTEMPT_BYTES = 4 * 1024 * 1024;

function readAttempt(req) {
  const body = req.body || {};
  const command = String(body.command || "").toUpperCase();
  if (!ATTEMPT_COMMANDS.has(command)) throw new Error("unsupported command for attempt review");
  const startPosture = String(body.startPosture || "").trim();
  const targetPosture = String(body.targetPosture || "").trim();
  if (!startPosture || !targetPosture) throw new Error("startPosture and targetPosture are required");
  const frames = body.frames;
  if (!Array.isArray(frames) || frames.length < 6 || frames.length > 15)
    throw new Error("frames must contain 6 to 15 entries");
  let total = 0, prevT = -1;
  const clean = frames.map((f, i) => {
    const tMs = Number(f.tMs);
    if (!Number.isFinite(tMs) || tMs < 0 || tMs < prevT) throw new Error("frame timestamps must be monotonic");
    prevT = tMs;
    let b64 = String(f.imageBase64 || "");
    const dataUri = b64.match(/^data:[^;]+;base64,(.+)$/s);
    if (dataUri) b64 = dataUri[1];
    if (!b64) throw new Error(`frame ${i} missing imageBase64`);
    total += Math.floor(b64.length * 3 / 4);
    const mimeType = f.mimeType || "image/jpeg";
    if (!["image/jpeg", "image/png", "image/webp"].includes(mimeType)) throw new Error("unsupported mimeType");
    return { tMs, imageBase64: b64, mimeType };
  });
  if (total > MAX_ATTEMPT_BYTES) throw new Error("attempt frames exceed 4 MiB");
  return { command, startPosture, targetPosture, frames: clean };
}

function attemptPrompt({ command, startPosture, targetPosture }) {
  // Exact training prompt (attempts-youtube JSONL). Do not improvise a new contract.
  return "These frames are sampled at 1 frame per second from one dog training attempt, in order. " +
    `Command: ${command}. Start posture: ${startPosture}. Target posture: ${targetPosture}. ` +
    "Judge the attempt from the frames. Reply with the verdict (SUCCESS, EARLY_BREAK, or UNCERTAIN), " +
    "the time the dog reached the target posture in seconds (or 'never'), and one line of coaching advice.";
}

function parseAttemptReply(text) {
  const t = String(text || "");
  // Anchored to the trained "Verdict: X" shape, tolerant of markdown and
  // spacing variants. Never a free-floating search for a verdict word.
  const m = t.match(/verdict(?:\s+is)?[^A-Za-z0-9]{0,6}(SUCCESS|EARLY[_\s]BREAK|UNCERTAIN)/i);
  if (!m) return null;
  const verdict = m[1].toUpperCase().replace(/\s/, "_");
  const c = t.match(/\b(?:coaching(?:\s+advice)?|advice|tip)[^A-Za-z0-9]{0,6}([^\n]+)/i);
  return { reviewVerdict: verdict, coachingNote: c ? c[1].replace(/^\*+\s*/, "").replace(/\*+$/, "").trim() : "" };
}

async function handleAttemptReview(req, res) {
  const t0 = Date.now();
  try {
    if (!attemptEnabled) return res.json({ status: "UNAVAILABLE", error: "attempt review disabled", mock: false });
    const input = readAttempt(req);
    if (mockMode) return res.json({ status: "OK", reviewVerdict: "UNCERTAIN", coachingNote: "[MOCK] not a model review", frameCount: input.frames.length, latencyMs: 0, modelVersion: "B-v3", mock: true });
    const parts = input.frames.map(f => ({ inlineData: { mimeType: f.mimeType, data: f.imageBase64 } }));
    parts.push({ text: attemptPrompt(input) });
    const call = attemptAI.models.generateContent({
      model: attemptEndpoint,
      contents: [{ role: "user", parts }],
      config: { temperature: 0, maxOutputTokens: 2048 },
    });
    const result = await Promise.race([
      call,
      new Promise((_, reject) => setTimeout(() => reject(new Error("attempt review timed out after 30s")), 30000)),
    ]);
    const rawText = result.text || "";
    const parsed = parseAttemptReply(rawText);
    if (!parsed) return res.json({ status: "UNAVAILABLE", error: "unparseable model reply", rawReply: rawText.slice(0, 500), frameCount: input.frames.length, latencyMs: Date.now() - t0, modelVersion: "B-v3", mock: false });
    res.json({
      status: "OK",
      reviewVerdict: parsed.reviewVerdict,
      coachingNote: parsed.coachingNote,
      rawReply: rawText.slice(0, 500),
      frameCount: input.frames.length,
      latencyMs: Date.now() - t0,
      modelVersion: "B-v3",
      endpointId: attemptEndpoint.split("/").pop(),
      mock: false,
    });
  } catch (err) {
    console.error("attempt-review error", err);
    res.status(400).json({ status: "UNAVAILABLE", error: err.message || "attempt review failed", mock: false });
  }
}

app.post("/api/attempt-review", handleAttemptReview);

app.get("/health", (_req, res) => res.json({
  status: "ok",
  mockMode,
  baseConfigured: true,
  baseModel,
  baseVia,
  tunedConfigured: Boolean(tunedEndpoint),
  tunedEndpoint: tunedEndpoint ? "set" : "not set",
  tunedLocation,
  attemptReviewConfigured: attemptEnabled && Boolean(attemptEndpoint),
  attemptEndpointId: attemptEndpoint ? attemptEndpoint.split("/").pop() : "not set",
}));

const __dirname = path.dirname(fileURLToPath(import.meta.url));
app.use(express.static(path.join(__dirname, "public")));

const port = Number(process.env.PORT || 8080);
app.listen(port, "0.0.0.0", () => console.log(`cs663-gemini-service listening on ${port} (mockMode=${mockMode})`));
