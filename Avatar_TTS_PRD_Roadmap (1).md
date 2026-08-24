# Avatar TTS — Product Requirements Document & Roadmap

## 1. Overview

**Project**: Avatar TTS
**Purpose**: A pipeline that converts Bengali text (sourced from scanned literature via OCR) into speech, with a testing environment to evaluate multiple TTS models — both API-hosted and locally-run — before committing to one for production/avatar use.

**Status of components**:
| Module | Status |
|---|---|
| OCR → digitized Bengali text | ✅ Done |
| Streamlit frontend for model testing | 🔲 To build (this PRD) |
| Model abstraction layer (API + local) | 🔲 To build |
| Evaluation / comparison framework | 🔲 To build |
| Avatar / lip-sync integration | 🔲 Future, out of scope for this phase |

**Problem statement**: Bengali has few production-grade, low-latency, natural-sounding TTS options compared to English. The team needs a fast way to plug in candidate models (cloud APIs or self-hosted checkpoints), feed them the same OCR'd text, and compare output quality, latency, and cost side by side — without rewriting integration code for every new model tried.

---

## 2. Goals & non-goals

**Goals**
- Single Streamlit app where a user pastes/uploads Bengali text (or pulls it from the OCR module output) and generates audio from any connected model.
- Support both **API-based** models (e.g. cloud TTS providers) and **locally-hosted** models (e.g. self-run checkpoints on GPU/CPU) behind one consistent interface.
- Enable **side-by-side comparison**: same text, multiple models, play/download all outputs, and log objective + subjective metrics.
- Make adding a new model a config change, not a code rewrite.
- Persist results (audio + metrics) so model choices are auditable later.

**Non-goals (this phase)**
- Avatar rendering / lip-sync / video generation.
- Fine-tuning or training new TTS models.
- Multi-user auth, deployment to production infra, or public hosting.
- Real-time/streaming TTS (batch generation is fine for now).

---

## 3. Users

- **Primary**: You (the researcher/engineer) — testing and benchmarking Bengali TTS models.
- **Secondary** (later): Collaborators who want to listen to samples and vote/rate without touching code.

---

## 4. Functional requirements

### 4.1 Text input
- Manual text box for pasting Bengali text.
- File upload (.txt) for longer passages.
- Optional: pull directly from the existing OCR module's output (if it writes to a known path/DB).
- Basic text normalization (whitespace, punctuation cleanup) before sending to models.

### 4.2 Model selection & abstraction layer
- A registry (e.g. a YAML/JSON config or Python dict) listing each model with: `name`, `type` (`api` | `local`), `endpoint/checkpoint path`, `auth/key ref`, `supported language codes`, `default params` (speed, pitch, voice).
- A common adapter interface, e.g.:
  ```
  class TTSAdapter:
      def synthesize(text: str, **params) -> AudioResult
  ```
  with one concrete adapter per model (`APIAdapter`, `LocalAdapter`), so the UI never talks to a model directly.
- UI lets the user multi-select models to run the same text through in one click.

### 4.3 Generation & playback
- Trigger generation for one or all selected models.
- Show progress/status per model (queued/running/done/error) — local models can be slow, API calls can fail/rate-limit, so per-model state matters.
- Inline audio player per result; download button per clip.
- Graceful error handling: if one model fails (bad API key, missing local weights), others still complete.

### 4.4 Comparison & evaluation
- Side-by-side layout: text prompt at top, one row/card per model with audio player + metrics.
- Auto-logged metrics: latency (time to first byte / total), audio duration, estimated cost (for paid APIs), model name/version.
- Manual/subjective scoring: simple rating (e.g. 1–5) per clip for naturalness/pronunciation, stored alongside the auto metrics.
- Export comparison results (CSV/JSON) for later analysis.

### 4.5 Persistence
- Store generated audio files + a metadata log (SQLite or flat CSV/JSON is enough at this scale) so past runs aren't lost.

---

## 5. Non-functional requirements

- **Extensibility**: adding a model = adding a config entry + (if needed) a thin adapter — should not require touching the Streamlit UI code.
- **Resilience**: one model's failure/timeout must not block others or crash the app.
- **Local model support**: must run on whatever local GPU/CPU is available; clearly surface if a local model needs resources that aren't available.
- **Secrets handling**: API keys via environment variables / `.env`, never hardcoded or logged.
- **Bengali-specific correctness**: verify Unicode handling (Bengali script), sentence segmentation, and number/date reading are not silently mangled between OCR output and TTS input.

---

## 6. Architecture

*(see the diagram above)*

- **OCR module** (done) → outputs digitized Bengali text → **text corpus**.
- **Streamlit frontend**: input, model selection, run controls, comparison view.
- **Model abstraction layer**: routes requests to either **API models** (cloud providers) or **local models** (self-hosted checkpoints), via a shared adapter interface.
- **Results store**: audio files + metrics/logs (latency, cost, quality ratings).
- **Avatar/lip-sync**: explicitly deferred — the architecture leaves a clean seam (audio output) for it to plug into later.

---

## 7. Roadmap

| Phase | Focus | Key deliverables |
|---|---|---|
| **Phase 0** ✅ | OCR pipeline | Bengali OCR → clean digitized text (done) |
| **Phase 1** | Foundations | Model registry/config schema; `TTSAdapter` interface; project skeleton (folders, env, requirements) |
| **Phase 2** | First local model integration | One local Bengali/multilingual TTS model (e.g. Coqui/VITS-based) wired through the adapter, CLI-testable before any UI |
| **Phase 3** | First API model integration | One cloud TTS API with Bengali support wired through the adapter; secrets/config handling in place |
| **Phase 4** | Streamlit MVP | Text input, single-model selection, generate, play, download — the minimum usable app |
| **Phase 5** | Multi-model comparison | Multi-select, parallel/sequential generation, side-by-side results grid, per-model status handling |
| **Phase 6** | Evaluation layer | Auto-logged metrics (latency, cost, duration), manual rating widget, export to CSV/JSON |
| **Phase 7** | Persistence & polish | SQLite/log store for run history, error handling hardening, basic caching to avoid re-generating identical requests |
| **Phase 8** | Expand model coverage | Add remaining candidate models (more API providers, more local checkpoints), document integration steps for future models |
| **Phase 9** (future) | Avatar integration | Hand off best-performing model's audio output to lip-sync/avatar rendering pipeline |

**Suggested near-term order**: Phase 1 → 2 → 4 (get one local model working end-to-end in the simplest possible UI before adding comparison complexity) → 3 → 5 → 6 → 7 → 8.

---

## 8. Open questions to resolve early

- Which local Bengali TTS checkpoints are actually usable today (license, quality, compute needs)? Worth a short survey before Phase 2.
- Which cloud providers support Bengali well enough to be worth the API cost?
- Where does OCR output land (file, DB, queue) — so the frontend can pull it automatically instead of copy-paste?
- Local inference: CPU-only, or is GPU available? This affects which local models are even feasible to test.
- Evaluation criteria: what matters most for the eventual avatar use case — naturalness, pronunciation accuracy on proper nouns, latency, or cost? This should shape the rating rubric in Phase 6.

---

## 9. Success criteria for this phase

- At least 2 local models and 2 API models integrated and runnable from the same UI.
- A user can go from raw Bengali text → generated audio from N models → a comparison view with metrics in under a few minutes, with zero code changes needed to add a new model going forward.
