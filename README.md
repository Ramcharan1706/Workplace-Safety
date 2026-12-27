# Workplace Safety AI — V2.1 Public Demo

A vision-assisted workplace PPE and machinery monitoring **prototype**. It is not
a certified safety system or a substitute for human supervision.

## Improvements

- Public access: no passwords, access codes or user-supplied workspace IDs.
- Anonymous server-side session isolation, optional report persistence and nonblocking database errors.
- Redesigned dashboard with built-in demo video, clear input selection, live progress and exportable reports.
- Bounded public demo resource usage and shared model instance.

- Canonical PPE / worker / machinery class names, including color variants and
  explicit missing-PPE classes.
- Tri-state checks: observed present, potentially missing, or unknown. Missing
  model capability, low confidence, cropped workers and conflicting evidence are
  never treated as proof of compliance. Image folder labels do not affect inference.
- Body-region and one-to-one PPE association; per-camera IoU track IDs.
- Image-space machinery proximity flags, including overlapping boxes. Danger
  remains active when PPE verification is unavailable. Distance is normalized by
  frame diagonal (not a physical or calibrated distance).
- Separate worker-track counts, person observations, check coverage, confirmed
  compliance and new incidents. Incidents are deduplicated until a known rule clears
  or the track expires.
- Browser live WebRTC camera, snapshots, local webcam, one or multiple uploaded
  video files, and uploaded/sample images. Video files stop at EOF; temporary files
  and captures are cleaned up. Multiple file feeds are processed sequentially,
  not synchronized real-world CCTV.
- Neon PostgreSQL session and incident history with transactional, idempotent saves,
  parameterized queries, scoped access, CSV exports and a retry flow.
- Local SQLite storage when no database URL is configured. A failed Neon save
  is shown to the user and not silently redirected to a different database.
- Regression tests and a GitHub Actions workflow.

## Setup

Python 3.12 is recommended. Use a clean virtual environment.

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run main.py
```

### 1. Model weights

The application prefers `models/ppe.pt`, otherwise uses the original
`yolov8n.pt` in the repository. The generic weights cannot verify dedicated PPE
classes. The model capability panel shows unavailable checks; Unknown is
reported instead of falsely marking them compliant.

Train/evaluate a PPE detector using [training/README.md](training/README.md).
Use a trusted local .pt file configured by `WPS_YOLO_MODEL`. Only load model
weights from an authorized, trusted source.

### 2. Optional Neon database

No sign-in, workspace identifier or access code is required for the app.

1. Create a Neon PostgreSQL project/database in your own account.
2. Get your **pooled connection string**, with TLS and channel binding enabled.
3. Copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` (ignored
   by Git). Uncomment DATABASE_URL and replace the example URI with your private connection string.
   Or set equivalent environment variables; .env.example is a template, not
   automatically loaded.

```toml
DATABASE_URL = "postgresql://USER:PASSWORD@NEON-POOLER-HOST/DB?sslmode=require&channel_binding=require"
# Optional, if you have actual PPE-trained weights:
# WPS_YOLO_MODEL = "models/ppe.pt"
```

For stronger certificate verification, use a Neon-supported verified TLS
configuration (see [Neon secure connections](https://neon.com/docs/connect/connect-securely)).
Never commit actual credentials, even on a private repository. Rotate any
credentials accidentally exposed. Configure equivalent secrets on hosted Streamlit.

4. Start the app, select an input, and optionally select **Save report metadata to database**.
   The version-1 schema is initialized with idempotent SQL. The database role
   needs permission to create the schema tables/indexes on first use and write/read
   them afterwards. You can also run [001_neon.sql](storage/migrations/001_neon.sql)
   in the Neon SQL editor before deployment.
5. Finish an analysis, check the save status and refresh **Saved history** within the current tab.

Database tables:
- wps_monitoring_sessions: source, model, timestamps and JSONB summary per session.
- wps_violation_events: timestamped, deduplicated incidents with rule IDs,
  track IDs, reason, confidence and optional score.

No raw camera frames, faces or videos are stored in the database. It stores
metadata, not worker identities. Configure data retention before use with people.
Each browser tab gets its own opaque server-generated history scope. The legacy
database column named workspace_id remains an internal database key for
compatibility; it is never a setting or input. Previously saved shared-workspace
records remain untouched and are not exposed in the public app.

Without DATABASE_URL, analysis works immediately, using current-tab memory;
visitors can optionally save metadata to local SQLite. Streamlit Cloud local
disk is not a durable persistence guarantee. A configured but unreachable
Neon connection only prevents saving/retrieving metadata; monitoring and
downloads still work. Saved records are retained in Neon for the owner,
but anonymous visitors cannot retrieve them from a new browser session.
Export reports before closing the tab. Set a retention policy in the database
before collecting real workplace footage. For cross-device history and team
access, implement real per-user authentication rather than a shared access code.

### 3. Browser video

Use localhost or HTTPS with camera permission. Hosted networks may require your
own TURN ICE server; set WPS_ICE_SERVERS as a JSON list of server objects in secrets.
Choose Browser live camera, prepare it, start the component, then stop the camera
and finish/save. Media processing ends at the configured duration. Sound alerts
depend on browser autoplay permission. Camera snapshots and video upload are
alternatives.

Sessions are saved only if the visitor opts in, after analysis. Failed saves can
be retried from Saved history; other analyses are not blocked. Pending reports
remain in the current tab and can be lost on app/browser restart.

### 4. Public demo limits

The default input is the bundled demo video when available. Browser live camera,
camera snapshot and uploaded files are alternatives. Local-host camera access
is disabled by default; enable WPS_ENABLE_LOCAL_CAMERA=1 only on a trusted
local machine. The app limits video uploads to 30 MB per file / 60 MB aggregate
(up to three), photos to 5 MB each (up to 12), longest inference dimension to
960 px, each run to 90 seconds and 240 processed frames, and persisted incident
detail to 1,000 rows. Summary counts include incidents whose detail exceeded
the limit. These are prototype resource protections, not a complete abuse
prevention or production security solution.

### 5. Streamlit Community Cloud

Use the existing application connected to the repository's main branch, main.py,
and Python 3.12. Push the V2.1 files and allow Streamlit to rebuild. Under Settings
→ Secrets, keep DATABASE_URL if you have Neon configured; otherwise use the app
without it. Remove old WPS_ACCESS_CODE and WPS_WORKSPACE_ID settings (the new
code ignores them). The default bundled model is yolov8n.pt. Only set
WPS_YOLO_MODEL to models/ppe.pt after placing verified weights at that path.
No new Streamlit application or domain is needed.

See [IMPROVEMENTS.md](IMPROVEMENTS.md) for the plan and [REPOSITORY_REVIEW.md](REPOSITORY_REVIEW.md)
for proposed cleanup. The public update deletes no files.

## Analytics

Observed compliance = observed safe assessments / all person observations,
including unknown observations, with N/A when all are unknown. Full-check coverage
measures observations with all three checks available. Individual PPE rates use
known checks and report their coverage alongside. Workers are **estimated track
IDs**, not unique real people; the simple IoU tracker can switch IDs or create new
ones under occlusion or fast movement. Event counts are new potential incidents,
not frame counts. Compare equivalent sessions, not raw totals across different
durations and inputs. Scores are N/A when any required check is unknown. Evidence confidence is the minimum
of the person confidence and associated PPE evidence confidences; it is not a calibrated
probability of safety. Absence of a detection does not prove absence in the real world.

## Tests

```bash
python -m compileall -q core analytics storage video ui main.py training
python -m unittest discover -s tests -v
```

For an optional live-Neon integration test, set WPS_TEST_DATABASE_URL to a
dedicated, disposable PostgreSQL database using secure Neon connection parameters.
The test initializes the schema, checks transaction replay and scoped history,
then deletes its own test rows. Do not use a production database.

The regression suite uses synthetic detections and SQLite to validate rules and
storage without requiring model weights. The live camera and actual detection model
must be tested separately; no accuracy or uptime guarantees are made.

## Remaining work before real-world deployment

- Train validated PPE weights and benchmark with independent recordings.
- Validate camera zones or calibrated physical distances rather than using pixel geometry.
- Replace the lightweight tracker with a validated multi-object tracker (e.g. ByteTrack) if necessary.
- Add robust authentication, per-site permissions, access auditing, persistent event queues,
  retention controls, and tested monitoring failure alarms.
- Evaluate CPU/GPU throughput, camera reconnect behavior, and deployment dependencies.

## Repository hygiene

Generated caches, logs, secrets, trained caches and local DB files are excluded
from future tracking by .gitignore. If already tracked in an older checkout,
review and untrack generated artifacts (without deleting local files):

```bash
git rm -r --cached --ignore-unmatch __pycache__ core/__pycache__ analytics/__pycache__ alerts/__pycache__ storage/__pycache__ video/__pycache__ ui/__pycache__ results models/X.npy models/Y.npy
```

Keep the original sample data and authorized model weights separately from application updates.
