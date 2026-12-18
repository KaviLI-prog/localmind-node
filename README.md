# LocalMind Node
Private AI for Pi Nodes: detect hardware → recommend a local LLM (Smooth / Balanced / Max Quality) → one-click config → chat on-device. No data leaves the computer.

Run: `cd app && python3 server.py` → http://127.0.0.1:8787
Docker: `docker build -t localmind-node . && docker run -p 8787:8787 localmind-node`
Tests: `python3 tests/test_core.py`
Pi Next Hackathon SoloHost entry; see 规则核实与18天排期.md

## v0.2 (2026-12-18)
- Document Q&A (`app/rag.py`): paste/upload .txt/.md → in-memory TF-IDF/BM25 index → cited answers via local Ollama, extractive fallback offline. API: `POST /api/docs/add`, `POST /api/docs/ask`, `GET /api/docs`. Tests: `python3 tests/test_rag.py` (5/5).
- GHCR: `.github/workflows/docker-publish.yml` builds multi-arch public image on push to main / tag; Dockerfile hardened (non-root, healthcheck, OCI labels).
- SoloHost: `solohost/docker-compose.yml` (read-only, no-new-privileges) + `config_options.yml` — replace OWNER after first push, run official validator.
- Docs: `docs/demo-script.md` (3-min shot list), `docs/privacy-policy.md`, `docs/submission-copy.md`.

## v0.3 (2026-12-18) — win-rate upgrades
- AI Readiness Score 0-100 + grade + copy-to-share (community hook; 150k/200k pool is Community Engagement: real users/retention/traction).
- Persistent local document library (LOCALMIND_DATA_DIR, on-device only, POST /api/docs/clear to delete) + GET /api/status runtime check + prompt chips.
- Assets: assets/logo-1024.png, assets/preview-1920x1080.png.
- Strategy: docs/获奖率提升计划-2026-12-18.md, docs/community-plan.md, docs/midpoint-pack.md.
