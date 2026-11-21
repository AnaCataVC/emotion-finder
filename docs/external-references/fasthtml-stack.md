> **Created:** 2026-09-04
> **Last Updated:** 2026-11-21

# FastHTML Stack Research & Vercel Serverless Invariants

## Key Findings
- FastHTML v0.14.x (pre-1.0, pin exact versions)
- Built on Starlette/ASGI, native HTMX integration, PicoCSS default
- **Vercel: Officially supported** (ASGI auto-detection, templates exist)
- Vercel limits: 500MB uncompressed, 300s timeout, 1024MB memory
- Single-file `main.py` is idiomatic for small apps
- Model loading: global scope singleton caching pattern in `inference.py` for persistent execution across warm microVMs.
- **Benchmarked Cold Starts**: **<1.5s cold starts** and **<5ms warm inference** using lightweight, joblib-compressed scikit-learn pipelines (~27 KB).

## Vercel Serverless Deployment Invariants
1. **Dual-Manifest Conflict Prevention (`pyproject.toml` vs. `requirements.txt`):**
   - Vercel's `uv`-based Python builder prioritizes `pyproject.toml` over `requirements.txt` when both files are present in the build context (`vercel/vercel#14041`).
   - If `pyproject.toml` is used only for tool configuration (`[tool.pytest]`, `[tool.ruff]`) without a `[project].dependencies` list or `uv.lock`, Vercel resolves zero dependencies and fails at runtime with `500 FUNCTION_INVOCATION_FAILED` (`ModuleNotFoundError: No module named 'fasthtml'`).
   - **Invariant:** Always keep `[project].dependencies` in `pyproject.toml` synchronized with `requirements.txt`, AND exclude `pyproject.toml` in `.vercelignore` so Vercel installs strictly from `requirements.txt`.
2. **Read-Only Filesystem & Cold-Start Safety (`VERCEL=1`):**
   - The Vercel serverless filesystem is read-only outside `/tmp`.
   - Runtime initialization in `main.py` passes an explicit `secret_key` to `fast_app()` (avoiding `.sesskey` file writes), `feedback_store.py` falls back to `NullFeedbackStore` when Turso is unconfigured, and `emotion_matcher.py` skips runtime `nltk.download()` network/disk calls when `VERCEL` is set in the environment.

## Related References
- [ML Emotion Pipeline Architecture](ml-emotion-pipeline.md)
- [Dialectal Idioms & Affective Mapping](dialectal-idioms-affective-mapping.md)
- [Adversarial Audit & Robustness Learnings](../learning/adversarial-audit-lessons.md)

## Sources
- https://docs.fastht.ml/
- https://github.com/AnswerDotAI/fasthtml
- https://vercel.com/templates/python/fasthtml-boilerplate
