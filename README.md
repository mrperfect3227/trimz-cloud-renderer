# Trimz Cloud Renderer

Stateless GitHub Actions worker for merging, vocal-isolating, subtitling, and rendering vertical 9:16 video compilations.

- Runs on `ubuntu-latest` via `workflow_dispatch` (`run_id`).
- Downloads `job_bundle.zip` from the ephemeral release `run-<run_id>`, processes the video, and uploads `render-output-<run_id>`.
- Contains no credentials, tokens, or account-specific configuration.
