# Monitoring & Reliability Guide — TamilVoice AI

## Health & Readiness Endpoints
- **`GET /api/health`**: Returns `status`, `asr_model`, `asr_loaded`, `translation_model`, `translation_loaded`, `device`, `compute_type`, `max_upload_mb`, and `max_duration_sec`.
- **Docker `HEALTHCHECK`**: Polls `/api/health` every 30s (`timeout=5s`, `retries=3`).

## Logging & Privacy
- Application logs record `request_id`, `duration_sec`, `processing_time_sec`, and `strategy` without logging raw Tamil transcripts, English translations, or user filenames.
- No paid APM or external log-shipping services are used.
