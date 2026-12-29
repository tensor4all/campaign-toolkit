# Standalone campaign records

Each directory here is one standalone measurement campaign that is not a crate benchmark repository.
A record directory carries `run.yaml` (run manifest: measured revisions, host, Slurm job ids, protocol),
`REPORT.md` (human-readable tables and verdicts), and `rows/` (raw per-row CSV/JSON evidence).
Each `run.yaml` is validated against `schemas/standalone-campaign-record.schema.json` by
`tests/test_standalone_campaign_records.py` (it is not a `validate_run` manifest).
