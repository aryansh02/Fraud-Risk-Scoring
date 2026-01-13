# Business Risk Policy

This project outputs a calibrated fraud probability (`p_cal`), a risk score (0–100), and a decision band.

## Outputs

- **p_cal**: calibrated probability that the transaction is fraudulent.
- **Risk score (0–100)**: percentile ranking of raw model risk (used for ranking and triage, not a probability).
- **Decision**: APPROVE / REVIEW / BLOCK.

## Decision Bands

- **APPROVE**: p_cal < t_review
- **REVIEW**: t_review ≤ p_cal < t_block
- **BLOCK**: p_cal ≥ t_block

Thresholds are learned on validation data to:

- keep review volume under a configured cap
- meet a configured precision target for BLOCK

## Operational Guidance

- **APPROVE**: allow transaction through.
- **REVIEW**: send to manual review queue with explanation.
- **BLOCK**: auto-decline / hold; send alert.

## Notes

- Risk score is designed for ranking within a population. It is stable across monotonic probability transformations.
- Calibrated probability is used for threshold-based decisions.
