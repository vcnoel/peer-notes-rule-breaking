# Concurrency and observed RU-rate windows

**Owner-approved 2026-10-10.** This supersedes the one-GPU-job-at-a-time rule. At most three GPU jobs may run concurrently, with at most eight H100s allocated in total. All existing per-track caps remain unchanged; the separately approved Next post-read capture has its own six-H100-hour cap. No other cap increases or transfers are authorized.

For each measurement window record the observed RU balance at both endpoints, observation source and timestamps, and total H100-hours consumed by all running jobs within that window. Rate = balance drop divided by that total. Prorate jobs that start or finish within a window from actual observed allocation timings and GPU counts. Do not divide a multi-job balance drop by only one job's hours. Distinguish measured allocation time and exact billed time; do not claim a billing reconciliation if the necessary provider evidence is unavailable. CPU, storage and agent charges may contribute to the balance drop, so this is an observed account-burn rate per H100-hour, not a pure hardware tariff.

Before each new GPU launch evaluate exactly the owner's reserve test:

balance - rate * (remaining caps of running jobs + new job cap) >= 300 RU.

Record balance, rate, each remaining job reservation, the new reservation, units, calculation and observation age at every launch and completion. Maintain cumulative per-track consumption separately; multiple reservations within a track must fit its remaining authorized cap. An old owner-reported balance is not a current reading, and an unavailable rate is not zero. Stop and report rather than launching on an unevaluated reserve calculation. Preserve the owner's earlier first-calibration authorization where applicable; do not invent a numerical rate or new spending exception.

Track 3's 120-board wave-one grid and 60-H100-hour cap are reaffirmed. Start when forecasts/native integration and the resource check are ready. At a cap report completed, partial and unstarted cells without changing fan-outs, population size, generations or replication. The internal-readout policy remains a wave-two addition after capture validation. Track 4 CPU integrity work and registration do not require a GPU slot, but predictive test computation remains held pending integrity verification.
