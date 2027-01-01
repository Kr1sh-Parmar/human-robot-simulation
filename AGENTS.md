# HRC Lab Studio project instructions

Before development, read PLAN.md and STATUS.md. This is the separate 2.0 research simulator. Preserve ../hrc-lab as the v1.0 reference unless the user separately requests changes.

- Follow phase and batch structure in PLAN.md. Deliver coherent, tested functionality.
- **Update STATUS.md after every work batch**, including interrupted/partial work. Update current snapshot, phase table, counts, blockers and next eligible batch. Append dated history showing actual changed paths, verification evidence, decisions and limitations. Preserve earlier history.
- Distinguish implemented, tested, validated and pending. Mark verified only after relevant acceptance criteria pass. Never count mocked UI, skipped tests or placeholders as verified.
- Keep PLAN.md current with meaningful changes. Record rationale and user-approved scope changes. Proceed with routine engineering choices autonomously.
- Preserve modular interfaces, model registry, versioned config and replaceability. Decision, authority, human, prediction and learning models must be independently swappable.
- Keep true physical/latent state, permitted observations, beliefs and private random draws isolated. Policies use permitted observations and predictions. Record candidate scores and rejection reasons.
- Use a single authoritative physics kernel for rendered and headless runs. Require actual physical/task postconditions for completion. Enforce feasibility and simulated safety independent of reward.
- Use documented public empirical data and asset licenses. Label synthetic assumptions; prevent leakage, retain failed trials and avoid overclaiming validation.
- Record commands, actual test results, runtime/model versions, seeds, artifacts and limitations. Keep bulky generated output separate from source.
- Prefer proven libraries, clear interfaces and features relevant to the research. Final release requires mandatory gates verified or expressly disclosed as pending.
