# Asset and empirical data provenance

Reviewed and acquired 2026-12-18. This ledger supports Phase 0C; physical model validation belongs to Phases 2–3, and human model calibration belongs to Phase 4. No item here establishes industrial safety or real-world human-state validity by itself.

## 1. Robot reference and asset selection

**Selected robot model:** Franka Emika Panda (FER), using the Google DeepMind MuJoCo Menagerie model. The model is derived from Franka's public robot description. It uses detailed visual meshes, convex collision geometry, documented inertial parameters, an articulated 7-axis arm, coupled gripper fingers, and position-controlled actuators. It is a simplified simulator model, not a validated digital twin. Use the FER specification for this model; Franka Research 3 has different limits and must not be substituted without changing the asset and reference.

| Record | Evidence |
|---|---|
| Upstream repository | https://github.com/google-deepmind/mujoco_menagerie |
| Model directory | https://github.com/google-deepmind/mujoco_menagerie/tree/c78175e250ba36b0c131b8886bdce64eb77bb22a/franka_emika_panda |
| Pinned commit | c78175e250ba36b0c131b8886bdce64eb77bb22a |
| Model tree object | 386f680ac533760a49cb91933345949ad186b4c7 |
| Model-specific license | Apache-2.0, included as assets/robots/franka_emika_panda/LICENSE; see model README, not repository-wide license alone. |
| Acquisition | Successful shallow sparse Git clone; original directory copied unchanged from checked-out commit. |
| Local assets | assets/robots/franka_emika_panda (80 files; 37,488,441 bytes) |
| Integrity manifest | assets/robots/franka_emika_panda.manifest.json with SHA-256 per file, pinned commit, subtree and license |
| Runtime | Upstream README requires MuJoCo 2.3.3 or later; compatibility against selected installed version still requires runtime test. |

Keep the upstream directory unmodified and preserve its license, source attribution, file notices and copyright statements when distributed. Put any modified scene or robot adapter in a separate directory and document its origin and changes; do not overwrite these source files. The project owns its custom workcell primitives and human surrogate geometry unless a new third-party asset is recorded separately. Third-party screenshots, textures, fonts or meshes without an explicit redistribution license are excluded.

### FER mechanical references

Official control interface: https://frankarobotics.github.io/docs/robot_specifications.html#limits-for-franka-emika-robot-fer . Manufacturer Panda datasheet (hosted by a distributor): https://www.generationrobots.com/media/panda-franka-emika-datasheet.pdf . Nominal arm payload 3 kg, maximum reach 0.855 m, seven articulated revolute joints. Treat reach as an outer envelope; actual workspace, collision-safe access and payload capacity vary with fixture placement, pose and gripper.

| Joint | Allowed angle (rad) | Velocity magnitude (rad/s) | Acceleration magnitude (rad/s²) | Torque magnitude (Nm) |
|---|---:|---:|---:|---:|
| 1 | [-2.8973, 2.8973] | 2.175 | 15 | 87 |
| 2 | [-1.7628, 1.7628] | 2.175 | 7.5 | 87 |
| 3 | [-2.8973, 2.8973] | 2.175 | 10 | 87 |
| 4 | [-3.0718, -0.0698] | 2.175 | 12.5 | 87 |
| 5 | [-2.8973, 2.8973] | 2.610 | 15 | 12 |
| 6 | [-0.0175, 3.7525] | 2.610 | 20 | 12 |
| 7 | [-2.8973, 2.8973] | 2.610 | 20 | 12 |

The local panda.xml joint angle ranges and actuator force ranges match the table on static inspection. The fingers each have 0–0.04 m slide range and are linked by an equality constraint and split tendon. The control adapter must enforce velocity, acceleration and appropriate position goals explicitly; the position-controlled model does not itself demonstrate adherence to physical robot controller speed/acceleration limits. Verify FK, dynamic tracking, clearances, collision geometry, grasp/contact behaviour and nominal test payloads in Phase 3. Torque and contact outputs are simulation outputs with model-specific accuracy limits.

## 2. Primary publicly available empirical calibration data

**Lago Alvarez, Angela (2025), Dataset of Workers Operation Durations in Assembly Tasks.** Version-specific DOI https://doi.org/10.5281/zenodo.15340717; concept DOI https://doi.org/10.5281/zenodo.15340716; record https://zenodo.org/records/15340717 . Data note: Lago Alvarez et al. (2025), https://doi.org/10.12688/openreseurope.20530.1 (https://ore.eu/article/view/962). Anonymized timestamp annotations from four workers in manual and collaborative factory workstations. These are real-world observations from a hood testing/labelling station, not our simulated assembly cell.

- Record API fetched directly (200 application/json); metadata license ID cc-by-4.0 independently agreed with article's data availability statement. License https://creativecommons.org/licenses/by/4.0/.
- All eight CSV files were retrieved directly using each record's file content link. File sizes and upstream MD5 matched. Raw files preserved in data/public/lago_alvarez_2025; original record snapshot zenodo-record.json and SHA-256 manifest.json alongside them. Attribute creator, source DOI, license and describe transformations in every redistributed derivative.
- CSVs use semicolon separators and dot-separated timestamps interpreted as hours.minutes.seconds. Read actual column headers. Manual files use Stop (the data paper describes End); MW1–3 include extra empty columns. Preserve order and workers. Timestamps reset across sessions; do not sort by timestamp across the entire file or treat adjacent session rows as consecutive.

| File | Raw CSV records | Complete records (all required timestamps) | Rows with a timestamp decreasing inside a record |
|---|---:|---:|---:|
| CW1.csv | 196 | 196 | 61 |
| CW2.csv | 286 | 286 | 5 |
| CW3.csv | 240 | 240 | 2 |
| CW4.csv | 184 | 184 | 5 |
| MW1.csv | 286 | 283 | 0 |
| MW2.csv | 286 | 199 | 1 |
| MW3.csv | 286 | 220 | 0 |
| MW4.csv | 220 | 212 | 0 |

These are raw record counts, not independent experimental samples. A decreasing intrarow time indicates a potential annotation or overlap ambiguity; examine the relevant operation timestamps for a particular derived feature rather than silently discarding all rows. Blank manual padding records contain no usable duration. Timestamp resets occur within files, so session grouping may require an explicit conservative definition and sensitivity check.

### Planned use and restrictions

1. Fit worker-level timing and uncertainty models from public operation intervals, preserving worker/file IDs and original row indexing. Report separate station categories. Estimation from manual tasks and collaborative tasks may require different distributions.
2. The v1 timing proxy is R1 start minus Grab, not a pure human task duration. It may include waiting. Recomputed all 906 ordered rows directly from the eight downloaded source CSV files; these exactly matched v1 intervals.csv. Three negative values need a declared exclusion for that feature, yielding 903 nonnegative values. Do not silently use this proxy as pure grasp time or all human task time in a new task design.
3. Hold out workers, and use chronological ordering for within-worker prediction. Use leave-one-worker-out evaluation where appropriate and acknowledge the small four-worker sample and task-domain mismatch. Replay offsets from the same worker are correlated. All data transformations, exclusions, source rows, units, fitted parameters and model versions need to be reproducible.
4. Fatigue, cognitive workload, leadership preference, trust and task error probability are not directly measured in these timestamp files. They remain clearly labelled synthetic latent states/parameters unless validated against appropriate separate evidence. Do not infer human task error counts solely from timing anomalies.

## 3. Additional public candidate datasets (metadata confirmed)

Candidate metadata snapshots are local and licenses verified directly using record APIs. Large research archives are not bundled by default; obtain relevant subsets when a Phase 4/7 evaluation specifically needs them, retaining manifests. Public access alone is insufficient to grant every reuse right. Do not mix candidate datasets into model fitting without a research question, data split and compatibility assessment.

| Dataset | Record and license | Potential research use | Local status/limitation |
|---|---|---|---|
| RW4T, Orlov Savko et al. (2024) | https://zenodo.org/records/10448289 ; reported record DOI https://doi.org/10.1145/3610977.3637481 ; CC BY-NC 4.0 | Workload, intent, behavior, assistance/failure responses from 20 participants in five simulated disaster-response tasks | Metadata snapshot data/public/rw4t_2024/zenodo-record.json; data 729 MB and simulator 177 MB not acquired. Noncommercial constraint; no commercial release bundling absent separate rights. Domain differs from assembly, so external exploratory validation only. |
| Handover Failure Detection | https://doi.org/10.5281/zenodo.10708763 ; CC BY 4.0 | Classification of observed handover success/failure, 589 multimodal trials split into train/validation/test | Metadata data/public/candidate-10708763.json. Full datasets >12 GB; optional 60 MB sample for pipeline check. Do not estimate production failure probabilities from experimentally selected failure examples. |
| IntelliMan adaptive shared autonomy handover | https://doi.org/10.5281/zenodo.10964013 ; CC BY 4.0. Paper https://doi.org/10.1109/RO-MAN57019.2023.10309480 | Visual/haptic signals during handover; possible observed cue model | Metadata data/public/candidate-10964013.json; 54.3 MB archive not acquired. Inspect schema and protocol before calibration. |
| Human-to-robot Handovers of Cups with Water | https://doi.org/10.5281/zenodo.7767230 ; CC BY 4.0 | Physical handover motion and signalling, potential transfer timing/trajectory comparisons | Metadata data/public/candidate-7767230.json; motion capture archive 859 MB plus large video/eye-tracking files not acquired. Different objects and task context. |

Record API URLs are https://zenodo.org/api/records/{record_id}. Use the listed public snapshots to verify licenses and asset availability, not dataset claims beyond the source description. The NC license for RW4T is a genuine limitation and this dataset is not required for base runtime or current calibration.

## 4. Verification evidence

Run from project root:

    python validation/verify_provenance.py
    python validation/verify_provenance.py --compare-v1 ../hrc-lab/intervals.csv

The verifier checks the exact Panda asset file set against the SHA-256 manifest, upstream CSV sizes/checksums, data manifest, and optional exact v1 feature reproduction. Actual result: 80 robot files matched; 8 data files matched; all 906 ordered collaborative tempo proxy values reproduced, including 3 negative values. The candidate metadata snapshots are deliberately not represented as downloaded training datasets.

## 5. Related research references

Existing local literature in ../output/research/papers can inform the design and research comparison: Petzoldt et al. (dynamic allocation in assembly); Ali et al. (trust-based heterogeneous allocation); Nikolaidis et al. (mutual adaptation); Gombolay et al. (decision authority); Faroni et al. (task/motion planning); Orlov Savko et al. (RW4T). Their published methods and experimental contexts serve as prior art, not permission to redistribute their dataset or simulation assets. Check each repository's individual license and dataset availability before reuse.
