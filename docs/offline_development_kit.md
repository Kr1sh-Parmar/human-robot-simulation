# Private Windows offline-development kit

This is a staged source-and-wheel archive for private research/development,
not a standalone executable or final industry release. A Windows x64 target
must already have CPython 3.12 and graphics drivers supporting MuJoCo/Qt.
No administrator access or global package installation is needed.

## Build
Build from an active project Windows x64 Python 3.12 venv. Populate
release/wheelhouse using standard pip from a network-capable environment:

    .\.venv\Scripts\python.exe -m pip download --only-binary=:all: --dest release/wheelhouse -r requirements-lock.txt -r requirements-gymnasium-lock.txt
    .\.venv\Scripts\python.exe tools/build_offline_release.py build --name HRC-Studio-private-20261221 --archive

The builder requires exactly one compatible pinned wheel for each dependency.
It creates a new named stage and ZIP without overwriting an existing stage
or archive. The source allowlist includes simulator code, configs, tests,
validation scripts/docs, Apache-2.0 Panda assets and licensed reference
descriptions, CC BY 4.0 timing dataset files and attribution metadata,
and bounded model artifacts. See docs/provenance.md and embedded licenses
in assets/references and individual dependency wheels. The NC-licensed
RW4T data, candidate data metadata, papers, prior native trial traces,
generated experiments, venv and caches are excluded. A few historical
tests/validation scripts require separately generated evidence; the
entire development test suite is not implied to run from this kit.

A hash manifest records each included file's SHA-256 and byte size.
Builder checks compatibility of installed target interpreter and wheel tags,
license/source provenance for bundled assets, and detects source changes
during copying. Integrity verification is not a digital signature or
independent supply-chain audit.

## Install offline on the target
1. Extract the ZIP into a fresh accessible folder. Do not run scripts
   directly inside the ZIP viewer.
2. Open that folder's Install-Offline.cmd. It uses Python 3.12 through
   the Windows py launcher if available, otherwise Python on PATH.
   It checks every packaged file before creating .venv, configures a
   workspace-local temporary folder, installs locked wheels with pip
   --no-index --no-deps, then installs project source in editable mode.
   It deliberately refuses to overwrite any existing .venv.
3. Validate-Offline.cmd verifies frozen files, pip dependency consistency,
   Panda and timing data provenance, foundation config, native 1000-step
   calibration smoke, and selected config/Gymnasium/PPO tests.
4. Run Launch-Studio.cmd or other provided project launchers. GPU/OpenGL
   behavior must be verified on the target machine.

File hashes remain verifiable after installation with
`python -B tools/build_offline_release.py verify --allow-runtime-files`.
This checks original contents but permits additional generated files.
To retry a failed installation, extract a fresh archive to a new location;
failed partial environments are not automatically deleted or overwritten.

## Limitations
A private kit is not public redistribution clearance. Third-party wheel
licenses remain in the wheels; a full license/security audit, installer
signature, clean independent Windows target, long-duration endurance,
GPU portability and final regression/release acceptance remain pending.
The Python installer itself is not included. Training and validation
artifacts retain their earlier research limitations; simulation does not
certify workplace safety or empirical human behaviour.

## Measured same-machine smoke — 2026-12-21

Frozen archive release/HRC-Studio-private-20261221.zip (108,163,652 bytes,
SHA-256 beb79a646a84a72a0ba2cab722844f93441c12fa83ee33095ad12fbce10f7fb4).
Stage and archive verified 388 manifest entries and exactly 22 pinned wheels.
Extracted to a distinct directory and ran actual Install-Offline.cmd in
a new venv. Exit 0; offline local wheel installation and editable installation
succeeded, pip check found no broken dependencies, 80 Panda model files and
8 timing CSVs verified, 1000-step native calibration smoke matched the earlier
state SHA-256, 17 selected tests passed. Existing .venv refusal returned 1
and left pyvenv.cfg unchanged. Separately, live-source packager's focused
integrity/rejection tests passed 13/13. Full evidence:
validation/results/offline_kit_smoke_20261221.json (outside the frozen kit).

This is a same-machine fresh-environment test, not a clean independent
Windows or GPU compatibility test. Keep this snapshot private. The
documented package can be re-built from a later accepted source snapshot.
