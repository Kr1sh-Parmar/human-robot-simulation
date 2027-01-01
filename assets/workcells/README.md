# Assembly workcell asset — design 0.1

Entry point: assembly_v1.xml. Load with MuJoCo 3.3.7; reset keyframe is panda_home. Fixed integration timestep 2 ms, gravity (0,0,-9.81) m/s².

The Panda model attaches with prefix panda_ from the preserved upstream Menagerie source under ../robots/franka_emika_panda. The native joint, tendon, constraints, gripper, meshes and keyframe are imported by MuJoCo. Vendor license applies; see project docs/provenance.md. Mount is fixed at (-0.48,0.18,0.90) m.

Synthetic fixtures and parts are authored locally from docs/scenario-spec.md. Eight dynamic free bodies: base, cover, left_block, right_block, tab_1, tab_2, insert_1, insert_2. Base and cover include simplified rigid grip handles; base has physical guide strips. Body inertia represents the declared simplified slab/plate rather than the detailed geometry; grip/guide mass is included approximately in slab mass. Placement target sites follow the base where relevant. Handover pad is a fixed physical staging surface. The human_nominal_stance site is a location marker only; a human motion implementation does not yet exist.

Camera names: overview and top. Task sites use target_ and grasp_ prefixes. A geometry-only assembled reference state is used in tests; it is explicitly not a simulated manipulation. Actual reachability, trajectories, contact grasp under actuation, handover and dynamic safety remain to be validated in subsequent batches.

Verification (2026-12-18):
- Run from Studio root: .\.venv\Scripts\python.exe -m pytest -q tests/test_workcell.py
- Seven native-engine tests passed: dimensions, joint/frame/config reference, free body masses/inertia, target sites, initial contacts, stable supported parts over 1 simulated second, preassembled fixture fit/settling, shared-backend integration.
- Actual 640 × 480 offscreen render using overview camera, pixel range 18–255, standard deviation 51.46; visually inspected robot/workbench/fixtures/parts. This is a render smoke check, not an FPS benchmark.
