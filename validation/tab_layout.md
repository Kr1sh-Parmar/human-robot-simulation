# Reachable tab-staging layout (workcell v2)

## Design and scope (2026-12-19)

The fixed synthetic human stance and link lengths make the original tab pickup poses unreachable: shoulder-to-wrist distances of 0.715192 m and 0.727667 m at the settled grasp pose exceed the unchanged maximum 0.67 m reach. To support a realistic workstation organization, version 2 places the two small retention tabs on the **existing physical handover pad** at `(0.23, -0.30, 0.905)` m, instead of the farther parts tray. This is initial storage layout (no mid-episode teleport or automatic transfer). The old reference layouts are not overwritten.

- `assets/workcells/assembly_v2.xml`: copied v1 workcell with only `tab_1` and `tab_2` initial free-body positions modified, to `(0.20, -0.30, 0.9175)` and `(0.26, -0.30, 0.9175)` m. Each tab stays inside the pad's 120 x 110 mm footprint, with 20 mm lateral edge-to-edge gap between tabs. The support top is z = 0.910 m, with tab half-height 0.0075 m.
- `assets/workcells/assembly_human_v2.xml`: copied articulated human v1 wrapper, selecting assembly_v2. The exact HumanMotion constraints, grip offsets, grip equalities, all fixtures, parts mass/inertia, Panda attachment, actuator/keyframe controls and task target transforms are unchanged.
- Load `MujocoBackend.from_xml_path(ASSETS / 'assembly_human_v2.xml', reset_keyframe='panda_home')`. `assembly_v2.xml` also works as the no-articulated-human analogue. Disturbance and baseline files continue to use v1.

## Native validation

Run from Studio root with project venv:

```
.\.venv\Scripts\python.exe -m pytest -q tests/test_tab_layout.py
```

**2 passed in 1.77 s** (MuJoCo 3.3.7). Both v1 and v2 loaded/reset with 65 position coordinates, 57 velocity coordinates and a single `panda_home` keyframe. Compiled model topology, inertial values, geom transforms/shapes, site transforms and grip equality data are identical. Compiled keyframe and reset position vectors differ only in the two tab y coordinates. Ctrl, velocity and mocap keyframe values are identical. V2 resets to its own declared positions after stepping.

After 250 actual 2 ms integration ticks (0.5 s), both v2 tabs settled at z = 0.917495739 m, with four contacts each on the handover pad and positive total normal force 0.14715 N each (0.015 kg * 9.81 m/s^2). Contact penetration ~2.13 micrometres. All six other free bodies had the same positions and unchanged, exclusive expected support bodies as the v1 baseline at the same step count. Static monitored human-robot separation stayed above the unchanged 0.20 m slowdown threshold at sampled points.

Collision-checked HumanMotion IK rejects the v1 tab grasp poses and accepts both corresponding v2 poses. Distances now 0.497493 m / 0.515266 m, and solved segments remain exactly 0.32 and 0.35 m. These are endpoint/settle/layout checks, **not** evidence of the full A6 human transfer or of absence of interference along all old robot/human trajectories. Independently tested A6 trajectories and full sequence must be reported separately. Simulation geometry does not establish ergonomic validation or certified separation.

## Asset hashes (SHA-256)

- assembly_v1.xml: `d4c5e140845493cb1ecbcb62f2bf800a9616812bad0ef0b4324419527e07afdd`
- assembly_v2.xml: `0262b901cdb31e639cbf7098a7aadaf819c24ec3bfb7bd0896d1e03b2fe0ca5f`
- assembly_human_v1.xml: `405744c149aa48a3a225d371b146dd415caadbe7b64d2d0504b36e8e7aff5fe6`
- assembly_human_v2.xml: `65ff0231bf2ff71b2bfbf5103a4a286cda350f1a527d40b3048cfe70c53a3ebf`
