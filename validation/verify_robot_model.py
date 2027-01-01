"""Write reproducible nominal Panda FER FK/Jacobian validation measurements."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np

from hrc_studio.robot import PandaNativeModel, arm_jacobian, comparison_poses, forward_kinematics

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    path = ROOT / "assets/robots/franka_emika_panda/scene.xml"
    mount = ROOT / "assets/workcells/assembly_v1.xml"
    model = mujoco.MjModel.from_xml_path(str(path))
    inspector = PandaNativeModel(model)
    mounted = PandaNativeModel(mujoco.MjModel.from_xml_path(str(mount)), prefix="panda_")
    data = mujoco.MjData(model)
    rows = []
    for number, q in enumerate(comparison_poses(), 1):
        reference = forward_kinematics(q)
        actual = inspector.native_forward_kinematics(q)
        attached = mounted.native_forward_kinematics(q)
        mujoco.mj_resetData(model, data)
        data.qpos[list(inspector.arm_qpos_indices)] = q
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        jp, jr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
        mujoco.mj_jacBody(model, data, jp, jr, inspector.hand_body_id)
        native_jac = np.vstack([jp, jr])[:, inspector.arm_dof_indices]
        independent_jac = arm_jacobian(q)
        row = {
            "pose": number,
            "q_rad": q.tolist(),
            "smallest_reference_singular_value": float(np.linalg.svd(
                independent_jac, compute_uv=False)[-1]),
            "maximum_position_norm_m": float(max(np.linalg.norm(
                actual[frame][:3, 3] - reference[frame][:3, 3]) for frame in actual)),
            "maximum_rotation_frobenius": float(max(np.linalg.norm(
                actual[frame][:3, :3] - reference[frame][:3, :3]) for frame in actual)),
            "maximum_native_jacobian_abs_error": float(np.max(np.abs(
                independent_jac - native_jac))),
            "maximum_mounted_transform_frobenius": float(max(np.linalg.norm(
                actual[frame] - attached[frame]) for frame in actual)),
        }
        rows.append(row)
    source = ROOT / "validation/references/franka_ros_35e1f65"
    result = {
        "schema_version": 1,
        "mujoco_version": mujoco.__version__,
        "numpy_version": np.__version__,
        "reference_commit": "35e1f654426e04bc9f83b73af4ab68a3fb145c84",
        "reference_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                             for p in sorted(source.iterdir()) if p.is_file()},
        "scene_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                         for p in (path, mount)},
        "seed": 20261218,
        "pose_count": len(rows),
        "summary": {
            "minimum_reference_singular_value": min(r["smallest_reference_singular_value"] for r in rows),
            **{key: max(r[key] for r in rows) for key in (
                "maximum_position_norm_m", "maximum_rotation_frobenius",
                "maximum_native_jacobian_abs_error", "maximum_mounted_transform_frobenius")},
        },
        "measurements": rows,
    }
    output = ROOT / "validation/robot_model_metrics.json"
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result["summary"], indent=2))
    print(output)


if __name__ == "__main__":
    main()
