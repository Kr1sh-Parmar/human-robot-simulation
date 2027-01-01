# Scoped robot path acceptance (2026-12-21)
Four native MuJoCo 3.3.7 cases passed, with unchanged hashed simulation inputs. Run each from the project root with a fresh output path:
    
    .\.venv\Scripts\python.exe validation/verify_robot_task_paths.py --case stage --output validation/results/new_stage.json
    .\.venv\Scripts\python.exe validation/verify_robot_task_paths.py --case blocks --output validation/results/new_blocks.json
    .\.venv\Scripts\python.exe validation/verify_robot_task_paths.py --case final --output validation/results/new_final.json
    .\.venv\Scripts\python.exe validation/verify_robot_task_paths.py --case adverse --output validation/results/new_adverse.json

Reports: task_paths_{stage,blocks,final,adverse}_20261221.json in results/. Nominal cases: 18, 12, 18 audited native motion segments. Max measured TCP error 0.195938 mm, orientation 0.035636 deg, joint RMS 0.000714916 rad, endpoint joint error 0.000147561 rad. No forbidden hits or joint-limit violations in audited segments. Adverse case rejects invalid, colliding and unreachable routes, finds detour and cancels/replans from measured state. Fixtures pre-seat declared prerequisites; this audit is not full assembly, arbitrary layout reachability, general obstacle robustness or industrial safety validation.
