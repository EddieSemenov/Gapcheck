# Vendored: Source Robotics PAROL6 MuJoCo model (MSG gripper, solid jaws)

Robot models by Source Robotics, https://github.com/Source-Robotics/robot_descriptions,
CC BY 4.0, https://creativecommons.org/licenses/by/4.0/. Changes: none.

- Release: Robot descriptions v2.19.1 (2026-11-29), asset `parol6_mujoco.zip`
- sha256 of the zip: `4b379fee69c9413f39cdd53be72871191ef422dccd290a6d959b25d4f447cac9`
- Copied from the zip's `parol6/` folder, byte for byte:
  - `parol6_msg.xml`, `scene_msg.xml`, `sim2bot.robot.json`, `LICENSE`
  - `docs/ATTRIBUTION.md` as `ATTRIBUTION.md` (its link to `../LICENSE` now means `LICENSE` in this folder)
  - the 29 mesh files under `assets/` that `parol6_msg.xml` references
- Left out: the other end-effector variants, previews, docs and bench scenes.
- `SHA256SUMS` lists every copied file. Verify with `sha256sum -c SHA256SUMS` from this folder.

Do not edit these files. Changes to the model (tables, task objects, tuned gains) go in separate MJCF files
that include `parol6_msg.xml`, or are applied to the compiled model in code.

Upstream states that actuator gains, torque limits, masses and inertias are estimates inherited from the PAR6
arm and are not measured on a PAROL6, and that `msg_camera` is not calibrated against the real camera.
