"""Fast checks on the vendored PAROL6 model. No rendering."""

import hashlib
from pathlib import Path

import numpy as np

from parol6_manipulation.sim import check_model as cm

VENDORED = cm.SCENE.parent


def test_vendored_files_are_unmodified():
    for line in (VENDORED / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        assert hashlib.sha256((VENDORED / name).read_bytes()).hexdigest() == digest, name


def test_structure():
    model, compile_warnings = cm.load()
    result = cm.check_structure(model, compile_warnings)
    assert result["ok"], result["problems"]


def test_shipped_model_has_the_base_shoulder_contact_and_the_fix_removes_it():
    shipped, _ = cm.load(as_shipped=True)
    fixed, _ = cm.load()
    home = shipped.key("home").qpos
    assert {(a, b) for a, b, _ in cm.contacts_at(shipped, home)} == {("base_link", "shoulder_link")}
    assert cm.contacts_at(fixed, home) == []


def test_gravity_comp_holds_one_pose():
    model, _ = cm.load()
    pose = cm.sample_poses(model, 1, np.random.default_rng(0))[0]
    held = cm._rollout(cm._passive_copy(model, frictionless=True), pose, gravity_comp=True)
    assert held["finite"] and max(held["arm_motion"]) < cm.DRIFT_TOL
