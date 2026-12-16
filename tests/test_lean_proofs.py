"""Pillar I Lean 4.37.0 Positive (T1-T4) & 7 Failing Negative Control Audits (H2)."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
LEAN_DIR = REPO_ROOT / "lean"
NEG_DIR = LEAN_DIR / "neg"

POSITIVE_FILES = [
    "CyclotomicPhase.lean",
    "BSGSFusion.lean",
    "ExtractorSoundness.lean",
    "CertVerify.lean",
]

EXPECTED_NEG_FILES = [
    "neg_bsgs_nonsym_transpose_bug.lean",
    "neg_complex_fusion_on_complex_input.lean",
    "neg_conj_dual_const_sign_bug.lean",
    "neg_level_underflow_schedule.lean",
    "neg_missing_odd_rot_phase_flip.lean",
    "neg_naive_complex_square_couples_lanes.lean",
    "neg_wrong_conj_phase_sign.lean",
]

ALLOWED_AXIOMS = {"propext", "Quot.sound"}


def _find_lean() -> str:
    found = shutil.which("lean")
    if found:
        return found
    for cand in (
        Path.home() / ".elan" / "bin" / "lean.exe",
        Path(r"C:\Program Files\WinGet\Links\lean.exe"),
    ):
        if cand.is_file():
            return str(cand)
    raise RuntimeError("lean binary not found")


def _run_lean(path: Path) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "-1"
    return subprocess.run(
        [_find_lean(), "-D", "warningAsError=true", "-D", "warn.sorry=true", str(path)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        timeout=60,
        check=False,
    )


def _strip_lean_comments(src: str) -> str:
    no_block = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    return re.sub(r"--[^\n]*", "", no_block)


@pytest.mark.parametrize("filename", POSITIVE_FILES)
def test_positive_lean_module_passes_and_axioms_clean(filename: str) -> None:
    path = LEAN_DIR / filename
    assert path.is_file(), f"Missing Lean proof file: {path}"
    code = _strip_lean_comments(path.read_text(encoding="utf-8"))

    # H2 static hygiene on executable Lean code: zero Mathlib, sorry, native_decide, grind
    assert "import Mathlib" not in code
    assert "native_decide" not in code
    assert re.search(r"\bsorry\b", code) is None
    assert re.search(r"\bgrind\b", code) is None

    proc = _run_lean(path)
    assert proc.returncode == 0, (
        f"Lean failed on {filename} (rc={proc.returncode}):\n{proc.stdout}\n{proc.stderr}"
    )

    combined = proc.stdout + "\n" + proc.stderr
    axiom_lines = [
        line.strip()
        for line in combined.splitlines()
        if "does not depend on any axioms" in line or "depends on axioms:" in line
    ]
    assert len(axiom_lines) >= 1, f"Expected #print axioms output in {filename}"

    for line in axiom_lines:
        if "does not depend on any axioms" in line:
            continue
        m = re.search(r"depends on axioms:\s*\[([^\]]*)\]", line)
        assert m is not None, f"Unexpected axiom line format: {line}"
        axioms = {tok.strip() for tok in m.group(1).split(",") if tok.strip()}
        disallowed = axioms - ALLOWED_AXIOMS
        assert not disallowed, f"{filename} uses disallowed axioms {disallowed} in: {line}"


def test_all_seven_negative_controls_exist() -> None:
    found = sorted(p.name for p in NEG_DIR.glob("*.lean"))
    assert len(found) >= 7
    for name in EXPECTED_NEG_FILES:
        assert name in found, f"Missing required negative control: {name}"


@pytest.mark.parametrize("filename", EXPECTED_NEG_FILES)
def test_negative_control_fails_elaboration_rc1(filename: str) -> None:
    path = NEG_DIR / filename
    assert path.is_file(), f"Missing negative control: {path}"
    code = _strip_lean_comments(path.read_text(encoding="utf-8"))
    assert "native_decide" not in code
    assert re.search(r"\bsorry\b", code) is None
    assert re.search(r"\bgrind\b", code) is None

    proc = _run_lean(path)
    assert proc.returncode == 1, f"Negative control {filename} MUST exit rc=1, got rc={proc.returncode}"
    combined = proc.stdout + "\n" + proc.stderr
    assert "proved that the proposition" in combined, (
        f"Negative control {filename} did not fail with genuine decide falsification:\n{combined}"
    )
