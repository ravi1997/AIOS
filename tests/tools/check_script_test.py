#!/usr/bin/env python3
"""Test check.sh orchestration without replacing or skipping real CI checks."""
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
STAGES = ("format", "ci-gcc", "ci-clang", "ci-asan", "ci-gcc-v3", "kernel")
EXPECTED = [
    "clang-format-19 --dry-run --Werror sample.cpp",
    "cmake --workflow --preset ci-gcc",
    "cmake --workflow --preset ci-clang",
    "cmake --workflow --preset ci-asan",
    "cmake --workflow --preset ci-gcc-v3",
    "run-clang-tidy-19 -clang-tidy-binary clang-tidy-19 -p build/ci-clang -quiet "
    r"^(?!.*/(_deps|build)/).*/(src|app)/[^/]+\.cpp$",
    "cmake --preset kernel",
    "cmake --build --preset kernel",
    "kernel-tests.sh build/kernel/kernel/aios-kernel.elf build/kernel/tests 60",
]


class CheckScriptTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        for folder in ("scripts", "bin", "boot"):
            (self.root / folder).mkdir()
        shutil.copy(ROOT / "scripts/check.sh", self.root / "scripts/check.sh")
        for command in ("git", "clang-format-19", "cmake", "run-clang-tidy-19",
                        "kernel-tests.sh"):
            path = self.root / ("boot" if command == "kernel-tests.sh" else "bin") / command
            path.write_text("""#!/usr/bin/env bash
name=${0##*/}
if [[ $name == git ]]; then
  printf 'sample.cpp\\n'
  exit 0
fi
printf '%s %s\\n' "$name" "$*" >> "$TRACE"
if [[ "$name $*" == "${FAIL_COMMAND:-}" ]]; then exit 19; fi
""")
            path.chmod(0o755)

    def invoke(self, *args, fail=""):
        trace = self.root / "trace"
        trace.write_text("")
        env = dict(os.environ, PATH=str(self.root / "bin") + ":" + os.environ["PATH"],
                   TRACE=str(trace), FAIL_COMMAND=fail)
        result = subprocess.run(["bash", "scripts/check.sh", *args], cwd=self.root,
                                env=env, capture_output=True, text=True)
        return result, trace.read_text().splitlines()

    def test_default_runs_all_checks_in_order(self):
        result, trace = self.invoke()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(trace, EXPECTED)

    def test_matrix_runs_same_commands_once(self):
        whole = []
        for stage in STAGES:
            result, trace = self.invoke("--stage", stage)
            self.assertEqual(result.returncode, 0, result.stderr)
            whole.extend(trace)
        self.assertCountEqual(whole, EXPECTED)

    def test_workflow_declares_all_docker_stages(self):
        workflow = (ROOT / ".github/workflows/ci.yml").read_text()
        job = re.search(r"(?m)^  docker-stage:[ \t]*\n((?:^ {4}[^\n]*\n|^[ \t]*\n)*)", workflow)
        self.assertIsNotNone(job, "Docker stage job missing from ci.yml")
        matrix = re.search(r"(?m)^      matrix:[ \t]*\n^        stage:[ \t]*\[([^\]\n]+)\][ \t]*$",
                           job.group(1))
        self.assertIsNotNone(matrix, "Expected a literal Docker stage matrix in ci.yml")
        self.assertCountEqual([stage.strip() for stage in matrix.group(1).split(",")], STAGES)

    def test_failure_propagates_and_prevents_tidy(self):
        for args in ((), ("--stage", "ci-clang")):
            result, trace = self.invoke(*args, fail="cmake --workflow --preset ci-clang")
            self.assertEqual(result.returncode, 19)
            self.assertFalse(any("run-clang-tidy-19" in entry for entry in trace))
            self.assertNotIn("All checks passed.", result.stdout)

    def test_every_stage_failure_propagates(self):
        for stage, failing in zip(STAGES, (
            EXPECTED[0], EXPECTED[1], EXPECTED[2], EXPECTED[3], EXPECTED[4], EXPECTED[8]
        )):
            result, _ = self.invoke("--stage", stage, fail=failing)
            self.assertEqual(result.returncode, 19, stage)

    def test_unknown_stage_is_not_success(self):
        result, trace = self.invoke("--stage", "typo")
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(trace, [])

    def test_fix_only_formats(self):
        result, trace = self.invoke("--fix")
        self.assertEqual(result.returncode, 0)
        self.assertEqual(trace, ["clang-format-19 -i sample.cpp"])


if __name__ == "__main__":
    unittest.main()
