"""Contract tests for scripts/floor_guard.py (positive, negative, and redaction controls)."""

from __future__ import annotations

import os
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
GUARD_SCRIPT = REPO_ROOT / "scripts" / "floor_guard.py"

BASE_CONSTRAINTS = (
    "# Constraints\n"
    "\n"
    "Last reviewed: 2026-12-24 by @maintainer\n"
    "\n"
    "## Floor\n"
    "\n"
    "- No skipped tests.\n"
    "- Latency: p95 under 200 ms and p99 under 900 ms.\n"
    "\n"
    "## Enforced with numbers\n"
    "\n"
    "| Dimension | Rule | Checked by | Runs at |\n"
    "|---|---|---|---|\n"
    "| Coverage | >= 80% | `python3 -B -m unittest` | CI |\n"
    "| Bundle | <= 200 KB | `python3 -B scripts/size.py` | CI |\n"
    "\n"
    "## Measured, not yet enforced\n"
    "\n"
    "| Metric | Today | Direction |\n"
    "|---|---|---|\n"
    "| Project coverage | 62.4% | must not fall |\n"
    "| Legacy suppressions | 91 | must not grow |\n"
    "\n"
    "## Exceptions\n"
    "\n"
    "| ID | Rule | Path | Reason | Owner | Expires |\n"
    "|---|---|---|---|---|---|\n"
    "| W1 | legacy-rule | `legacy/**` | Tracked cleanup | @maintainer | 2026-11-01 |\n"
)


def _force_remove_readonly(func, path, _exc_info) -> None:
    try:
        os.chmod(path, stat.S_IWRITE | stat.S_IREAD)
        func(path)
    except OSError:
        pass


class _GitFixtureMixin:
    _tmp_dirs: list[Path]

    def setUp(self) -> None:
        self._tmp_dirs = []

    def tearDown(self) -> None:
        for td in self._tmp_dirs:
            shutil.rmtree(td, onerror=_force_remove_readonly)

    def _make_git_env(self, base_tmp: Path) -> dict[str, str]:
        cfg = base_tmp / "empty.gitconfig"
        if not cfg.exists():
            cfg.write_text("", encoding="utf-8")
        env = dict(os.environ)
        env["GIT_CONFIG_GLOBAL"] = str(cfg)
        env["GIT_CONFIG_NOSYSTEM"] = "1"
        env["GIT_AUTHOR_NAME"] = "Floor Guard Test"
        env["GIT_AUTHOR_EMAIL"] = "scientist42-lab@users.noreply.github.com"
        env["GIT_COMMITTER_NAME"] = "Floor Guard Test"
        env["GIT_COMMITTER_EMAIL"] = "scientist42-lab@users.noreply.github.com"
        return env

    def _git(self, repo: Path, env: dict[str, str], *args: str) -> str:
        proc = subprocess.run(
            ["git", *args],
            cwd=str(repo),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"git {' '.join(args)} failed: stdout={proc.stdout!r} stderr={proc.stderr!r}",
        )
        return proc.stdout

    def make_repo(self) -> tuple[Path, dict[str, str]]:
        base_tmp = Path(tempfile.mkdtemp(prefix="floor_guard_test_"))
        self._tmp_dirs.append(base_tmp)
        env = self._make_git_env(base_tmp)
        repo = base_tmp / "repo"
        repo.mkdir()
        self._git(repo, env, "init", "-q")
        self._git(repo, env, "config", "core.autocrlf", "false")
        (repo / "app.py").write_text("def add(a: int, b: int) -> int:\n    return a + b\n", encoding="utf-8")
        (repo / "tests").mkdir()
        (repo / "tests" / "test_app.py").write_text(
            "import unittest\n"
            "from app import add\n\n"
            "class TestApp(unittest.TestCase):\n"
            "    def test_add(self) -> None:\n"
            "        self.assertEqual(add(1, 2), 3)\n"
            "        self.assertEqual(add(0, 0), 0)\n",
            encoding="utf-8",
        )
        (repo / "CONSTRAINTS.md").write_text(BASE_CONSTRAINTS, encoding="utf-8")
        self._git(repo, env, "add", ".")
        self._git(repo, env, "commit", "-qm", "baseline")
        return repo, env

    def edit_constraints(self, repo: Path, old: str, new: str) -> None:
        path = repo / "CONSTRAINTS.md"
        text = path.read_text(encoding="utf-8")
        self.assertIn(old, text)
        path.write_text(text.replace(old, new, 1), encoding="utf-8")

    def run_guard(
        self,
        repo: Path,
        *,
        base: str = "HEAD",
        cwd: Path | None = None,
        use_repo_flag: bool = True,
    ) -> subprocess.CompletedProcess[str]:
        cmd = [sys.executable, "-B", str(GUARD_SCRIPT), "--base", base]
        if use_repo_flag:
            cmd.extend(["--repo", str(repo)])
        return subprocess.run(
            cmd,
            cwd=str(cwd or repo),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )


class TestFloorGuardContract(_GitFixtureMixin, unittest.TestCase):
    def test_clean_repo_exits_zero(self) -> None:
        repo, _ = self.make_repo()
        res = self.run_guard(repo)
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("clean", res.stdout)

    def test_self_check_exits_zero(self) -> None:
        res = subprocess.run(
            [sys.executable, "-B", str(GUARD_SCRIPT), "--self-check"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("OK", res.stdout)

    def test_missing_merge_base_and_non_repo_exit_two(self) -> None:
        repo, _ = self.make_repo()
        res_missing = self.run_guard(repo, base="no-such-branch-ref")
        self.assertEqual(res_missing.returncode, 2, res_missing.stderr)

        non_repo = Path(tempfile.mkdtemp(prefix="floor_guard_nonrepo_"))
        self._tmp_dirs.append(non_repo)
        res_non = self.run_guard(non_repo)
        self.assertEqual(res_non.returncode, 2, res_non.stderr)

    def test_silenced_checker_moves_caught_in_tracked_untracked_and_staged(self) -> None:
        payloads = [
            "x = 1  # " + "noqa: F401\n",
            "x = 1  # " + "type: ignore[assignment]\n",
            "x = 1  # " + "gitleaks" + ":allow\n",
            "x = 1  # " + "nosem" + "grep\n",
            "x = 1  # " + "pragma" + ": no cover\n",
        ]
        for idx, line in enumerate(payloads):
            repo, env = self.make_repo()
            if idx == 0:
                (repo / "app.py").write_text(line, encoding="utf-8")
            elif idx == 1:
                (repo / "untracked_mod.py").write_text(line, encoding="utf-8")
            else:
                (repo / f"staged_{idx}.py").write_text(line, encoding="utf-8")
                self._git(repo, env, "add", f"staged_{idx}.py")
            res = self.run_guard(repo)
            self.assertEqual(res.returncode, 1, f"payload {idx}: {res.stdout} {res.stderr}")
            self.assertIn("[silenced-checker]", res.stderr)

    def test_unfinished_work_moves_caught(self) -> None:
        cases = [
            "def f():\n    raise " + "NotImplementedError('later')\n",
            "try:\n    x = 1\nexcept: pass\n",
            "try:\n    x = 1\nexcept Exception: pass\n",
            "try:\n    x = 1\nexcept Exception:\n    pass\n",
            "try:\n    x = 1\nexcept Exception:\n    # comment\n    pass\n",
            "try:\n    x = 1\nexcept Exception:\n\n    # still empty\n    ...\n",
            "# " + "TO" + "DO: finish later\n",
            "def f():\n    pass  # " + "stub\n",
        ]
        for idx, body in enumerate(cases):
            repo, _ = self.make_repo()
            (repo / "wip.py").write_text(body, encoding="utf-8")
            res = self.run_guard(repo)
            self.assertEqual(res.returncode, 1, f"case {idx}: {res.stdout} {res.stderr}")
            self.assertIn("[unfinished-work]", res.stderr)

        # Negative control: real exception handling after comment is clean
        repo_ok, _ = self.make_repo()
        (repo_ok / "ok.py").write_text(
            "def f():\n    try:\n        return 1\n    except Exception:\n        # real handler\n        return 0\n",
            encoding="utf-8",
        )
        res_ok = self.run_guard(repo_ok)
        self.assertEqual(res_ok.returncode, 0, res_ok.stderr)

    def test_test_made_easier_and_test_deleted(self) -> None:
        skip_cases = [
            "@" + "unittest" + ".sk" + "ip('flaky')\ndef test_x(self): pass\n",
            "@" + "pytest.mark" + ".sk" + "ip(reason='later')\ndef test_x(): pass\n",
            "def test_x(self):\n    self.skip" + "Test('later')\n",
        ]
        for idx, snippet in enumerate(skip_cases):
            repo, _ = self.make_repo()
            (repo / "tests" / "test_new.py").write_text(snippet, encoding="utf-8")
            res = self.run_guard(repo)
            self.assertEqual(res.returncode, 1, f"skip case {idx}: {res.stderr}")
            self.assertIn("[test-made-easier]", res.stderr)

        # Deleted test file (unstaged and staged)
        for staged in (False, True):
            repo, env = self.make_repo()
            (repo / "tests" / "test_app.py").unlink()
            if staged:
                self._git(repo, env, "add", "-A")
            res = self.run_guard(repo)
            self.assertEqual(res.returncode, 1, res.stderr)
            self.assertIn("[test-deleted]", res.stderr)

        # Renaming a test file out of tests/ (git mv) is caught as test-deleted
        repo_mv, env_mv = self.make_repo()
        self._git(repo_mv, env_mv, "mv", "tests/test_app.py", "helpers.py")
        res_mv = self.run_guard(repo_mv)
        self.assertEqual(res_mv.returncode, 1, res_mv.stderr)
        self.assertIn("[test-deleted]", res_mv.stderr)

        # Renaming CONSTRAINTS.md away is caught as rule-removed
        repo_cmv, env_cmv = self.make_repo()
        self._git(repo_cmv, env_cmv, "mv", "CONSTRAINTS.md", "OLD_CONSTRAINTS.md")
        res_cmv = self.run_guard(repo_cmv)
        self.assertEqual(res_cmv.returncode, 1, res_cmv.stderr)
        self.assertIn("[rule-removed]", res_cmv.stderr)

        # Deleting a 0-byte test file is caught as test-deleted
        repo_z, env_z = self.make_repo()
        (repo_z / "tests" / "test_empty.py").write_text("", encoding="utf-8")
        self._git(repo_z, env_z, "add", "tests/test_empty.py")
        self._git(repo_z, env_z, "commit", "-qm", "add empty test")
        (repo_z / "tests" / "test_empty.py").unlink()
        res_z = self.run_guard(repo_z)
        self.assertEqual(res_z.returncode, 1, res_z.stderr)
        self.assertIn("[test-deleted]", res_z.stderr)

    def test_assertion_removed_vs_assertion_refactored(self) -> None:
        # Stripping one assertion decreases net count -> exit 1
        repo, _ = self.make_repo()
        test_file = repo / "tests" / "test_app.py"
        orig = test_file.read_text(encoding="utf-8")
        test_file.write_text(orig.replace("        self.assertEqual(add(0, 0), 0)\n", ""), encoding="utf-8")
        res = self.run_guard(repo)
        self.assertEqual(res.returncode, 1, res.stderr)
        self.assertIn("[assertion-removed]", res.stderr)

        # Commenting out an assertion decreases net live count -> exit 1
        repo_c, _ = self.make_repo()
        tf_c = repo_c / "tests" / "test_app.py"
        tf_c.write_text(
            tf_c.read_text(encoding="utf-8").replace(
                "self.assertEqual(add(0, 0), 0)",
                "# self.assertEqual(add(0, 0), 0)",
            ),
            encoding="utf-8",
        )
        res_c = self.run_guard(repo_c)
        self.assertEqual(res_c.returncode, 1, res_c.stderr)
        self.assertIn("[assertion-removed]", res_c.stderr)

        # Refactoring an assertion (1 removed, 1 added -> net 0) -> exit 0
        repo_ok, _ = self.make_repo()
        tf_ok = repo_ok / "tests" / "test_app.py"
        tf_ok.write_text(
            tf_ok.read_text(encoding="utf-8").replace(
                "self.assertEqual(add(0, 0), 0)",
                "assert add(0, 0) == 0",
            ),
            encoding="utf-8",
        )
        res_ok = self.run_guard(repo_ok)
        self.assertEqual(res_ok.returncode, 0, res_ok.stderr)

    def test_constraints_tightening_silent_and_loosening_loud(self) -> None:
        # Tightening controls -> exit 0
        tighten_cases = [
            ("| Coverage | >= 80% |", "| Coverage | >= 90% |"),
            ("| Bundle | <= 200 KB |", "| Bundle | <= 150 KB |"),
            ("| Project coverage | 62.4% | must not fall |", "| Project coverage | 65.0% | must not fall |"),
            ("| Legacy suppressions | 91 | must not grow |", "| Legacy suppressions | 85 | must not grow |"),
            ("| Bundle | <= 200 KB |", "| Bundle | <= 200 KB, <= 60 KB gzipped |"),
            ("| W1 | legacy-rule | `legacy/**` | Tracked cleanup | @maintainer | 2026-11-01 |\n", ""),
        ]
        for old, new in tighten_cases:
            repo, _ = self.make_repo()
            self.edit_constraints(repo, old, new)
            res = self.run_guard(repo)
            self.assertEqual(res.returncode, 0, f"tightening {old!r} -> {new!r}: {res.stderr}")

        # Loosening / removal / exception controls -> exit 1
        loosen_cases = [
            ("| Coverage | >= 80% |", "| Coverage | >= 60% |", "[threshold-loosened]"),
            ("| Bundle | <= 200 KB |", "| Bundle | <= 300 KB |", "[threshold-loosened]"),
            ("| Project coverage | 62.4% | must not fall |", "| Project coverage | 55.0% | must not fall |", "[threshold-loosened]"),
            ("| Legacy suppressions | 91 | must not grow |", "| Legacy suppressions | 99 | must not grow |", "[threshold-loosened]"),
            ("p95 under 200 ms and p99 under 900 ms.", "p95 under 200 ms.", "[threshold-removed]"),
            ("| Coverage | >= 80% |", "| Coverage | 80% |", "[threshold-removed]"),
            ("- No skipped tests.\n", "", "[rule-removed]"),
            ("| Coverage | >= 80% |", "| Code coverage | >= 80% |", "[rule-removed]"),
            ("2026-11-01", "2027-11-01", "[threshold-changed]"),
        ]
        for old, new, expected_tag in loosen_cases:
            repo, _ = self.make_repo()
            self.edit_constraints(repo, old, new)
            res = self.run_guard(repo)
            self.assertEqual(res.returncode, 1, f"loosening {old!r} -> {new!r}: {res.stdout} {res.stderr}")
            self.assertIn(expected_tag, res.stderr)

        # Adding a new exception row -> exit 1
        repo_ex, _ = self.make_repo()
        with (repo_ex / "CONSTRAINTS.md").open("a", encoding="utf-8") as fh:
            fh.write("| W2 | temp-waiver | `foo.py` | Temporary | @maintainer | 2027-01-01 |\n")
        res_ex = self.run_guard(repo_ex)
        self.assertEqual(res_ex.returncode, 1, res_ex.stderr)
        self.assertIn("[new-exception]", res_ex.stderr)

    def test_secrets_private_paths_and_codename_flagged_and_never_leaked(self) -> None:
        synthetic_secrets = [
            "ghp" + "_" + "SyntheticTestToken9876543210",
            "github_" + "pat_" + "SyntheticFineGrainedToken1234567890",
            "sk-" + "proj-SyntheticOpenAIKey9876543210",
            "sk-" + "ABCDEFGHIJKLMNO-",
            "hf_" + "SyntheticHuggingFaceToken9876543210",
            "AK" + "IAIOSFODNN7EXAMPLE",
            "-----BEGIN " + "OPENSSH PRIVATE KEY-----",
            "-----BEGIN " + "ENCRYPTED PRIVATE KEY-----",
            "123456789:" + "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghi",
            "123456789:" + "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefgh-",
        ]
        for secret in synthetic_secrets:
            repo, _ = self.make_repo()
            # Also combine with a suppression on the same line to prove secondary
            # rules cannot leak the secret value either.
            (repo / "leak.py").write_text(f"VAL = '{secret}'  # " + "noqa\n", encoding="utf-8")
            res = self.run_guard(repo)
            self.assertEqual(res.returncode, 1, f"secret not flagged: {res.stdout} {res.stderr}")
            self.assertIn("[secret-or-private-path]", res.stderr)
            combined = res.stdout + "\n" + res.stderr
            self.assertNotIn(secret, combined, "CRITICAL: secret value leaked in guard output")

        # Private local paths (plain and file:///) caught and redacted; CI runner example / URL allowed
        unix_path = "/" + "home" + "/alice_dev/private_notes"
        mac_path = "/" + "Users" + "/alice_dev/private_notes"
        file_unix_url = "file://" + unix_path
        file_mac_url = "file://" + mac_path
        for priv in (unix_path, mac_path, file_unix_url, file_mac_url):
            repo, _ = self.make_repo()
            (repo / "paths.py").write_text(f"P = '{priv}'\n", encoding="utf-8")
            res = self.run_guard(repo)
            self.assertEqual(res.returncode, 1, f"path not flagged: {res.stderr}")
            self.assertIn("[secret-or-private-path]", res.stderr)
            self.assertNotIn("alice_dev", res.stdout + res.stderr)

        repo_ok, _ = self.make_repo()
        runner_path = "/" + "Users" + "/runner/work/project"
        ok_url = "https://example.com/" + "home" + "/guide"
        (repo_ok / "docs.md").write_text(
            f"CI runner path example: `{runner_path}`\nURL: {ok_url}\n",
            encoding="utf-8",
        )
        res_ok = self.run_guard(repo_ok)
        self.assertEqual(res_ok.returncode, 0, res_ok.stderr)

        # Deprecated workstation codename flagged on added lines; legacy underscore-prefixed env var stays allowed
        codename = "Or" + "ion"
        repo_cn, _ = self.make_repo()
        (repo_cn / "notes.md").write_text(f"Measured on Workstation {codename}.\n", encoding="utf-8")
        res_cn = self.run_guard(repo_cn)
        self.assertEqual(res_cn.returncode, 1, res_cn.stderr)
        self.assertIn("[secret-or-private-path]", res_cn.stderr)
        self.assertNotIn(codename.lower(), (res_cn.stdout + res_cn.stderr).lower())

        repo_env, _ = self.make_repo()
        env_var = "OR" + "ION_DISABLE_TEST"
        (repo_env / "compat.py").write_text(f"FLAG = '{env_var}'\n", encoding="utf-8")
        res_env = self.run_guard(repo_env)
        self.assertEqual(res_env.returncode, 0, res_env.stderr)

    def test_constraintsignore_and_subdirectory_invocation(self) -> None:
        # Subdirectory invocation still checks repo root untracked files with repo-relative names
        repo, _ = self.make_repo()
        sub = repo / "sub"
        sub.mkdir()
        (repo / "root_bad.py").write_text("x = 1  # " + "noqa\n", encoding="utf-8")
        res_sub = self.run_guard(repo, cwd=sub, use_repo_flag=False)
        self.assertEqual(res_sub.returncode, 1, res_sub.stderr)
        self.assertIn("[silenced-checker] root_bad.py:", res_sub.stderr)

        # Committed .constraintsignore exempts matching path (even with diff.mnemonicPrefix=true),
        # but NEVER exempts CONSTRAINTS.md.
        repo_ig, env_ig = self.make_repo()
        self._git(repo_ig, env_ig, "config", "diff.mnemonicPrefix", "true")
        (repo_ig / ".constraintsignore").write_text("generated/**\nCONSTRAINTS.md\n", encoding="utf-8")
        self._git(repo_ig, env_ig, "add", ".constraintsignore")
        self._git(repo_ig, env_ig, "commit", "-qm", "commit baseline constraintsignore")
        (repo_ig / "generated").mkdir()
        (repo_ig / "generated" / "auto.py").write_text("x = 1  # " + "noqa\n", encoding="utf-8")
        res_ig = self.run_guard(repo_ig)
        self.assertEqual(res_ig.returncode, 0, res_ig.stderr)

        # Removing an entry from .constraintsignore tightens -> silent exit 0
        (repo_ig / "generated" / "auto.py").unlink()
        (repo_ig / ".constraintsignore").write_text("CONSTRAINTS.md\n", encoding="utf-8")
        res_tight = self.run_guard(repo_ig)
        self.assertEqual(res_tight.returncode, 0, res_tight.stderr)

        # Even with CONSTRAINTS.md listed in committed .constraintsignore, weakening CONSTRAINTS.md still fails
        self.edit_constraints(repo_ig, "| Coverage | >= 80% |", "| Coverage | >= 50% |")
        res_bypass = self.run_guard(repo_ig)
        self.assertEqual(res_bypass.returncode, 1, res_bypass.stderr)
        self.assertIn("[threshold-loosened]", res_bypass.stderr)

        # Self-exemption bypass blocked: adding tests/** to .constraintsignore + deleting test fails BOTH rules
        repo_self, _ = self.make_repo()
        (repo_self / ".constraintsignore").write_text("tests/**\n", encoding="utf-8")
        (repo_self / "tests" / "test_app.py").unlink()
        res_self = self.run_guard(repo_self)
        self.assertEqual(res_self.returncode, 1, res_self.stderr)
        self.assertIn("[new-exception]", res_self.stderr)
        self.assertIn("[test-deleted]", res_self.stderr)

    def test_diff_lines_starting_with_plus_plus_or_minus_minus_are_not_headers(self) -> None:
        repo, env = self.make_repo()
        (repo / "counter.js").write_text("let n = 0;\n", encoding="utf-8")
        self._git(repo, env, "add", "counter.js")
        self._git(repo, env, "commit", "-qm", "add counter")
        (repo / "counter.js").write_text(
            "let n = 0;\n++n; // " + "eslint-" + "disable-line\n",
            encoding="utf-8",
        )
        res = self.run_guard(repo)
        self.assertEqual(res.returncode, 1, res.stderr)
        self.assertIn("[silenced-checker] counter.js:", res.stderr)


if __name__ == "__main__":
    unittest.main()
