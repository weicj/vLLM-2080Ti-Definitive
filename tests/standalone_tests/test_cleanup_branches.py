"""Offline tests for the scheduled branch cleanup."""

import json
import sys
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import cleanup_branches as cleanup  # noqa: E402


class CleanupTests(unittest.TestCase):
    def setUp(self):
        self.now = datetime.now(timezone.utc)
        self.name = "fix/topic"
        self.item = {"name": self.name, "protected": False, "commit": {"sha": "abc"}}

    def reason(self, active=(), reserved=(), dev="devsha"):
        return cleanup.keep_reason(self.item, dev, reserved, active, self.now)

    def activity(self, hours, sha="abc"):
        return json.dumps([{
            "ref": "refs/heads/" + self.name,
            "after": sha,
            "timestamp": (self.now - timedelta(hours=hours)).isoformat(),
        }])

    @patch.object(cleanup, "api", side_effect=AssertionError)
    def test_preserved(self, api):
        self.assertTrue(self.reason(reserved={self.name}))
        self.assertTrue(self.reason(active={self.name}))
        self.item["protected"] = True
        self.assertTrue(self.reason())
        self.item["protected"] = False
        for name in ("main", "dev", "dev-dmtp", "release/1.0"):
            self.item["name"] = name
            self.assertTrue(self.reason())

    @patch.object(cleanup, "api")
    def test_activity_and_ancestry(self, api):
        for response in ("[]", self.activity(23.99), self.activity(48, "old")):
            api.return_value = response
            self.assertTrue(self.reason(dev="abc"))
        api.return_value = self.activity(24)
        self.assertIsNone(self.reason(dev="abc"))
        for ahead in (0, 1):
            comparison = {"ahead_by": ahead, "merge_base_commit": {"sha": "abc"}}
            api.side_effect = [self.activity(25), json.dumps(comparison)]
            self.assertEqual(bool(self.reason()), bool(ahead))

    @patch.object(cleanup, "pages")
    def test_both_pr_ends(self, pages):
        pages.return_value = [{
            "head": {"repo": {"full_name": cleanup.REPO}, "ref": "fix/head"},
            "base": {"ref": "fix/base"},
        }]
        self.assertEqual(cleanup.open_branches(), {"fix/head", "fix/base"})

    @patch.object(cleanup.subprocess, "run")
    @patch.object(cleanup, "open_branches")
    @patch.object(cleanup, "activity_reason", return_value=None)
    @patch.object(cleanup, "branch")
    def test_recheck_and_lease(self, branch, activity, prs, push):
        def remove():
            return cleanup.remove_if_unchanged(self.name, "abc", "devsha")

        branch.return_value = self.item
        self.item["commit"]["sha"] = "changed"
        self.assertNotEqual(remove(), "deleted")
        self.item["commit"]["sha"] = "abc"
        prs.return_value = {self.name}
        self.assertNotEqual(remove(), "deleted")
        prs.return_value = set()
        self.assertNotEqual(remove(), "deleted")  # dev moved
        push.assert_not_called()
        branch.side_effect = [self.item, {"commit": {"sha": "devsha"}}]
        self.assertEqual(remove(), "deleted")
        push.assert_called_once_with([
            "git", "push", "--force-with-lease=refs/heads/fix/topic:abc",
            "origin", ":refs/heads/fix/topic",
        ], check=True)


if __name__ == "__main__":
    unittest.main()
