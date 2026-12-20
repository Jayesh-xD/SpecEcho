"""Static browser-contract tests for the SpecEcho dashboard."""
import pathlib
import unittest

PROJECT = pathlib.Path(__file__).resolve().parents[1]


class DashboardContractTests(unittest.TestCase):
    def test_status_polling_is_non_overlapping_and_recovers(self):
        source = (PROJECT / "templates" / "index.html").read_text(encoding="utf-8")
        self.assertIn("let statusPollInFlight = false;", source)
        self.assertIn("if (statusPollInFlight) return;", source)
        self.assertIn('fetch("/api/status", { cache: "no-store" })', source)
        self.assertIn("nextPollDelayMs = Math.min(2000", source)
        self.assertIn("window.setTimeout(pollStatus, nextPollDelayMs);", source)
        self.assertIn("API LINK DEGRADED", source)
        self.assertNotIn("setInterval(pollStatus, 120)", source)

    def test_diagnostics_export_route_is_documented(self):
        source = (PROJECT / "app.py").read_text(encoding="utf-8")
        self.assertIn('@app.route("/api/export/diagnostics")', source)
        self.assertIn('download_name=f"spececho_diagnostics_', source)


if __name__ == "__main__":
    unittest.main()
