import os
import sys
import unittest

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))
import pred_pipeline


class FakeVTClient:
    def __init__(self, reports):
        self.reports = reports
        self.calls = []

    def get_domain_report(self, domain):
        self.calls.append(domain)
        return self.reports.get(domain)


class PredPipelineUtilsTests(unittest.TestCase):
    def test_extract_registered_domain(self):
        domain = pred_pipeline.extract_registered_domain("https://sub.example.co.uk/path")
        self.assertEqual(domain, "example.co.uk")

    def test_parse_vt_typosquat_signal_detects_keyword(self):
        report = {
            "data": {
                "attributes": {
                    "tags": ["lookalike"],
                    "categories": {"vendor": "phishing"},
                    "popular_threat_classification": {
                        "suggested_threat_label": "brand impersonation"
                    },
                    "last_analysis_stats": {"malicious": 7},
                    "reputation": -12,
                }
            }
        }
        parsed = pred_pipeline.parse_vt_typosquat_signal(report)
        self.assertEqual(parsed["vt_typosquat_flag"], 1)
        self.assertIn("matched VT keyword", parsed["vt_typosquat_reason"])
        self.assertEqual(parsed["vt_malicious_votes"], 7)

    def test_get_vt_typosquat_features_reuses_domain_lookup(self):
        reports = {
            "example.com": {
                "data": {
                    "attributes": {
                        "tags": [],
                        "categories": {},
                        "popular_threat_classification": {"suggested_threat_label": ""},
                        "last_analysis_stats": {"malicious": 0},
                        "reputation": 10,
                    }
                }
            }
        }
        vt_client = FakeVTClient(reports)
        urls = [
            "https://example.com/a",
            "https://example.com/b",
        ]

        features = pred_pipeline.get_vt_typosquat_features(urls, vt_client)

        self.assertEqual(len(vt_client.calls), 1)
        self.assertEqual(features.shape[0], 2)
        self.assertEqual(int(features.loc[0, "vt_typosquat_flag"]), 0)


if __name__ == "__main__":
    unittest.main()
