"""Django TestCase wrappers; detailed tests live under tests/."""

from django.test import TestCase


class AnalysisAppSmokeTest(TestCase):
    def test_analysis_page_renders(self):
        response = self.client.get("/analysis/")
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Scalp & Hair Analysis")

    def test_home_redirects_to_analysis(self):
        response = self.client.get("/")
        self.assertIn(response.status_code, {301, 302})
