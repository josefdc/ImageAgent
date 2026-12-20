"""Offline tests for both receipt formats and the download boundary."""

import json
import unittest
from unittest.mock import patch

from core import pixel_result as client


class ImportTests(unittest.TestCase):
    def test_receipts(self):
        for raw, expected in [
            (
                '{"status":"completed","output":{"images":["https://cdn.pixeldojo.ai/a.png?sig=x"]}}',
                "https://cdn.pixeldojo.ai/a.png?sig=x",
            ),
            (
                '{"status":"completed","type":"image","output":"/media/test.jpg"}',
                "https://pixelrouter.ai/media/test.jpg",
            ),
            ("https://temp.pixeldojo.ai/a.jpg", "https://temp.pixeldojo.ai/a.jpg"),
        ]:
            self.assertEqual(client.image_url(raw).geturl(), expected)

    def test_live_supplier_receipts(self):
        for url in (
            "https://im.runware.ai/image/a.jpg?sig=abc",
            "https://api.pruna.ai/v1/predictions/delivery/a.png",
            "https://cdn.wavespeed.ai/photo.jpg",
            "https://d2h7xmz5gqybh9.cloudfront.net/output/file.webp",
        ):
            job = dict(status="completed", type="image", sandbox=False, output=url)
            self.assertEqual(client.image_url(json.dumps(job)).geturl(), url)
            with self.assertRaises(ValueError):
                client.image_url(url)
            with self.assertRaises(ValueError):
                client.image_url(json.dumps(dict(job, sandbox=True)))

    def test_invalid_supplier_path_never_connects(self):
        with patch.object(client, "HTTPSConnection") as connect:
            for url in (
                "https://im.runware.ai/image/%2e%2e/account",
                "https://api.pruna.ai/v1/account",
                "https://im.runware.ai.example.org/image/test.png",
                "https://other.cloudfront.net/output/file.jpg",
            ):
                job = dict(status="completed", type="image", sandbox=False, output=url)
                with self.assertRaises(ValueError):
                    client.fetch_image(json.dumps(job))
            connect.assert_not_called()

    def test_invalid_never_connects(self):
        with patch.object(client, "HTTPSConnection") as connect:
            for raw in [
                '{"status":"processing"}',
                '{"status":"completed","output":{"images":[]}}',
                '{"status":"completed","output":"https://pixelrouter.ai/x","type":"video"}',
                "http://pixeldojo.ai/a",
                "https://pixeldojo.ai.evil.example/a",
                "https://user@pixeldojo.ai/a",
                "https://pixelrouter.ai/api/test",
                "https://pixeldojo.ai/a\nsecret",
                "https://pixeldojo.ai/a#test",
                "pr_test_invalid",
                '{"status":',
            ]:
                with self.subTest(raw=raw), self.assertRaises(ValueError):
                    client.fetch_image(raw)
            connect.assert_not_called()

    @patch.object(client, "HTTPSConnection")
    def test_download(self, connect):
        conn = connect.return_value
        response = conn.getresponse.return_value
        response.status = 200
        for ext, header in [
            (".png", b"\x89PNG\r\n\x1a\n"),
            (".jpg", b"\xff\xd8\xff"),
            (".webp", b"RIFF....WEBP"),
        ]:
            response.read.return_value = header
            self.assertEqual(client.fetch_image("/media/a?token=b"), (ext, header))
        conn.request.assert_called_with("GET", "/media/a?token=b")
        with patch.object(client, "LIMIT", 5), self.assertRaises(ValueError):
            client.fetch_image("/media/a")
        response.read.return_value = b"<html>"
        with self.assertRaises(ValueError):
            client.fetch_image("/media/a")
        response.status = 302
        with self.assertRaises(ValueError):
            client.fetch_image("/media/redirect")
        self.assertEqual(conn.close.call_count, 6)
