import json
from html.parser import HTMLParser
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from urllib.parse import urlsplit

from src.celebmatch.showcase import export_showcase


class ShowcaseAssets(HTMLParser):
    def __init__(self):
        super().__init__()
        self.assets = []

    def handle_starttag(self, tag, attrs):
        attribute = {"img": "src", "script": "src", "link": "href"}.get(tag)
        source = dict(attrs).get(attribute)
        if source:
            self.assets.append(source)


class ShowcaseTests(TestCase):
    def test_export_includes_relative_assets_and_excludes_upload_lab(self):
        with TemporaryDirectory() as directory:
            output = Path(directory) / "showcase"
            export_showcase(output)
            page = (output / "index.html").read_text(encoding="utf-8")
            self.assertIn("Trace a match", page)
            self.assertIn('id="tester-file"', page)
            self.assertIn('type="application/json" id="portfolio-data"', page)
            self.assertNotIn('href="/match"', page)
            self.assertNotIn(".env", page)
            self.assertFalse((output / "match.html").exists())

            for location in (output, output / "lessons"):
                parser = ShowcaseAssets()
                content = (location / "index.html").read_text(encoding="utf-8")
                parser.feed(content)
                for asset in parser.assets:
                    path = urlsplit(asset)
                    self.assertFalse(path.scheme or path.netloc or path.path.startswith("/"), asset)
                    self.assertTrue((location / path.path).is_file(), asset)
            lessons = (output / "lessons" / "index.html").read_text(encoding="utf-8")
            self.assertIn("From a face vector to three people", lessons)
            self.assertTrue((output / "lessons" / "figures" / "baseline.svg").is_file())
            evidence = page.split('id="portfolio-data">', 1)[1].split("</script>", 1)[0]
            payload = json.loads(evidence)
            self.assertEqual(payload["trace"]["dimension"], 1764)
            photos = payload["trace"]["photos"]
            self.assertEqual(set(photos), {"collins", "hopper"})
            for photo in photos.values():
                vector = photo["vector"]
                self.assertEqual(len(vector), 1764)
                self.assertAlmostEqual(sum(value * value for value in vector), 1.0, places=6)
            self.assertEqual(len(payload["synthetic"]["models"]), 7)
            self.assertTrue((output / "static/portfolio/wgan-gp-generation.webp").is_file())
            for report in (payload[key] for key in ("synthetic", "lfw") if key in payload):
                for row in report["models"]:
                    self.assertNotIn("ranks", row["retrieval"])
