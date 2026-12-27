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
        if attribute:
            self.assets.append(dict(attrs)[attribute])


class ShowcaseTests(TestCase):
    def test_export_includes_relative_assets_and_excludes_upload_lab(self):
        with TemporaryDirectory() as directory:
            output = Path(directory) / "showcase"
            export_showcase(output)
            page = (output / "index.html").read_text(encoding="utf-8")

            self.assertIn("From a face vector to three people", page)
            self.assertNotIn('href="/match"', page)
            self.assertFalse((output / "match.html").exists())

            parser = ShowcaseAssets()
            parser.feed(page)
            self.assertIn("figures/baseline.svg", parser.assets)
            for asset in parser.assets:
                path = urlsplit(asset)
                self.assertFalse(path.scheme or path.netloc or path.path.startswith("/"), asset)
                self.assertTrue((output / path.path).is_file(), asset)
