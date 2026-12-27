"""Build a local reference index from one image directory per person."""

import argparse
import sqlite3
import sys
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from .gallery import describe_reference
from .vision import IMAGE_EXTENSIONS, PhotoError, Vision


def build_index(source: Path, output: Path, budget: int, vision: Vision) -> tuple[int, int, int]:
    if not source.is_dir():
        raise ValueError(f"Reference directory does not exist: {source}")
    if budget < 1:
        raise ValueError("Use at least one photo per person.")
    output.parent.mkdir(parents=True, exist_ok=True)
    photos = people = skipped = 0
    with TemporaryDirectory(dir=output.parent) as work:
        pending = Path(work) / "gallery.sqlite"
        with closing(sqlite3.connect(pending)) as db:
            db.execute("CREATE TABLE metadata (encoder TEXT NOT NULL)")
            db.execute("CREATE TABLE photos (id INTEGER PRIMARY KEY, name TEXT, vector BLOB, portrait BLOB)")
            db.execute("INSERT INTO metadata VALUES (?)", (vision.signature,))

            for folder in sorted(source.iterdir()):
                if not folder.is_dir() or folder.name.startswith("."):
                    continue
                name = folder.name
                added = 0
                for photo in sorted(folder.iterdir()):
                    if not photo.is_file() or photo.suffix.lower() not in IMAGE_EXTENSIONS:
                        continue
                    try:
                        reference = describe_reference(name, photo, vision)
                    except (PhotoError, OSError) as exc:
                        print(f"Skipped {photo}: {exc}", file=sys.stderr)
                        skipped += 1
                        continue
                    db.execute("INSERT INTO photos (name, vector, portrait) VALUES (?, ?, ?)", (
                        reference.name, reference.vector.astype("<f4").tobytes(), reference.portrait,
                    ))
                    added += 1
                    if added == budget:
                        break
                photos += added
                people += bool(added)

            if photos == 0:
                raise ValueError("No usable single-face reference photos were found.")
            db.commit()
        pending.replace(output)
    return photos, people, skipped


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Directory containing one folder per person")
    parser.add_argument("output", type=Path, help="Output SQLite index file")
    parser.add_argument("--photos-per-person", type=int, default=8)
    args = parser.parse_args()
    try:
        photos, people, skipped = build_index(
            args.source, args.output, args.photos_per_person, Vision.from_environment(),
        )
    except (OSError, ValueError, sqlite3.Error) as exc:
        parser.exit(1, f"{exc}\n")
    print(f"Indexed {photos} photos for {people} people ({skipped} skipped) in {args.output}.")


if __name__ == "__main__":
    main()
