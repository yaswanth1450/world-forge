
import json
import hashlib
from pathlib import Path
from collections import Counter

from PIL import Image

ROOT = Path("data/raw")


def inspect_files(dataset: str):
    folder = ROOT / dataset

    print(f"\n{'=' * 55}")
    print(f"DATASET: {dataset.upper()}")
    print(f"{'=' * 55}")

    files = [p for p in folder.rglob("*") if p.is_file()]
    print(f"Total files: {len(files)}")

    extensions = Counter(
        p.suffix.lower() or "[no extension]" for p in files
    )
    print("\nFile types:")
    for ext, count in extensions.most_common():
        print(f"  {ext}: {count}")

    total_size = sum(p.stat().st_size for p in files)
    print(f"\nTotal size: {total_size / (1024**2):.2f} MB")

    # Inspect JSON files
    json_files = list(folder.rglob("*.json"))
    print(f"\nJSON files: {len(json_files)}")

    for path in json_files[:5]:
        try:
            data = json.loads(path.read_text())
            print(f"\n{path}:")
            if isinstance(data, dict):
                print("  Keys:", list(data.keys())[:30])
            elif isinstance(data, list):
                print("  Records:", len(data))
        except Exception as exc:
            print(f"  Invalid JSON: {exc}")

    # Inspect image files
    image_files = [
        p for p in files
        if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    ]

    print(f"\nImage files: {len(image_files)}")

    for path in image_files[:5]:
        try:
            with Image.open(path) as img:
                print(f"  {path.name}: {img.size}, {img.mode}")
        except Exception as exc:
            print(f"  Invalid image {path}: {exc}")

    # Inspect empty files
    empty = [str(p) for p in files if p.stat().st_size == 0]
    print(f"\nEmpty files: {len(empty)}")
    for path in empty[:10]:
        print(" ", path)


if __name__ == "__main__":
    for name in ["vpt", "armbench", "droid"]:
        inspect_files(name)
