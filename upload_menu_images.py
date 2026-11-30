"""Bulk-attach dish photos from a folder — for onboarding a restaurant.

Name each file after the dish it shows; matching ignores case, spaces and
punctuation, so "Chilli Paneer.jpg", "chilli-paneer.png" and "chilli_paneer.webp"
all match the dish "Chilli Paneer".

    .venv/bin/python upload_menu_images.py <folder> --restaurant 2
    .venv/bin/python upload_menu_images.py <folder> --restaurant 2 --source library
    .venv/bin/python upload_menu_images.py <folder> --restaurant 2 --dry-run

--source own      photos taken at this restaurant (default)
--source library  generic photos of the dish; the guest app tags them
                  "Representative photo"

Needs migrations/001_menu_images.sql to have been run once.
"""
import argparse
import mimetypes
import re
import sys
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from menu_images import EXTENSIONS, set_menu_image  # noqa: E402  (needs env loaded)
from supabase_client import supabase  # noqa: E402


def key(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--restaurant", type=int, required=True)
    ap.add_argument("--source", choices=("own", "library"), default="own")
    ap.add_argument("--dry-run", action="store_true", help="show the matches, upload nothing")
    args = ap.parse_args()

    rows = (
        supabase.table("menu").select("id, name")
        .eq("restaurant_id", args.restaurant).execute().data or []
    )
    dishes = {key(r["name"]): r for r in rows}
    if not dishes:
        print(f"No dishes found for restaurant {args.restaurant}.")
        return 1

    files = sorted(p for p in args.folder.iterdir()
                   if mimetypes.guess_type(p.name)[0] in EXTENSIONS)
    matched = set()
    for f in files:
        dish = dishes.get(key(f.stem))
        if not dish:
            print(f"  ?  {f.name}: no dish with this name")
            continue
        matched.add(dish["id"])
        if args.dry_run:
            print(f"  ✓  {f.name} → {dish['name']} (#{dish['id']})")
            continue
        set_menu_image(args.restaurant, dish["id"], f.read_bytes(),
                       mimetypes.guess_type(f.name)[0], args.source)
        print(f"  ↑  {f.name} → {dish['name']} (#{dish['id']})")

    missing = [r["name"] for r in rows if r["id"] not in matched]
    print(f"\n{len(matched)} of {len(rows)} dishes have a file in this folder.")
    if missing:
        print("No photo for: " + ", ".join(missing))
    return 0


if __name__ == "__main__":
    sys.exit(main())
