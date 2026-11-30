"""Dish photos: upload to Supabase Storage and point a menu row at them.

Photos live in the public bucket `menu-images` (created by
migrations/001_menu_images.sql) at `<restaurant_id>/<menu_id>-<random>.<ext>`.
The random suffix gives every upload a new URL, so a replaced photo is never
served stale from the CDN / browser cache.

Every function is scoped by restaurant_id: a restaurant can only touch its own
dishes, mirroring how the chat and order paths scope the menu.
"""
import os
import uuid

from fastapi import HTTPException

from supabase_client import supabase

BUCKET = "menu-images"
MAX_BYTES = 5 * 1024 * 1024
SOURCES = ("own", "library")
EXTENSIONS = {"image/jpeg": "jpg", "image/png": "png", "image/webp": "webp"}

_PUBLIC_PREFIX = (
    f"{os.environ['SUPABASE_URL'].rstrip('/')}/storage/v1/object/public/{BUCKET}/"
)


def _menu_row(restaurant_id: int, menu_id: int) -> dict:
    res = (
        supabase.table("menu")
        .select("id, image_url")
        .eq("id", menu_id)
        .eq("restaurant_id", restaurant_id)
        .limit(1)
        .execute()
    )
    if not res.data:
        raise HTTPException(status_code=404, detail="Dish not found.")
    return res.data[0]


def _delete_object(image_url: str | None) -> None:
    """Remove the old photo from our bucket. URLs that aren't ours (pasted from
    elsewhere) are left alone. Best-effort: a leftover file only costs storage."""
    if not image_url or not image_url.startswith(_PUBLIC_PREFIX):
        return
    try:
        supabase.storage.from_(BUCKET).remove([image_url[len(_PUBLIC_PREFIX):]])
    except Exception as e:
        print(f"[menu_images] could not delete old photo {image_url}: {e}")


def set_menu_image(
    restaurant_id: int,
    menu_id: int,
    data: bytes,
    content_type: str,
    source: str = "own",
) -> dict:
    """Upload `data` as the photo for one dish and return the updated row."""
    if source not in SOURCES:
        raise HTTPException(status_code=400, detail="source must be 'own' or 'library'.")
    ext = EXTENSIONS.get(content_type)
    if not ext:
        raise HTTPException(status_code=415, detail="Use a JPEG, PNG or WebP image.")
    if not data:
        raise HTTPException(status_code=400, detail="Empty file.")
    if len(data) > MAX_BYTES:
        raise HTTPException(status_code=413, detail="Image must be 5 MB or smaller.")

    row = _menu_row(restaurant_id, menu_id)

    path = f"{restaurant_id}/{menu_id}-{uuid.uuid4().hex[:8]}.{ext}"
    supabase.storage.from_(BUCKET).upload(
        path=path,
        file=data,
        file_options={"content-type": content_type, "cache-control": "31536000"},
    )
    url = _PUBLIC_PREFIX + path

    res = (
        supabase.table("menu")
        .update({"image_url": url, "image_source": source})
        .eq("id", menu_id)
        .eq("restaurant_id", restaurant_id)
        .execute()
    )
    _delete_object(row.get("image_url"))
    return res.data[0]


def clear_menu_image(restaurant_id: int, menu_id: int) -> dict:
    """Remove a dish's photo; the guest app then shows it without one."""
    row = _menu_row(restaurant_id, menu_id)
    res = (
        supabase.table("menu")
        .update({"image_url": None, "image_source": None})
        .eq("id", menu_id)
        .eq("restaurant_id", restaurant_id)
        .execute()
    )
    _delete_object(row.get("image_url"))
    return res.data[0]
