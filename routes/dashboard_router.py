from fastapi import APIRouter, HTTPException, Depends, UploadFile, File, Form
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from supabase_client import supabase
from menu_images import set_menu_image, clear_menu_image

dashboard_router = APIRouter()
bearer = HTTPBearer()

def get_restaurant_id(credentials: HTTPAuthorizationCredentials = Depends(bearer)) -> int:
    """Verify JWT and return restaurant_id for the authenticated user."""
    token = credentials.credentials
    try:
        # Verify token with Supabase — returns user if valid
        user_res = supabase.auth.get_user(token)
        if not user_res.user:
            raise HTTPException(status_code=401, detail="Invalid or expired token.")

        restaurant_res = (
            supabase.table("restaurants")
            .select("id")
            .eq("owner_id", user_res.user.id)
            .single()
            .execute()
        )
        if not restaurant_res.data:
            raise HTTPException(status_code=404, detail="No restaurant found.")

        return restaurant_res.data["id"]
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(status_code=401, detail="Invalid or expired token.")


@dashboard_router.get("/orders")
def get_orders(restaurant_id: int = Depends(get_restaurant_id)):
    """Fetch all orders for this restaurant with their menu items."""

    # Get orders
    orders_res = (
        supabase.table("orders")
        .select("*")
        .eq("restaurant_id", restaurant_id)
        .order("created_at", desc=True)
        .limit(50)
        .execute()
    )
    orders = orders_res.data or []

    if not orders:
        return {"orders": []}

    # For each order fetch its menu items via menu_orders join
    order_ids = [o["id"] for o in orders]
    menu_orders_res = (
        supabase.table("menu_orders")
        .select("order_id, menu_id, menu(name, price)")
        .in_("order_id", order_ids)
        .execute()
    )

    # Group menu items by order_id
    items_by_order: dict = {}
    for row in (menu_orders_res.data or []):
        oid = row["order_id"]
        if oid not in items_by_order:
            items_by_order[oid] = []
        items_by_order[oid].append({
            "menu_id": row["menu_id"],
            "name": row["menu"]["name"] if row.get("menu") else "Unknown",
            "price": row["menu"]["price"] if row.get("menu") else 0,
        })

    # Attach items to orders
    for order in orders:
        order["menu_items"] = items_by_order.get(order["id"], [])

    return {"orders": orders}


@dashboard_router.get("/tables")
def get_tables(restaurant_id: int = Depends(get_restaurant_id)):
    """List all tables for this restaurant, with a live order count per table."""
    tables_res = (
        supabase.table("tables")
        .select("*")
        .eq("restaurant_id", restaurant_id)
        .order("id")
        .execute()
    )
    tables = tables_res.data or []

    # Count active (not done) orders per table so the dashboard can show a badge.
    active_by_table: dict = {}
    if tables:
        orders_res = (
            supabase.table("orders")
            .select("table_id, status")
            .eq("restaurant_id", restaurant_id)
            .neq("status", "done")
            .execute()
        )
        for row in (orders_res.data or []):
            active_by_table[row["table_id"]] = active_by_table.get(row["table_id"], 0) + 1

    for t in tables:
        t["active_orders"] = active_by_table.get(t["id"], 0)

    return {"tables": tables}


@dashboard_router.post("/tables")
def create_table(restaurant_id: int = Depends(get_restaurant_id)):
    """Create a new table for this restaurant. The returned id is what the
    customer QR code encodes (?table=<id>)."""
    res = supabase.table("tables").insert({"restaurant_id": restaurant_id}).execute()
    if not res.data:
        raise HTTPException(status_code=500, detail="Failed to create table.")
    return {"table": res.data[0]}


@dashboard_router.delete("/tables/{table_id}")
def delete_table(table_id: int, restaurant_id: int = Depends(get_restaurant_id)):
    """Remove a table (only if it has no orders referencing it)."""
    owned = (
        supabase.table("tables")
        .select("id")
        .eq("id", table_id)
        .eq("restaurant_id", restaurant_id)
        .execute()
    )
    if not owned.data:
        raise HTTPException(status_code=404, detail="Table not found.")

    existing = supabase.table("orders").select("id").eq("table_id", table_id).limit(1).execute()
    if existing.data:
        raise HTTPException(status_code=409, detail="Table has orders and cannot be deleted.")

    supabase.table("tables").delete().eq("id", table_id).execute()
    return {"deleted": table_id}


@dashboard_router.patch("/orders/{order_id}/status")
def update_order_status(
    order_id: int,
    body: dict,
    restaurant_id: int = Depends(get_restaurant_id)
):
    """Update order status: pending → preparing → done"""
    new_status = body.get("status")
    if new_status not in ("pending", "preparing", "done"):
        raise HTTPException(status_code=400, detail="Invalid status.")

    # Verify order belongs to this restaurant
    order_res = (
        supabase.table("orders")
        .select("id")
        .eq("id", order_id)
        .eq("restaurant_id", restaurant_id)
        .single()
        .execute()
    )
    if not order_res.data:
        raise HTTPException(status_code=404, detail="Order not found.")

    supabase.table("orders").update({"status": new_status}).eq("id", order_id).execute()
    return {"order_id": order_id, "status": new_status}


# ── Menu photos ───────────────────────────────────────────────────────────────

@dashboard_router.get("/menu")
def get_menu(restaurant_id: int = Depends(get_restaurant_id)):
    """This restaurant's dishes, with their photo fields, for the menu editor."""
    res = (
        supabase.table("menu")
        .select("id, name, description, price, food_type, vegnonveg, image_url, image_source")
        .eq("restaurant_id", restaurant_id)
        .order("id")
        .execute()
    )
    return {"menu": res.data or []}


@dashboard_router.post("/menu/{menu_id}/image")
async def upload_menu_image(
    menu_id: int,
    image: UploadFile = File(...),
    source: str = Form("own"),
    restaurant_id: int = Depends(get_restaurant_id),
):
    """Set or replace a dish's photo. `source` is 'own' (taken at the restaurant)
    or 'library' (a generic photo of the dish, shown as "Representative photo")."""
    data = await image.read()
    item = set_menu_image(restaurant_id, menu_id, data, image.content_type or "", source)
    return {"item": item}


@dashboard_router.delete("/menu/{menu_id}/image")
def delete_menu_image(menu_id: int, restaurant_id: int = Depends(get_restaurant_id)):
    """Remove a dish's photo."""
    return {"item": clear_menu_image(restaurant_id, menu_id)}
