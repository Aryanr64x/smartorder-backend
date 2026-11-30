"""dish_info intent: the guest asks about ONE dish ("tell me about chilli paneer",
"is the second one spicy?", "what's in manchow soup?").

resolve_dish (graph node) works out which dish is meant and loads its row.
The answer itself is streamed by dish_info_streaming, called from chat_router,
like the other generation steps.
"""
import threading
import time

from models import llm
from pipeline.dish_match import resolve
from pipeline.prompts import dishInfoPrompt
from pipeline.state import State
from supabase_client import supabase

# Whole menu per restaurant, cached briefly: matching needs every dish name,
# and menus are small (tens to a few hundred rows). The short TTL picks up
# edits (prices, photos) without a restart.
_MENU_TTL_SECONDS = 60
_menu_cache: dict[int, tuple[float, list[dict]]] = {}
_menu_lock = threading.Lock()


def _menu(restaurant_id: int) -> list[dict]:
    now = time.monotonic()
    with _menu_lock:
        hit = _menu_cache.get(restaurant_id)
        if hit and now - hit[0] < _MENU_TTL_SECONDS:
            return hit[1]
    rows = (
        supabase.table("menu").select("*")
        .eq("restaurant_id", restaurant_id).execute().data or []
    )
    with _menu_lock:
        _menu_cache[restaurant_id] = (now, rows)
    return rows


def _join_names(rows: list[dict]) -> str:
    names = [r["name"] for r in rows]
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " or " + names[-1]


def resolve_dish(state: State):
    status, rows = resolve(
        state["input"], state.get("dish_query"),
        _menu(state["restaurant_id"]), state.get("shown_item_ids") or [],
    )
    state["dish_status"] = status
    print("DISH:", state.get("dish_query"), "->", status, [r["name"] for r in rows])

    if status == "found":
        state["items"] = rows
        state["view"] = "detail"
    elif status == "ambiguous":
        # Ask instead of guessing; the choices come back as tappable cards.
        state["items"] = rows
        state["output"] = (
            f"Did you mean {_join_names(rows)}?" if rows
            else "Which dish would you like to know about?"
        )
    # not_found: falls through to menu retrieval, which suggests alternatives.
    return state


def dish_status_router(state: State):
    return state["dish_status"]


def _dish_facts(row: dict) -> str:
    veg = row.get("vegnonveg")
    lines = [
        f"Name: {row['name']}",
        f"Course: {row.get('food_type') or 'not provided'}",
        f"Veg / non-veg: {'veg' if veg else 'non-veg' if veg is not None else 'not provided'}",
        f"Price: ₹{row['price']}" if row.get("price") is not None else "Price: not provided",
        f"Description: {(row.get('description') or '').strip() or 'not provided'}",
    ]
    return "\n".join(lines)


def dish_info_streaming(state: State):
    """Called outside the graph for the streaming path."""
    return llm.stream(dishInfoPrompt.format_messages(
        dish=_dish_facts(state["items"][0]), query=state["input"],
        history=state.get("history", []), restaurant_name=state["restaurant_name"]))
