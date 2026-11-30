import json

from pipeline.prompts import intentDetectionPrompt
from models import llm
from pipeline.state import State

INTENTS = ("greet", "menu_retrieval", "dish_info", "faq", "out_of_scope")


def _parse(text: str) -> tuple[str, str | None]:
    """The model is asked for {"intent", "dish"} JSON. Small models sometimes
    wrap it in prose or answer with a bare intent, so fall back gracefully."""
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        try:
            data = json.loads(text[start:end + 1])
            intent = str(data.get("intent", "")).strip().lower()
            dish = data.get("dish")
            dish = dish.strip() if isinstance(dish, str) and dish.strip().lower() != "null" else None
            if intent in INTENTS:
                return intent, dish
        except (ValueError, AttributeError):
            pass
    lowered = text.lower()
    for intent in INTENTS:
        if intent in lowered:
            return intent, None
    return "menu_retrieval", None   # safest default: search the menu


def detect_intent(state: State):
    res = llm.invoke(intentDetectionPrompt.format_messages(
        query=state['input'], history=state.get('history', [])))
    state['intent'], state['dish_query'] = _parse(res.content)
    print("INTENT:", state['intent'], "| DISH:", state['dish_query'])
    return state

def intent_router(state: State):
    return state['intent']
