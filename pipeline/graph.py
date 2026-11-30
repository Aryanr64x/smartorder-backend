from langgraph.graph import StateGraph, END
from pipeline.state import State
from pipeline.agents.intent_detection_agent import detect_intent, intent_router
from pipeline.agents.greet_agent import greet
from pipeline.agents.faq_agent import faq
from pipeline.agents.guardrails_agent import reject
from pipeline.agents.dish_info_agent import resolve_dish, dish_status_router
from pipeline.agents.menu_retrieval_agent import (
    generate_query_embedding, get_nearest_menu_items,
    constraint_extractor, retrieval_strategy_decider, retriveal_strategy_router,
    query_constraints, database_used_router, fetch_db_details, fetch_loaded_db_details
)


graph = StateGraph(State)

graph.add_node('detect_intent', detect_intent)
graph.add_node('greet', greet)
graph.add_node('faq', faq)
graph.add_node('reject', reject)
graph.add_node('resolve_dish', resolve_dish)
graph.add_node('constraint_extractor', constraint_extractor)
graph.add_node('retrieval_strategy_decider', retrieval_strategy_decider)
graph.add_node('query_constraints', query_constraints)
graph.add_node('generate_query_embedding', generate_query_embedding)
graph.add_node('get_nearest_menu_items', get_nearest_menu_items)
graph.add_node('fetch_db_details', fetch_db_details)
graph.add_node('fetch_loaded_db_details', fetch_loaded_db_details)

graph.add_conditional_edges('detect_intent', intent_router, {
    'greet': 'greet',
    'menu_retrieval': 'constraint_extractor',
    'dish_info': 'resolve_dish',
    'faq': 'faq',
    'out_of_scope': 'reject'
})
graph.add_conditional_edges('resolve_dish', dish_status_router, {
    'found': END,                      # answer streamed outside, like menu replies
    'ambiguous': END,                  # static "Did you mean …?" + choices
    'not_found': 'constraint_extractor'  # search the menu for alternatives
})
graph.add_edge('constraint_extractor', 'retrieval_strategy_decider')
graph.add_conditional_edges('retrieval_strategy_decider', retriveal_strategy_router, {
    'hybrid': 'query_constraints',
    'query':  'query_constraints',
    'rag':    'generate_query_embedding',
    'fallback': 'reject'
})
graph.add_conditional_edges('query_constraints', retriveal_strategy_router, {
    'hybrid': 'generate_query_embedding',
    'query':  END,        # <-- stops here, generation happens outside
    'rag':    'generate_query_embedding',   # SQL matched nothing — retrieve semantically instead
    'fallback': 'reject'
})
graph.add_edge('generate_query_embedding', 'get_nearest_menu_items')
graph.add_conditional_edges('get_nearest_menu_items', database_used_router, {
    'yes': 'fetch_loaded_db_details',
    'no':  'fetch_db_details'
})
graph.add_edge('fetch_db_details', END)        # <-- stops here
graph.add_edge('fetch_loaded_db_details', END) # <-- stops here
graph.add_edge('greet', END)
graph.add_edge('faq', END)
graph.add_edge('reject', END)

graph.set_entry_point('detect_intent')
pipeline = graph.compile()

