from pipeline.state import State

def reject(state: State):
    if state.get('dish_status') == 'not_found':
        # A dish_info question for a dish we couldn't find, and menu search found
        # nothing to suggest either.
        state['output'] = (f"Sorry, I couldn't find \"{state.get('dish_query')}\" on our menu. "
                           "Could you check the name, or tell me what you're in the mood for?")
        return state
    state['output'] = "I don't have information related to that. Please ask about the restaurant menu only !"
    return state
