from .state import State

MAX_ITER = 2
def route_action(state: State) -> str:
	if state["action"] == "analysis_final":
		return "analysis_final"
	if state["is_analysis_graph"] and state["is_retrieve_knowledge"] and state["is_retrieve_case"]:
		return "analysis_final"
	if state["iteration"] >= MAX_ITER:
		return "analysis_final"

	return "think"
