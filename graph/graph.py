from langgraph.graph import StateGraph, START, END

from graph.state import State
from graph.node import *
from graph.edge import *

from rag.knowledge_base import KnowledgeBase
from rag.rag_hire import HierarchicalRAG


def build_graph(args, retriever_rag=None, retriever_case=None, encoder=None):
	""" build agent langgraph. Main pipeline:
				START	-> analysis_graph	 -> (reflection)
						-> (think -> report) -> retrieve_1
						-> (think -> report) -> retrieve_2
						-> (think -> report) -> analysis_final -> (reflection) -> 
				END
	"""

	graph = StateGraph(State)
	
	model = create_model(args.model_type)
	model_tool = create_model("tool")
	nodes = build_nodes(args, model, retriever_rag, retriever_case, encoder, model_tool)

	graph.add_node("analysis_graph", nodes["analysis_graph"])
	graph.add_node("think", nodes["think"])

	graph.add_node("action", nodes["action"])
	graph.add_node("analysis_final", nodes["analysis_final"])

	if args.reflect == True:
		print("Loading reflection node and edges ...")
		graph.add_node("reflect_understanding", nodes["reflect_understanding"])
		graph.add_node("reflect_final", nodes["reflect_final"])

	graph.add_edge(START, "analysis_graph")
	if args.reflect == True:
		graph.add_edge("analysis_graph", "reflect_understanding")
		graph.add_edge("reflect_understanding", "think")
	else:
		graph.add_edge("analysis_graph", "think")
	graph.add_edge("think", "action")
	graph.add_conditional_edges(
		"action", 
		route_action,
		{"think": "think", "analysis_final": "analysis_final"}
	)

	if args.reflect == True:
		graph.add_edge("analysis_final", "reflect_final")
		graph.add_edge("reflect_final", END)
	else:
		graph.add_edge("analysis_final", END)

	return graph.compile()