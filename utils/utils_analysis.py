""" Analysis for input graph data.

	- get_medical_analysis_metrics(data): For case-related metrics.

	- get_graph_analysis_metrics(data): For graph-related metrics.

"""
import torch
import torch_geometric.utils as pyg_utils
import networkx as nx
import numpy as np
from bct import (
    efficiency_bin, 
    charpath, 
    modularity_louvain_und,
    clustering_coef_bu, 
    assortativity_bin, 
    degrees_und
)

DMN_AAL90 = [25,26,27,28,29,30,31,32,33,34,35,36,
             67,68,69,70,71,72,73,74,75,76,77,78]
FPN_AAL90 = [1,2,3,4,5,6,7,8,
             51,52,53,54,55,56,57,58,59,60,61,62]

def get_medical_analysis_metrics(data):
	"""
		TBD.
	"""
	assert data.num_nodes == 90

	G = pyg_utils.to_networkx(data, to_undirected=True)
	A = nx.to_numpy_array(G, dtype=float)        

	# Avoid division by zero
	DIST_MAX = 1e6
	D = np.zeros_like(A)
	D[A > 0] = 1.0 / A[A > 0]                  
	D[A == 0] = DIST_MAX                          
	np.fill_diagonal(D, 0)                       

	actual_cc = clustering_coef_bu(A).mean()
	actual_cpl = charpath(D)[0]               

	deg = degrees_und(A).astype(int)
	if deg.mean() < 1.5 or deg.sum() == 0:
		sigma = 1.0
	else:
		rand_cc_list, rand_cpl_list = [], []
		for i in range(3):
			Gr = nx.configuration_model(deg, seed=i+42)
			Gr = nx.Graph(Gr)                    

			selfloop_edges = [e for e in Gr.edges() if e[0] == e[1]]
			Gr.remove_edges_from(selfloop_edges)

			Ar = nx.to_numpy_array(Gr, dtype=float)
			Dr = np.zeros_like(Ar)
			Dr[Ar > 0] = 1.0 / Ar[Ar > 0]
			Dr[Ar == 0] = DIST_MAX
			np.fill_diagonal(Dr, 0)

			rand_cc_list.append(clustering_coef_bu(Ar).mean())
			rand_cpl_list.append(charpath(Dr)[0])

		gamma  = actual_cc / (np.mean(rand_cc_list) + 1e-12)
		lambda_ = actual_cpl / (np.mean(rand_cpl_list) + 1e-12)
		sigma = gamma / lambda_

	ge = efficiency_bin(A)                                   
	_, Q = modularity_louvain_und(A)
	assort = assortativity_bin(A)

	# DMN 内部密度
	dmn_sub = A[np.ix_(DMN_AAL90, DMN_AAL90)]
	n = len(DMN_AAL90)
	dmn_intra = dmn_sub.sum() / (n * (n-1)) if n > 1 else 0.0

	# DMN-FPN 模块间密度
	inter_sub = A[np.ix_(DMN_AAL90, FPN_AAL90)]
	dmn_fpn = inter_sub.mean()

	return {
		"Small-worldness σ"          : round(float(sigma), 4),
		"Global Efficiency"          : round(float(ge), 4),
		"Characteristic Path Length" : round(float(actual_cpl), 4),
		"Modularity Q"               : round(float(Q), 4),
		"Avg Clustering Coefficient" : round(float(actual_cc), 4),
		"DMN intra-density"          : round(float(dmn_intra), 4),
		"DMN-FPN inter-density"      : round(float(dmn_fpn), 4),
		"Assortativity"              : round(float(assort), 4)
	}


def get_graph_analysis_metrics(data):
	assert data.num_nodes == 90

	G = pyg_utils.to_networkx(data, to_undirected=True)

	selfloops = [e for e in G.edges() if e[0] == e[1]]
	G.remove_edges_from(selfloops)

	A = nx.to_numpy_array(G, dtype=float)
	deg = np.sum(A, axis=0)
	n_edges = int(G.number_of_edges())  

	density = 2.0 * n_edges / (90 * 89) if n_edges > 0 else 0.0
	avg_degree = float(deg.mean())
	degree_std = float(deg.std())
	max_degree = int(deg.max()) if len(deg) > 0 else 0

	n_components = nx.number_connected_components(G)
	largest_cc_size = 0
	diameter = None
	if n_components > 0:
		largest_cc = max(nx.connected_components(G), key=len)
		largest_cc_size = len(largest_cc)
		if largest_cc_size > 1:
			try:
				diameter = nx.diameter(G.subgraph(largest_cc))
			except:
				diameter = None

	transitivity = nx.transitivity(G)
	avg_clustering = nx.average_clustering(G)

	try:
		degree_assort = nx.degree_assortativity_coefficient(G)
	except:
		degree_assort = 0.0

	if deg.sum() > 0:
		sorted_deg = np.sort(deg)
		n = len(sorted_deg)
		gini = (2 * np.sum((np.arange(1, n+1) * sorted_deg))) / (n * np.sum(sorted_deg)) - (n + 1) / n
		gini = round(float(gini), 4)
	else:
		gini = 0.0

	rc_max = 0.0
	try:
		rc_dict = nx.rich_club_coefficient(G, normalized=False)
		if rc_dict:
			rc_max = max(rc_dict.values())
	except Exception as e:
		rc_max = 0.0

	try:
		core_nodes = nx.k_core(G).number_of_nodes()
	except:
		core_nodes = 0

	left = set(range(45))
	right = set(range(45, 90))
	cross_edges = sum(1 for u, v in G.edges() 
						if (u in left and v in right) or (u in right and v in left))
	cross_ratio = cross_edges / max(1, n_edges) * 100

	top_deg_node = int(np.argmax(deg)) if deg.sum() > 0 else -1
	top_btw_node = -1
	try:
		btw = nx.betweenness_centrality(G, k=min(20, len(G)))
		if btw:
			top_btw_node = max(btw, key=btw.get)
	except:
		pass

	profile = {
		"Density (%)"                : round(density * 100, 3),
		"Number of Edges"            : n_edges,
		"Average Degree"             : round(avg_degree, 3),
		"Degree Std"                 : round(degree_std, 3),
		"Max Degree"                 : max_degree,
		"Connected Components"       : n_components,
		"Largest CC Size"            : largest_cc_size,
		"Diameter"                   : diameter,
		"Transitivity"               : round(transitivity, 4),
		"Avg Clustering"             : round(avg_clustering, 4),
		"Degree Assortativity"       : round(degree_assort, 4),
		"Degree Gini"                : gini,
		"Rich-club Max"              : round(float(rc_max), 4),
		"k-core Size"                : core_nodes,
		"Cross-Hemisphere Edges"     : cross_edges,
		"Cross-Hemisphere Ratio (%)" : round(cross_ratio, 2),
		"Top Hub Node (Degree)"      : top_deg_node,
		"Top Betweenness Node"       : top_btw_node if top_btw_node != -1 else None,
	}
	return profile

def metrics_to_markdown(metrics):
    lines = ["| 指标 | 值 |", "|------|------|"]
    for k, v in metrics.items():
        lines.append(f"| {k} | {v} |")
    return "\n".join(lines)