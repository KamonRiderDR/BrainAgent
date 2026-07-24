""" Load RAG functions for BrainAgent. (Just for test,early version, deprecated)

"""


import os
import sys
import json


def retreive_knowledge(
	key: list[str],
	retrieve_path: str="",
	k: int=5
):
	""" Retreive knowledge from knowledge base.
	"""
	return [
		"Infant rs-fMRI scans (6–811 days, n = 612 from 248 subjects) show that functional connections involving frontal, parietal and occipital lobes carry the strongest age-related signal.",
		"Edge-based/path-based graph representations of rs-FC outperform node-based models: age prediction error drops by at least 5.3 days and sex classification accuracy rises by ≥1.4%.",
		"Introducing heterogeneous path types (frontal, parietal, temporal, occipital, insular, plus shared base type) into the network yields lower MAE and higher ACC than homogeneous path graphs.",
		"Visualised learned connections reveal that long-range frontal–parietal and frontal–occipital paths increase with age in the first two post-natal years.",
		"Sex differences are most reliably encoded in inter-lobar paths linking insular and occipital regions, with girls showing stronger short-range parietal–occipital coupling than boys.",
		"Multi-hop paths (≤2 hops) capture sufficient developmental information; adding higher-hop paths does not improve age or sex prediction.",
		"Shared ‘base’ path features are essential—removing them increases age prediction error by ≥8.4 days, indicating common cross-region information is critical.",
		"Gradients back-propagated through the model highlight that the strength, not merely the presence, of frontal and parietal paths changes linearly with chronological age.",
		"Prediction confidence is highest for scans > 2 years and lowest for neonates (<1 year), mirroring rapid maturation of the functional network after birth.",
		"The same set of paths (frontal–parietal and frontal–occipital) that best predict age also reappear as top discriminative features for sex, suggesting overlapping neurodevelopmental substrates."
	]

def retreive_case(
	data,
	retrieve_path: str="",
	k: int=5
):
	root = "/home/dongrui/code/RABrain/assets/cases"
	file_paths = []

	for root, dirs, files in os.walk(root):
		for file in files:
			file_path = os.path.join(root, file)
			file_paths.append(file_path)

	results = []
	for file_path in file_paths:
		with open(file_path, "r") as f:
			# case = json.load(f)
			results.append(f.read())
	f.close()

	return results


FUNCTION_TOOLS = {
	"retrieve_knowledge": retreive_knowledge,
	"retrieve_case": retreive_case
}