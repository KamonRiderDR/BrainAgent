"""LLM inference and batch process."""
import os
import json
import time
import csv
from pathlib import Path

from graph.node import *
from utils.utils import *
from utils.args import *
from utils.prompts import *


PROMPT_DESCRIPTION = '''\
Each connected node pair follows (n1, n2, val) format, \
with n1, n2 indicating different nodes (brain regions) \
and val for connectsome strength between n1 and n2.
'''

PROJECT_ROOT = Path(__file__).resolve().parent

TRAJ_PATH = Path("save") / "agent"

DATASET_TEST_FILE = Path("data") / "dataset_test.txt"


def _remap_project_path(candidate, default_base):
	parts = candidate.parts
	project_name = PROJECT_ROOT.name

	if project_name in parts:
		project_idx = parts.index(project_name)
		relative_parts = parts[project_idx + 1 :]
		return PROJECT_ROOT.joinpath(*relative_parts) if relative_parts else PROJECT_ROOT

	for anchor in ("data", "save", "config", "prompts"):
		if anchor in parts:
			anchor_idx = parts.index(anchor)
			return PROJECT_ROOT.joinpath(*parts[anchor_idx:])

	return default_base


def _normalize_root(args):
	root = Path(getattr(args, "root", "") or PROJECT_ROOT)

	if root.exists():
		root = root.resolve()
	elif root.is_absolute():
		root = _remap_project_path(root, PROJECT_ROOT).resolve()
	else:
		root = _remap_project_path(root, PROJECT_ROOT / root).resolve()

	args.root = str(root)
	return root


def _resolve_data_path(path_str, root):
	path_str = str(path_str).strip()
	candidate = Path(path_str)

	if candidate.exists():
		return candidate.resolve()

	parts = candidate.parts
	root_name = root.name

	if root_name in parts:
		root_idx = parts.index(root_name)
		relative_parts = parts[root_idx + 1 :]
		rebuilt = root.joinpath(*relative_parts)
		if rebuilt.exists():
			return rebuilt.resolve()

	for anchor in ("data", "save", "config", "prompts"):
		if anchor in parts:
			anchor_idx = parts.index(anchor)
			rebuilt = root.joinpath(*parts[anchor_idx:])
			if rebuilt.exists():
				return rebuilt.resolve()

	return (root / candidate).resolve()


def _load_batch_files(root):
	json_files = []
	dataset_file = root / DATASET_TEST_FILE
	with dataset_file.open("r", encoding="utf-8") as f:
		for line in f:
			line = line.strip()
			if not line:
				continue
			json_files.append(_resolve_data_path(line, root))
	return json_files


def infer(args, model):
	""" LLM direct infer. No reflection nor function call. """
	root = _normalize_root(args)
	data_path = _resolve_data_path(args.data_path, root)
	args.data_path = str(data_path)

	prompt = prompt_infer(args, args.data_path)
	response = call_llm(
		model,
		prompt,
		prompt_sys="",
		model_type=args.model_type,
		thinking=args.thinking,
		temperature=args.temperature
	)
	response = parse_response(response)
	file = data_path.name
	save_dir = root / "save" / "infer" / args.model_type / f"k_{args.infer_k}"
	save_dir.mkdir(parents=True, exist_ok=True)
	with (save_dir / file).open("w+", encoding="utf-8") as f:
		f.write(json.dumps(response, indent=4, ensure_ascii=False))

	with data_path.open("r", encoding="utf-8") as f:
		json_ = json.loads(f.read())
	ground_truth = json_["label"]
	ground_truth = label2GT(ground_truth, args.data_path)
	prediction = response["prediction"]

	print(
		f"For {args.data_path}\t",
		f"Ground truth is: {ground_truth}\t",
		f"Prediction is: {prediction}"
	)

	return {
		"ground_truth": ground_truth,
		"prediction": prediction,
		"file_path": args.data_path
	}

def infer_batch(args, model):
	root = _normalize_root(args)
	results_file = root / "save" / f"infer_results_{args.model_type}_{args.infer_k}.csv"
	json_files = _load_batch_files(root)
	results_file.parent.mkdir(parents=True, exist_ok=True)

	for idx, file_path in enumerate(json_files):
		result_file = root / "save" / "infer" / args.model_type / f"k_{args.infer_k}" / file_path.name
		if result_file.exists():
			print(f"[{idx+1}/{len(json_files)}] File {file_path} already inferred, skip.")
			continue
		print(f"[{idx+1}/{len(json_files)}] Start inferring file: {file_path}")

		args.data_path = str(file_path)
		results = infer(args, model)
		dataset = file2dataset(str(file_path))

		with results_file.open("a+", encoding="utf-8", newline="") as fp:
			csv_writer = csv.writer(fp)
			if results_file.stat().st_size == 0:
				csv_writer.writerow([
					"dataset", 
					"file_path", 
					"ground_truth", 
					"prediction", 
					"timestamp"
				])

			csv_writer.writerow([
				dataset,
				results["file_path"],
				results["ground_truth"],
				results["prediction"],
				time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
			])
		time.sleep(args.interval)
	print("Finished.")



def reflect(args, model):
	""" Reflection for generation. Reflection is added after agent flow. """
	root = _normalize_root(args)
	data_path = _resolve_data_path(args.data_path, root)
	args.data_path = str(data_path)

	prompt = prompt_reflect_final_v2(args, args.data_path)

	response = call_llm(
		model,
		prompt,
		prompt_sys="",
		model_type=args.model_type,
		thinking=args.thinking,
		temperature=args.temperature
	)
	response = parse_response(response)

	with data_path.open("r", encoding="utf-8") as f:
		json_ = json.loads(f.read())
		ground_truth = json_["label"]
		ground_truth = label2GT(ground_truth, args.data_path)

	prediction_raw = response["prediction_raw"]
	prediction_refine = response["prediction_refined"]

	print(
		"=" * 20,
		f"\nFor {args.data_path}:\n"
		f"Ground truth: {ground_truth}\n"
		f"Raw prediction from LLM: {prediction_raw}\n"
		f"Refined prediction after reflection: {prediction_refine}\n",
		"=" * 20
	)

	data_idx = data_path.stem
	save_path = root / "save" / "agent" / args.model_type / f"k_{args.infer_k}" / data_idx / "analysis_reflect.json"
	save_path.parent.mkdir(parents=True, exist_ok=True)
	with save_path.open("w+", encoding="utf-8") as f:
		f.write(json.dumps(response, indent=4, ensure_ascii=False))

	return {
		"ground_truth": ground_truth,
		"prediction_raw": prediction_raw,
		"prediction_refine": prediction_refine,
		"file_path": args.data_path
	}


def reflect_batch(args, model):
	root = _normalize_root(args)
	results_file = root / "save" / f"agent_results_reflect_{args.model_type}_{args.infer_k}.csv"
	json_files = _load_batch_files(root)
	results_file.parent.mkdir(parents=True, exist_ok=True)

	for idx, file_path in enumerate(json_files):
		data_idx = file_path.stem
		reflect_path = root / "save" / "agent" / args.model_type / f"k_{args.infer_k}" / data_idx / "analysis_reflect.json"
		if reflect_path.exists():
			print(f"[{idx+1}/{len(json_files)}] File {file_path} already reflected, skip.")
			continue
		print(f"[{idx+1}/{len(json_files)}] Start reflecting file: {file_path}")

		args.data_path = str(file_path)
		results = reflect(args, model)
		dataset = file2dataset(str(file_path))

		with results_file.open("a+", encoding="utf-8", newline="") as fp:
			csv_writer = csv.writer(fp)
			if results_file.stat().st_size == 0:
				csv_writer.writerow([
					"dataset", 
					"file_path", 
					"ground_truth", 
					"prediction_raw", 
					"prediction_refine", 
					"timestamp"
				])

			csv_writer.writerow([
				dataset,
				results["file_path"],
				results["ground_truth"],
				results["prediction_raw"],
				results["prediction_refine"],
				time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
			])
		time.sleep(args.interval)
	print("Finished.")



def _check_files_and_clear(args):
	""" Clear cached files. Do it before batch processing. """
	root = _normalize_root(args)
	json_files = _load_batch_files(root)

	for file_path in json_files:
		data_idx = file_path.stem
		reflect_path = root / "save" / "agent" / args.model_type / f"k_{args.infer_k}" / data_idx / "analysis_reflect.json"
		if reflect_path.exists():
			print(f"{file_path} already reflected, deleted.")
			reflect_path.unlink()




if __name__ == "__main__":
	args = get_args()
	# args.infer_k = 1
	# _check_files_and_clear(args)

	model_ = create_model(args.model_type)
	# dataset_list = []
	# with open(f"{args.root}/data/dataset_test.txt", "r", encoding="utf-8") as f:
	# 	for line in f:
	# 		dataset_list.append(line.strip())
	# f.close()
	# args.data_path = dataset_list[0]

	# infer(args, model_)
	infer_batch(args, model_)
	# reflect(args, model_)
	# reflect_batch(args, model_)
