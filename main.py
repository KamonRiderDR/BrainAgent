""" NOTE: entrance for agent flow.
Main file for running BrainAgent. Implemented with `langgraph` framework.

Functions:
    >>> agent_flow (): For single case agent flow.

Entrance:
    >>> main()

"""

import os
import sys
import argparse
import shutil
import glob
import csv
import copy

from graph.graph import *
from graph.state import *

from models.lm.model import PubMedBERTEncoder

from graph.node import *

from utils.args import *
from utils.utils import *

from rag.knowledge_base import KnowledgeBase
from rag.rag_hire import HierarchicalRAG
from rag.rag_case import RAGraphDB, RAGraph


# TOOLS = ["analysis_final"]
TOOLS = ["retrieve_knowledge", "retrieve_case", "analysis_final"]


DATABASE_PATH = "save/rag/merged.jsonl"

TMP_TRAJ_PATH = "save/tmp"
SAVE_TRAJ_PATH = "save/agent"

def save_intermediate_trajectory(args):
    """ move files from
        `./save/tmp/*.json` => 
        `./save/agent/{model_type}/k_{infer_k}/id/*.json` 

    """

    file_idx = args.data_path.split("/")[-1].replace(".json", "")
    dir_src = f"{args.root}/{TMP_TRAJ_PATH}"
    dir_dst = f"{args.root}/{SAVE_TRAJ_PATH}/{args.model_type}/k_{args.infer_k}/{file_idx}"
    os.makedirs(dir_dst, exist_ok=True)

    shutil.copytree(
        dir_src,
        dir_dst,
        dirs_exist_ok=True
    )

    print(f"save records for {args.data_path}")


def _agent_flow(args, graph, file_path=None):
    """ agent flow for single case """

    print(f"Begin inference for {args.data_path}.")
    args.data_path = file_path if file_path is not None else args.data_path
    cur_tools = copy.deepcopy(TOOLS)
    START = State(
        iteration=-1,
        is_analysis_graph=False,
        is_retrieve_case=False,
        is_retrieve_knowledge=False,
        observation="",
        question="",
        report="",
        think="",
        action="",
        analysis={},
        cur_tools=cur_tools,
        history={},
        prediction=""
    )
    result = graph.invoke(START)
    save_intermediate_trajectory(args)
    print(f"Finish inference for {args.data_path}.")
    
    with open(args.data_path, "r", encoding="utf-8") as f:
        json_ = json.loads(f.read())
    f.close()
    ground_truth = json_["label"]
    ground_truth = label2GT(ground_truth, args.data_path)
    prediction = result["prediction"]

    print(
        f"For {args.data_path}\n",
        f"Ground truth is: {ground_truth}\n",
        f"Prediction is: {prediction}"
    )

    return {
        "ground_truth": ground_truth,
        "prediction": prediction,
        "file_path": args.data_path
    }

def agent_flow_batch(args, graph):
    results_file = f"{args.root}/save/agent_results_{args.model_type}_{args.infer_k}.csv"
    json_files = glob.glob(os.path.join(args.root, "data/test", "**", "*.json"))
    dir_save_traj = f"{args.root}/{SAVE_TRAJ_PATH}/{args.model_type}/k_{args.infer_k}"

    for idx, file_path in enumerate(json_files):
        id = file_path.split("/")[-1].replace(".json", "")
        if os.path.isdir(f"{dir_save_traj}/{id}"):
            print(f"[{idx+1}/{len(json_files)}] File {id} already inferred, skip.")
            continue
        print(f"[{idx+1}/{len(json_files)}] Start inferring file: {file_path}")

        args.data_path = file_path
        results = _agent_flow(args, graph, file_path)
        dataset = file2dataset(file_path)

        with open(results_file, "a+", encoding="utf-8", newline="") as fp:
            csv_writer = csv.writer(fp)
            if not os.path.getsize(results_file):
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
        fp.close()
        time.sleep(args.interval)
    print("Finished.")

def main():
    # NOTE: make sure that file_path is in absolute path. 
    # DO IT IN THE BEGINNING.
    args = get_args()
    file_path = args.data_path.split("/")[-1]
    args.data_path = f"{args.root}/data/text_v2/{file_path}"

    # load in database
    kb_knowledge = KnowledgeBase(args)
    kb_knowledge.load_data(f"{args.root}/{DATABASE_PATH}")
    retriever_knowledge = HierarchicalRAG(args, kb_knowledge)

    kb_case = RAGraphDB(
                args,
                dir_report=f"{args.root}/data/cases",
                dir_logits=f"{args.root}/data/logits"
            )
    retriever_graph = RAGraph(args, kb_case)
    encoder = PubMedBERTEncoder(args)

    # build langgraph 
    print(args)
    graph = build_graph(args, retriever_knowledge, retriever_graph, encoder)

    agent_flow_batch(args, graph)


if __name__ == "__main__":
    main()
