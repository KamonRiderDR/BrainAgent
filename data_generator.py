"""NOTE: Data generation from LLM loop.

This file is for data generation via LLM loop. 
All the data are text and are stored in json format. Only use LLM API call here.

Functions:
    1. agent_flow(): generation from LLM to simulate BrainAgent loop.

    e.g. 
    >>> from data_generator import agent_flow
    >>> print(agent_flow(file_path="data/text/ADHD_929.json"))

    2. ra_graph_flow_batch(): generation of text report for RAGraph.

    3. rag_flow_batch(): generation of knowledge points for RAG.

"""

import os
import sys
import json
import time
import glob

from graph.node import *
from utils.utils import *
from utils.args import *

FUNCTION_TOOLS = {
    "retrieve_knowledge":   retreive_knowledge,
    "retrieve_case":        retreive_case
}

HISTORY = []

DATA_DESCRIPTION = \
''' each connected node pair follows (n1, n2, val) format, \
with n1, n2 indicating different nodes (brain regions) and \
val for connectsome strength between n1 and n2.
'''


# blocks for agent flow loop.
#* ======================== PROMPT FUNCTIONS ==================
#* demo for prompt understanding
def prompt_understanding(file_path="data/text/ADHD_929.json"):
    with open(file_path, "r", encoding="utf-8") as f:
        json_ = json.loads(f.read())

    json_["data_description"] = DATA_DESCRIPTION
    json_["data_modality"] = "fmri"

    with open("prompts/prompt_graph.txt", "r") as f:
        prompt_template = f.read()
    prompt = prompt_template.format(**json_)

    return prompt

#* demo for prompt think
def prompt_think(iteration=0):
    with open("prompts/prompt_think.txt", "r") as f:
        prompt_template = f.read()

    if not os.path.exists("save/test/understanding.json"):
        json_data = None
    else:
        with open("save/test/understanding.json", "r") as f:
            json_data = json.loads(f.read())
    if not os.path.exists(f"save/test/action_{iteration}.json"):
        json_act = None
    else:
        with open(f"save/test/action_{iteration}.json", "r") as f:
            json_act = json.loads(f.read())
    if not os.path.exists(f"save/test/report_{iteration}.json"):
        json_report = None
    else:
        with open(f"save/test/report_{iteration}.json", "r") as f:
            json_report = json.loads(f.read())

    with open("config/config.json", "r") as f:
        json_config = json.loads(f.read())

    data = json.dumps(json_data, ensure_ascii=False)
    report = json_report["report"] if json_report else None
    action = json_act["action"] if json_act else None
    observation = json_act["observation"] if json_act else None
    cur_tools = [tool for tool in json_config["tools"] if tool["function_call"] not in HISTORY]

    prompt = prompt_template.format(**{
        "data": data,
        "report": report,
        "action": action,
        "observation": observation,
        "tools": cur_tools
    })
    print(prompt)

    return prompt

#* demo for prompt action
def prompt_action(iteration=0):
    with open("prompts/prompt_action.txt", "r") as f:
        prompt_template = f.read()

    with open("save/test/understanding.json", "r") as f:
        json_data = json.loads(f.read())
    with open(f"save/test/report_{iteration}.json", "r") as f:
        json_report = json.loads(f.read())
    with open("config/config.json", "r") as f:
        json_configs = json.loads(f.read())

    data = json.dumps(json_data)
    think = json_report["think"] if json_report else None
    report = json_report["report"] if json_report else None
    cur_tools = [tool for tool in json_configs["tools"] if tool["function_call"] not in HISTORY]

    prompt = prompt_template.format(**{
        "data": data,
        "think": think,
        "report": report,
        "tools": cur_tools
    })

    return prompt

#* demo for prompt final analysis
def prompt_final_analysis(iteration=0, data_path="data/text/ADHD_931.json"):
    assert os.path.exists(data_path)

    with open("prompts/prompt_final.txt", "r") as f:
        prompt_template = f.read()

    with open("save/test/understanding.json", "r") as f:
        json_data = json.loads(f.read())
    with open(f"save/test/report_{iteration}.json", "r") as f:
        json_report = json.loads(f.read())

    data = json.dumps(json_data, ensure_ascii=False)
    report = json_report["report"] if json_report else None
    
    with open(data_path, "r") as f:
        json_raw_data = json.loads(f.read())

    prompt = prompt_template.format(**{
        "data": data, 
        "report": report,
        "dataset": json_raw_data["dataset"],
        "task": json_raw_data["task"],
        "label_1": json_raw_data["label_1"],
        "label_2": json_raw_data["label_2"]
    })

    return prompt

def prompt_reflect_understanding(file_path):
    """TODO

    Args:
        file_path (_type_): _description_

    Returns:
        str: _description_
    """
    data_info, llm_output = {}, {}
    with open(file_path, "r") as f:
        json_ = json.loads(f.read())
        data_info.update({
            "dataset": json_["dataset"],
            "task": json_["task"],
            "labels": [json_["label_1"], json_["label_2"]],
            "graph_info": json_["graph_info"]
        })
    f.close()

    with open("save/test/understanding.json", "r") as f:
        json_ = json.loads(f.read())
        llm_output["analysis"] = json_
    f.close()

    with open("prompts/prompt_reflect.txt", "r") as f:
        prompt_template = f.read()
        prompt = prompt_template.format(**{
            "data_info": data_info,
            "llm_output": llm_output
        })
    f.close()

    return prompt

def prompt_reflect_final(file_path):
    ''' Reflection module aims to check LLM generation. Use thinking model as judge.
    ADD reflection after understanding.

    Args:
        file_path(str): file path of raw data

    Returns:
        prompt(str): reflection prompt
    '''

    data_info, llm_output = {}, {}
    with open(file_path, "r") as f:
        json_ = json.loads(f.read())
        data_info.update({
            "dataset": json_["dataset"],
            "task": json_["task"],
            "labels": [json_["label_1"], json_["label_2"]],
            "graph_info": json_["graph_info"]
        })
    f.close()
    
    with open("save/test/understanding.json", "r") as f:
        json_ = json.loads(f.read())
        llm_output["analysis"] = json_
    f.close()
    with open("save/test/analysis.json", "r") as f:
        json_ = json.loads(f.read())
        llm_output.update(json_)
    f.close()

    with open("prompts/prompt_reflection.txt", "r") as f:
        prompt_template = f.read()
        prompt = prompt_template.format(**{
            "data_info": data_info,
            "llm_output": llm_output
        })
    f.close()

    return prompt

def agent_flow(
    file_path: str,
    model_type="ds",
    temperature=1.0,
    thinking=False,
    reflect=False,  
    interval=5
):
    """ A simple agent flow implementation for BrainAgent. No advanced module is used.
    Instead, only http call is utilized for LLM API call.

    Args:
        file_path (str): _description_
        model_type (str, optional): _description_. Defaults to "ds".
        thinking (bool, optional): _description_. Defaults to True.
        reflect (bool, optional): _description_. Defaults to False.
        interval (int, optional): _description_. Defaults to 5.
    """
    iteration = -1
    model = create_model(model=model_type)
    print("START OF AGENT FLOW...")

    #* understanding
    prompt = prompt_understanding(file_path)
    response = call_llm(
                    model, 
                    prompt, 
                    prompt_sys="", 
                    model_type=model_type, 
                    thinking=thinking, 
                    temperature=temperature
                )
    response = parse_response(response)
    print("=" * 30)
    print(f"Response from [understanding] is: \n{response}.\n")
    with open("save/test/understanding.json", "w+") as f:
        f.write(json.dumps(response, indent=4, ensure_ascii=False))
    f.close()
    print("=" * 30)
    
    #* reflect on understanding
    # default thinking model
    if reflect:
        time.sleep(interval*2)
        prompt = prompt_reflect_understanding(file_path)
        response = call_llm(
                        model, 
                        prompt, 
                        prompt_sys="", 
                        model_type=model_type, 
                        thinking=thinking,
                        temperature=temperature
                    )
        response = parse_response(response)
        print("=" * 30)
        print(f"Response from [reflect] is: \n{response}.\n")
        with open("save/test/understanding.json", "w+") as f:
            f.write(json.dumps(response, indent=4, ensure_ascii=False))
        f.close()
        print("=" * 30)

    while len(HISTORY) <= 3:
        #* think
        time.sleep(interval)
        prompt = prompt_think(iteration)
        response = call_llm(
                        model, 
                        prompt, 
                        prompt_sys="", 
                        model_type=model_type, 
                        thinking=thinking,
                        temperature=temperature
                    )
        response = parse_response(response)
        print("=" * 30)
        print(f"Response from [think] is: \n{response}.\n")
        iteration += 1
        with open(f"save/test/report_{iteration}.json", "w+") as f:
            f.write(json.dumps(response, indent=4, ensure_ascii=False))
        f.close()
        print(f"END OF REPORT {iteration}")
        print("=" * 30)

        #* action
        time.sleep(interval)
        prompt = prompt_action(iteration)
        response = call_llm(
                        model, 
                        prompt, 
                        prompt_sys="", 
                        model_type=model_type, 
                        thinking=thinking,
                        temperature=temperature
                    )
        response = parse_response(response)
        print("=" * 30)
        print(f"Response from [action] is: \n{response}.\n")
        with open(f"save/test/action_{iteration}.json", "w+") as f:
            f.write(json.dumps(response, indent=4, ensure_ascii=False))
        f.close()
        print(f"END OF ACTION {iteration}")
        
        #* observation
        time.sleep(interval)
        action = response["action"]
        HISTORY.append(action)
        if action == "analysis_final":
            break

        function_call = FUNCTION_TOOLS[action]
        observation = function_call(**response["args"])
        print("=" * 30)
        print(f"Response from [{action}] is :\n{observation}.\n")
        with open(f"save/test/action_{iteration}.json", "w+") as f:
            response["observation"] = observation
            f.write(json.dumps(response, indent=4, ensure_ascii=False))
        f.close()
        print(f"END OF OBSERVATION {iteration}")
        print("=" * 30)

    #* final analysis
    time.sleep(interval)
    prompt = prompt_final_analysis(iteration)
    response = call_llm(
                    model, 
                    prompt, 
                    prompt_sys="", 
                    model_type=model_type, 
                    thinking=thinking,
                    temperature=temperature
                )
    response = parse_response(response)
    print("=" * 30)
    print(f"Response from [final analysis] is: \n{response}.\n")
    with open(f"save/test/analysis.json", "w+") as f:
        f.write(json.dumps(response, indent=4, ensure_ascii=False))
    f.close()
    print(f"END OF FINAL ANALYSIS")
    print("=" * 30)

    #* reflect on final analysis
    if reflect:
        time.sleep(interval)
        prompt = prompt_reflect_final(file_path)
        response = call_llm(
                        model, 
                        prompt, 
                        prompt_sys="", 
                        model_type=model_type, 
                        thinking=thinking,
                        temperature=temperature
                    )
        response = parse_response(response)
        print("=" * 30)
        print(f"Response from [reflect] is: \n{response}.\n")
        with open("save/test/analysis_reflect.json", "w+") as f:
            f.write(json.dumps(response, indent=4, ensure_ascii=False))
        f.close()
        print("=" * 30)
        
    # json_case = {}
    # with open(file_path, "r") as f:
    #     json_ = json.loads(f.read())
    #     json_case["basic_info"] = {
    #         "dataset": json_["dataset"],
    #         "task": json_["task"],
    #         "label": json_["label"]
    #     }
    # with open("save/test/analysis.json", "r") as f:
    #     json_case.update(json.loads(f.read()))
    # f.close()
    # with open("save/test/understanding.json", "r") as f:
    #     json_ = json.loads(f.read())
    #     json_case["understanding"] = {
    #         "region": json_["region"],
    #         "sub-graph": json_["sub-graph"],
    #         "graph": json_["graph"]
    #     }
    # file_path_save = file_path.split("/")[-1]
    # file_path_save = f"assets/cases/{file_path_save}"
    # with open(file_path_save, "w+") as f:
    #     f.write(json.dumps(json_case, indent=4, ensure_ascii=False))
    # f.close()
    # print("END OF AGENT FLOW...")


# BELOW are implementation for report generation which are further used in RA4GFM module.
# prompt design
def prompt_ra_report(file_path: str, args=None):
    prompt_path = "prompts/case/prompt_generate.txt" if args is None else \
                    f"{args.root}/prompts/case/prompt_generate.txt"

    with open(prompt_path, "r") as f:
        prompt_template = f.read()
    f.close()
    with open(file_path, "r", encoding="utf-8") as f:
        json_ = json.loads(f.read())
    f.close()
    json_["data_description"] = DATA_DESCRIPTION
    json_["ground_truth"] = label2GT(json_["label"], json_["dataset"])
    json_["data_modality"] = "fmri"
    prompt = prompt_template.format(**json_)

    return prompt

def prompt_ra_report_judge(file_path: str, args=None):
    file_ = file_path.split("/")[-1].split(".")[0]
    prompt_path = "prompts/case/prompt_judge.txt" if args is None else \
                    f"{args.root}/prompts/case/prompt_judge.txt"
    analysis_path = "save/ra_case/{file_}/analysis.json/" if args is None else \
                    f"{args.root}/save/ra_case/{file_}/analysis.json"
    
    with open(prompt_path, "r") as f:
        prompt_template = f.read()
    contents = {}
    f.close()
    with open(file_path, "r", encoding="utf-8") as f:
        json_ = json.loads(f.read())
    f.close()    
    with open(analysis_path, "r") as f:
        json_analysis = json.loads(f.read())
    f.close()

    contents.update(json_)
    contents["data_description"] = DATA_DESCRIPTION
    contents["ground_truth"] = label2GT(json_["label"], json_["dataset"])
    contents["data_modality"] = "fmri"
    contents["llm_analysis_report"] = json_analysis

    prompt = prompt_template.format(**contents)
    return prompt

def ra_graph_flow(
    file_path: str,
    model_type="ds",
    temperature=1.0,
    thinking=False,
    search=False,
    interval=5
):
    """ Agent flow for report generation and refinement. (Just for test.)
    Qwen3-searching for report, then Deepseek for judge.
    """
    prompt_analysis = prompt_ra_report(file_path)
    model = create_model(model="qwen")
    response = call_llm(
                    model, 
                    prompt_analysis, 
                    prompt_sys="", 
                    model_type="qwen", 
                    thinking=False,
                    temperature=temperature,
                    search=search
                )
    response = parse_response(response)
    print(response)
    print("=" * 30)
    with open("save/tmp_case/analysis.json", "w+") as f:
        f.write(json.dumps(response, indent=4, ensure_ascii=False))
    f.close()

    time.sleep(interval)
    prompt_judge = prompt_ra_report_judge(file_path)
    model = create_model(model_type)
    response = call_llm(
                    model, 
                    prompt_judge, 
                    prompt_sys="", 
                    model_type=model_type, 
                    thinking=thinking,
                    temperature=temperature,
                    search=search
                )
    response = parse_response(response)
    print(response)
    print("=" * 30)
    with open("save/tmp_case/analysis_refine.json", "w+") as f:
        f.write(json.dumps(response, indent=4, ensure_ascii=False))
    f.close()


def _ra_graph_flow(args):
    # report generation
    print(f"\tBegin report generation for {args.data_path}")
    # data_path = f"{args.root}/{args.data_path}"
    data_path = args.data_path
    prompt_ra = prompt_ra_report(data_path, args)
    model = create_model(model="qwen")
    response = call_llm(
        model, 
        prompt_ra, 
        prompt_sys="", 
        model_type="qwen", 
        thinking=args.thinking,
        temperature=args.temperature
    )
    response = parse_response(response)
    dst_dir = args.data_path.split("/")[-1].split(".")[0]
    dst_dir = f"{args.root}/save/ra_case/{dst_dir}"
    os.makedirs(dst_dir, exist_ok=True)

    with open(f"{dst_dir}/analysis.json", "w+") as f:
        f.write(json.dumps(response, indent=4, ensure_ascii=False))
    f.close()
    print(f"\tEnd of report generation for {args.data_path}")

    # report judgement
    time.sleep(args.interval)
    print(f"\tBegin judge generation for {args.data_path}")
    prompt_judge = prompt_ra_report_judge(data_path, args)
    model = create_model(model="ds")
    response = call_llm(
        model, 
        prompt_judge, 
        prompt_sys="", 
        model_type="ds", 
        thinking=args.thinking,
        temperature=args.temperature,
    )
    response = parse_response(response)
    with open(f"{dst_dir}/analysis_refine.json", "w+") as f:
        f.write(json.dumps(response, indent=4, ensure_ascii=False))
    f.close()
    print(f"\tEnd of judge generation for {args.data_path}")

    with open(f"{args.root}/save/ra_cache.txt", "a+", encoding="utf-8") as f:
        f.write(f"{args.data_path}\n")
    f.close()

def ra_graph_flow_batch(args):
    caches = set()
    with open(f"{args.root}/save/ra_cache.txt", "r", encoding="utf-8") as f:
        for line in f:
            caches.add(line.strip())
    f.close()
    json_files = glob.glob(f"{args.root}/data/text_v2/*.json")

    for idx, file_path in enumerate(json_files):
        if file_path in caches:
            print(f"[{idx+1}/{len(json_files)}] File {file_path} already inferred, skip.")
            continue

        print(f"[{idx+1}/{len(json_files)}] Start inferring file: {file_path}")
        args.data_path = file_path
        _ra_graph_flow(args)
        caches.add(file_path)
        time.sleep(args.interval)


# Below are RAG flow.
# Extract knowledge points from source data. (medical books, papers)

def prompt_knowledge_extract(file_path: str, text: str):
    with open(file_path, "r", encoding="utf-8") as f:
        prompt_template = f.read()
    f.close()
    text_ = {"text": text}
    return prompt_template.format(**text_)


def rag_flow(
    content: str,
    model_type="ds",
    temperature=1.0,
    thinking=False,
    search=False,
    interval=5
):
    prompt_path = "prompts/rag/prompt_know_extraction.txt"
    prompt = prompt_knowledge_extract(prompt_path, content)
    model = create_model(model_type)

    response = call_llm(
                    model, 
                    prompt, 
                    prompt_sys="", 
                    model_type=model_type, 
                    thinking=thinking,
                    temperature=temperature,
                    search=search
                )
    response = parse_response(response)
    print(response["datas"])
    return response



# ==================== Code for test ====================

def _test():
    with open("assets/raw_data/dsm5/dsm5_extracted.json", "r", encoding="utf-8") as f:
        json_ = json.loads(f.read())
    f.close()
    
    contents = json_["pages"]
    file_path = "prompts/rag/prompt_know_extraction.txt"
    content = contents[145]["content"]
    
    prompt = prompt_knowledge_extract(file_path, content)
    print(prompt)
    

def _test_agent_flow():
    file_path = "data/text/ADHD_492.json"
    agent_flow(file_path, model_type="ds", temperature=0.6, reflect=True)
    with open(file_path, "r") as f:
        json_ = json.loads(f.read())
        label = json_["label"]
        print(f"Ground Truth is: {label}.")
    f.close()
    with open("save/test/analysis.json", "r") as f:
        json_ = json.loads(f.read())
        pred = json_["prediction"]
        print(f"Predciton is: {pred}.")
    f.close()
    with open("save/test/analysis_reflect.json", "r") as f:
        json_ = json.loads(f.read())
        pred = json_["prediction"]
        print(f"Reflect Prediction is: {pred}.")


if __name__ == "__main__":
    args = get_args()
    _test()



