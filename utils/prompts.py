""" Load in different prompts.
NOTE: For regular prompts, use absolute path of each data !!!

"""

import os
import sys
import json
import pandas as pd


TOOL_TEMPLATE = """<function_call>{function_call}</function_call>\n<args>{args}</args>\n<description>{description}</description>"""


PROMPT_DATA_DESCRIPTION = '''\
Each connected node pair follows (n1, n2, val) format, \
with n1, n2 indicating different nodes (brain regions) \
and val for connectsome strength between n1 and n2.
'''


_label_transforms = {
    "ADHD": {
        0: "HC",
        1: "ADHD"
    },
    "ASD": {
        0: "HC",
        1: "ASD"
    },
    "MDD": {
        0: "HC",
        1: "MDD"
    },
    "HCP": {
        0: "female",
        1: "male",
    },
    "ABIDE": {
        0: "HC",
        1: "ASD"
    },
    "zhongdaxinxiang": {
        0: "HC",
        1: "MDD"
    }
}

_label_transforms_reverse = {
    "ADHD": {
        "HC": 0,
        "ADHD": 1
    },
    "ASD": {
        "HC": 0,
        "ASD": 1
    },
    "MDD": {
        "HC": 0,
        "MDD": 1
    },
    "HCP": {
        "female": 0,
        "male": 1
    },
    "ABIDE": {
        "HC": 0,
        "ASD": 1
    },
    "zhongdaxinxiang": {
        "HC": 0,
        "MDD": 1
    }
}

def label2GT(label: int, data_type: str):
    """int -> str"""
    if "ADHD" in data_type:
        return _label_transforms["ADHD"][label]
    elif "ASD" in data_type:
        return _label_transforms["ASD"][label]
    elif "MDD" in data_type:
        return _label_transforms["MDD"][label]
    elif "HCP" in data_type:
        return _label_transforms["HCP"][label]
    elif "ABIDE" in data_type:
        return _label_transforms["ABIDE"][label]
    elif "zhongdaxinxiang" in data_type:
        return _label_transforms["zhongdaxinxiang"][label]
    else:
        return "HC"

def GT2label(ground_truth: str, data_type: str):
    """str -> int"""
    if "ADHD" in data_type:
        return _label_transforms_reverse["ADHD"][ground_truth]
    elif "ASD" in data_type:
        return _label_transforms_reverse["ASD"][ground_truth]
    elif "MDD" in data_type:
        return _label_transforms_reverse["MDD"][ground_truth]
    elif "HCP" in data_type:
        return _label_transforms["HCP"][ground_truth]
    elif "ABIDE" in data_type:
        return _label_transforms_reverse["ABIDE"][ground_truth]
    elif "zhongdaxinxiang" in data_type:
        return _label_transforms_reverse["zhongdaxinxiang"][ground_truth]
    else:
        return 0

def file2dataset(file_path: str):
    """str -> str"""
    if "ADHD" in file_path:
        return "ADHD"
    elif "ASD" in file_path:
        return "ASD"
    elif "MDD" in file_path:
        return "MDD"
    elif "HCP" in file_path:
        return "HCP"
    elif "ABIDE" in file_path:
        return "ABIDE"
    elif "zhongdaxinxiang" in file_path:
        return "zhongdaxinxiang"
    else:
        return "unknown"


# =================================================================
# Below are prompt template setting functions.
# NOTE: For all prompt template, use absolute path !!!
# v2.0 prompt understanding loading. Add statistical analysis
def prompt_understanding(args, file_path="data/text/ADHD_929.json", statistic=False):
    # return prompt(str)
    with open(file_path, "r", encoding="utf-8") as f:
        json_ = json.loads(f.read())

    ground_truth = label2GT(json_["label"], file_path)
    print(f"Ground truth is: {ground_truth}")

    json_["data_description"] = \
    ''' each connected node pair follows (n1, n2, val) format, \
        with n1, n2 indicating different nodes (brain regions) and \
        val for connectsome strength between n1 and n2.
    '''
    json_["data_modality"] = "fmri"

    if statistic is True:
        suffix = f"{args.root}/data/text_v2"
        
        # 修复1：先把 Windows 的反斜杠统统换成正斜杠，再提取文件名
        clean_path = str(file_path).replace("\\", "/")
        file_name = clean_path.split("/")[-1]
        query_file_path = f"{suffix}/{file_name}"
        
        csv_path_medical = f"{args.root}/data/statistics/analysis_medical.csv"
        csv_path_graph = f"{args.root}/data/statistics/analysis_graph.csv"
        
        # 修复2：安全处理 medical 找不到数据的情况
        df_medical = pd.read_csv(csv_path_medical)
        matched_row_m = df_medical[df_medical["src_file_path"] == query_file_path]
        
        result_str_m = ""
        if matched_row_m.empty:
            print(f"No medical statistics found for file {query_file_path}.")
        else:
            data_m = matched_row_m.drop('src_file_path', axis=1).iloc[0]
            result_line_m = []
            for column, value in data_m.items():
                result_line_m.append(f"{column}:\t{value}\n")
            result_str_m = "".join(result_line_m)
        
        # 修复2：安全处理 graph 找不到数据的情况
        df_graph = pd.read_csv(csv_path_graph)
        matched_row_g = df_graph[df_graph["src_file_path"] == query_file_path]
        
        result_str_g = ""
        if matched_row_g.empty:
            print(f"No graphical statistics found for file {query_file_path}.")
        else:
            data_g = matched_row_g.drop('src_file_path', axis=1).iloc[0]
            result_line_g = []
            # 修复3：将错误的 {value} 改为正确的 {line}
            for column, line in data_g.items():
                result_line_g.append(f"{column}:\t{line}\n")
            result_str_g = "".join(result_line_g)

        statistical_results = f"""Medical statistical analysis:\n{result_str_m}\nGraphical statistical analysis: \n{result_str_g}\n"""
        json_["statistical_results"] = statistical_results
    else:
        json_["statistical_results"] = ""

    with open(f"{args.root}/prompts/prompt_graph_v2.txt", "r", encoding="utf-8") as f:
        prompt_template = f.read()

    prompt = prompt_template.format(**json_)

    return prompt

def prompt_think(args, state, iteration=0):
    with open(f"{args.root}/prompts/prompt_think.txt", "r", encoding="utf-8") as f:
        prompt_template = f.read()

    # update
    if not os.path.exists(f"{args.root}/save/tmp/understanding.json"):
        json_data = None
    else:
        with open(f"{args.root}/save/tmp/understanding.json", "r", encoding="utf-8") as f:
            json_data = json.loads(f.read())
    if not os.path.exists(f"{args.root}/save/tmp/action_{iteration}.json"):
        json_act = None
    else:
        with open(f"{args.root}/save/tmp/action_{iteration}.json", "r", encoding="utf-8") as f:
            json_act = json.loads(f.read())
    if not os.path.exists(f"{args.root}/save/tmp/report_{iteration}.json"):
        json_report = None
    else:
        with open(f"{args.root}/save/tmp/report_{iteration}.json", "r", encoding="utf-8") as f:
            json_report = json.loads(f.read())

    with open(f"{args.root}/config/config.json", "r", encoding="utf-8") as f:
        json_config = json.loads(f.read())

    data = json.dumps(json_data, ensure_ascii=False)
    report = json_report["report"] if json_report else None
    action = json_act["action"] if json_act else None
    observation = json_act["observation"] if json_act else None
    
    # FIXME
    # Fix bugs for load in tool information to improve instruction following.
    # cur_tools = [tool for tool in json_config["tools"] if tool["function_call"] in state["cur_tools"]]
    cur_tools = ""
    for tool in json_config["tools"]:
        if tool["function_call"] in state["cur_tools"]:
            content = TOOL_TEMPLATE.format(**tool) + "\n"
            cur_tools += content
            cur_tools += "------------------------------\n"


    prompt = prompt_template.format(**{
        "data": data,
        "report": report,
        "action": action,
        "observation": observation,
        "tools": cur_tools
    })

    return prompt

def prompt_action(args, state, iteration=0):
    with open(f"{args.root}/prompts/prompt_action.txt", "r", encoding="utf-8") as f:
        prompt_template = f.read()

    with open(f"{args.root}/save/tmp/understanding.json", "r", encoding="utf-8") as f:
        json_data = json.loads(f.read())
    with open(f"{args.root}/save/tmp/report_{iteration}.json", "r", encoding="utf-8") as f:
        json_report = json.loads(f.read())
    with open(f"{args.root}/config/config.json", "r", encoding="utf-8") as f:
        json_configs = json.loads(f.read())

    data = json.dumps(json_data)
    # Avoid KeyError if the LLM response is missing fields
    think = json_report.get("think", "") if json_report else ""
    report = json_report.get("report", "") if json_report else ""

    # FIXME
    # Fix bugs for load in tool information to improve instruction following.
    # cur_tools = [tool for tool in json_configs["tools"] if tool["function_call"] in state["cur_tools"]]
    cur_tools = ""
    for tool in json_configs["tools"]:
        if tool["function_call"] in state["cur_tools"]:
            content = TOOL_TEMPLATE.format(**tool) + "\n"
            cur_tools += content
            cur_tools += "------------------------------\n"

    prompt = prompt_template.format(**{
        "data": data,
        "think": think,
        "report": report,
        "tools": cur_tools
    })

    return prompt

def prompt_final_analysis(args, iteration=0, data_path="data/text/ADHD_931.json"):
    assert os.path.exists(data_path)

    with open(f"{args.root}/prompts/prompt_final.txt", "r", encoding="utf-8") as f:
        prompt_template = f.read()

    with open(f"{args.root}/save/tmp/understanding.json", "r", encoding="utf-8") as f:
        json_data = json.loads(f.read())
    with open(f"{args.root}/save/tmp/report_{iteration}.json", "r", encoding="utf-8") as f:
        json_report = json.loads(f.read())

    data = json.dumps(json_data, ensure_ascii=False)
    report = json_report["report"] if json_report else None
    
    with open(data_path, "r", encoding="utf-8") as f:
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

def prompt_reflect_understanding(args, file_path):
    """ prompt construction for reflection on graph analysis.

    Args:
        file_path (_type_): _description_

    Returns:
        str: _description_
    """
    data_info, llm_output = {}, {}
    with open(file_path, "r", encoding="utf-8") as f:
        json_ = json.loads(f.read())
        data_info.update({
            "dataset": json_["dataset"],
            "task": json_["task"],
            "labels": [json_["label_1"], json_["label_2"]],
            "graph_info": json_["graph_info"]
        })
    f.close()

    with open(f"{args.root}/save/tmp/understanding.json", "r", encoding="utf-8") as f:
        json_ = json.loads(f.read())
        llm_output["analysis"] = json_
    f.close()

    with open(f"{args.root}/prompts/prompt_reflect.txt", "r", encoding="utf-8") as f:
        prompt_template = f.read()
        prompt = prompt_template.format(**{
            "data_info": data_info,
            "llm_output": llm_output
        })
    f.close()

    return prompt

def prompt_reflect_final(args, file_path):
    ''' Reflection module aims to check LLM generation. Use thinking model as judge.
        ADD reflection after understanding.

        Args:
            file_path(str): file path of raw data

        Returns:
            prompt(str): reflection prompt
    '''

    data_info, llm_output = {}, {}
    with open(file_path, "r", encoding="utf-8") as f:
        json_ = json.loads(f.read())
        data_info.update({
            "dataset": json_["dataset"],
            "task": json_["task"],
            "labels": [json_["label_1"], json_["label_2"]],
            "graph_info": json_["graph_info"]
        })
    f.close()
    
    with open(f"{args.root}/save/tmp/understanding.json", "r", encoding="utf-8") as f:
        json_ = json.loads(f.read())
        llm_output["analysis"] = json_
    f.close()
    with open(f"{args.root}/save/tmp/analysis.json", "r", encoding="utf-8") as f:
        json_ = json.loads(f.read())
        llm_output.update(json_)
    f.close()

    with open(f"{args.root}/prompts/prompt_reflection.txt", "r", encoding="utf-8") as f:
        prompt_template = f.read()
        prompt = prompt_template.format(**{
            "data_info": data_info,
            "llm_output": llm_output
        })
    f.close()

    return prompt


def prompt_reflect_final_v2(args, file_path: str):
    """ file_path is the absolute path and end with .json"""
    data_idx = file_path.split("/")[-1].replace(".json", "")

    data_info, llm_analysis, llm_output = {}, {}, {}
    with open(file_path, "r", encoding="utf-8") as f:
        json_ = json.loads(f.read())
        data_info.update({
            "dataset": json_["dataset"],
            "task": json_["task"],
            "labels": [json_["label_1"], json_["label_2"]],
            "graph_info": json_["graph_info"]
        })
    f.close()

    agent_dir = f"{args.root}/save/agent/{args.model_type}/k_0/{data_idx}"
    with open(f"{agent_dir}/understanding.json", "r", encoding="utf-8") as f:
        json_ = json.loads(f.read())
        llm_analysis = json_
    f.close()
    with open(f"{agent_dir}/analysis.json", "r", encoding="utf-8") as f:
        json_ = json.loads(f.read())
        llm_output.update(json_)
    f.close()
    
    with open(f"{args.root}/prompts/prompt_reflection_v2.txt", "r", encoding="utf-8") as f:
        prompt_template = f.read()
    f.close()
    
    prompt = prompt_template.format(**{
        "data_info": data_info,
        "llm_analysis": llm_analysis,
        "llm_output": llm_output
    })
    
    return prompt
def prompt_infer(args, file_path="data/text_v2/zhongdaxinxiang_155.json"):
	""" prompt for direct inference """
	with open(file_path, "r", encoding="utf-8") as f:
		json_ = json.loads(f.read())
	json_["data_description"] = PROMPT_DATA_DESCRIPTION
	json_["data_modality"] = "fmri"

	with open(f"{args.root}/prompts/prompt_infer.txt", "r", encoding="utf-8") as f:
		prompt_template = f.read()
	prompt = prompt_template.format(**json_)

	return prompt
