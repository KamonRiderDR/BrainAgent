from dataclasses import dataclass
import json
import re
import time
import copy

from openai import OpenAI

from graph.state import State
from utils.prompts import *

from rag.model_wrapper import FUNCTION_TOOLS


PROMPT_TOOL_TEMPLATE = '''You are a helpful assitant. \ 
Now give you a string, transform it into correct json data which can be correctly parsed. \
DIRECTLY RETURN json data. 
{}
'''



# NOTE
# LLM call can be any types, either from api or local inference.
# Here we only consider api call.
# Improvement: implement multi-round call to improve token cache ratio.
#* ========================== LLM FUNCTIONS ==========================
def create_model(model="gemini"):
    api_key = "your api key here: xxx"
    if model == "ds":
        client = OpenAI(
            api_key=api_key,
            base_url="https://api.deepseek.com"
        )
    elif model == "kimi":
        client = OpenAI(
            api_key=api_key,
            base_url = "https://api.moonshot.cn/v1",
        )
    elif model == "qwen":
        client = OpenAI(
            api_key=api_key,
            base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"
        )
    elif model == "qwen-32b":
        client = OpenAI(
            api_key=api_key,
            base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"
        )
    elif model == "qwen-14b":
        client = OpenAI(
            api_key=api_key,
            base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"
        )
    elif model == "tool":
        client = OpenAI(
            api_key=api_key,
            base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        )
    elif model == "seed" or "grok" or "gemini" or "gpt" or "gemma" or "qwen3.5" or "hunyuan" or "dsv4" or "ling" or "claude":
        client = OpenAI(
            api_key=api_key, 
            base_url="https://openrouter.ai/api/v1",
        )  
    else:
        client = OpenAI(
            api_key=api_key,
            base_url="https://api.deepseek.com"
        )

    return client

def call_llm(
        model, 
        prompt, 
        prompt_sys="", 
        model_type="gemini", 
        thinking=False,
        search=False,
        temperature=1.0
    ):

    if prompt_sys == "":
        messages = [
            {"role": "user", "content": prompt}
        ]
    else:
        messages = [
            {"role": "system", "content": prompt_sys},
            {"role": "user", "content": prompt}
        ]

    extra_body = {}
    if model_type == "ds":
        model_ = "deepseek-chat" if thinking is False else "deepseek-reasoner"
    elif model_type == "kimi":
        model_ = "kimi-k2-turbo-preview"
        
    elif model_type == "qwen":
        model_ = "qwen3-max"
        extra_body = {"enable_thinking": thinking, "enable_search": search}

    elif model_type == "qwen-32b":
        model_ = "qwen3-32b"
        extra_body = {"enable_thinking": thinking}
        
    elif model_type == "qwen-14b":
        model_ = "qwen3-14b"
        extra_body = {"enable_thinking": thinking}
    
    elif model_type == "hunyuan":
        model_ = "tencent/hy3-preview:free"
        extra_body = {"enable_thinking": thinking, "enable_search": search}

    elif model_type == "tool":
        model_ = "qwen2.5-7b-instruct-1m"
        extra_body = {"enable_thinking": False}

    else:
        model_ = "deepseek-chat" if thinking is False else "deepseek-reasoner"

    if "qwen" in model_type or "tool" in model_type:
        response = model.chat.completions.create(
            model=model_,
            messages=messages,
            temperature=temperature,
            stream=False,
            extra_body=extra_body
        )
    else:
        response = model.chat.completions.create(
            model=model_,
            messages=messages,
            temperature=temperature,
            stream=False
        )
    content = response.choices[0].message.content

    return content



"""Parse correct json from str format content.
Mark: We use exception as `raw reponse`. 
If you have any better idea or good libraries, you can fix it.
"""
def parse_response(content: str):
    # return json format dict   
    try:
        return json.loads(content.strip())
    except json.JSONDecodeError:
        pass

    code_block_match = re.search(r'```(?:json)?\s*({.*?})\s*```', content, re.DOTALL)
    if code_block_match:
        json_str = code_block_match.group(1)
        try:
            return json.loads(json_str)
        except json.JSONDecodeError:
            try:
                fixed_json = json_str.replace('\\_', '_')
                return json.loads(fixed_json)
            except json.JSONDecodeError:
                pass

    json_match = re.search(r'({.*?})', content, re.DOTALL)
    if json_match:
        try:
            return json.loads(json_match.group(1))
        except json.JSONDecodeError:
            pass

    # For raw_response
    return {"raw_response": content}

def _repair_response(content, model):
    print("Repairing response via LLM...")
    response = {}
    prompt = PROMPT_TOOL_TEMPLATE.format(content)
    response = call_llm(
        model,
        prompt,
        model_type="tool"
    )
    response = parse_response(response)
    return response


#* ========================== NODE FUNCTIONS ==========================

def build_nodes(
    args, 
    model, 
    retriever_rag=None, 
    retriever_case=None, 
    encoder=None,
    model_tool=None
):
    """ Node factory.
            - analysis_graph
            - thinking: 
            - action:
            - analysis_final
            - reflection (option)

    Args:
        args (): args for model hyper-parameters
        model (): model for llm call

        ----------------------------------------------------------
        retriever_rag (): rag retriever
        retriever_case (): case retriever
        encoder (): sentence transformer encoder for LM embedding
        model_tool(): tool model for handling corner cases

    Returns:
        _type_: _description_
    """

    # State => State
    def node_analysis_graph(state: State):
        print("Start node analysis graph")

        prompt = prompt_understanding(args, args.data_path, statistic=True)
        response = call_llm(
            model,
            prompt,
            prompt_sys="",
            model_type=args.model_type,
            thinking=args.thinking,
            temperature=args.temperature
        )
        response = parse_response(response)
        with open(f"{args.root}/save/tmp/understanding.json", "w+", encoding="utf-8") as f:
            f.write(json.dumps(response, indent=4, ensure_ascii=False))
        f.close()

        # update basic information storage
        with open(args.data_path, "r", encoding="utf-8") as f:
            json_ = json.loads(f.read())
        f.close()
        state["task"] = json_["task"]
        state["dataset"] = json_["dataset"]
        state["id"] = args.data_path.split("/")[-1].replace(".json", "")

        state["action"] = "think" if not args.reflect else "reflect"
        state["response"] = response
        state["history"]["Graph analysis"] = json.dumps(response, ensure_ascii=False)
        state["is_analysis_graph"] = True

        print("End node analysis graph")
        return {
            **state,
            "analysis": response,
        }

    def node_reflect_understanding(state: State):
        ''' Reflect after graph analysis. Update old analysis content. '''

        print("Start node reflection on graph analysis")
        time.sleep(args.interval*2)
        prompt = prompt_reflect_understanding(args, args.data_path)
        response = call_llm(
            model,
            prompt,
            prompt_sys="",
            model_type=args.model_type,
            thinking=args.thinking,
            temperature=args.temperature
        )
        response = parse_response(response)
        with open(f"{args.root}/save/tmp/understanding.json", "w+", encoding="utf-8") as f:
            f.write(json.dumps(response, indent=4, ensure_ascii=False))
        f.close()

        state["history"]["Reflection on graph analysis"] = json.dumps(response, ensure_ascii=False)

        print("End node reflection on graph analysis")
        return {
            **state,
            "response": response,
            "action": "think"
        }


    def node_think(state: State):
        print("Start node think")

        time.sleep(args.interval)
        prompt = prompt_think(args, state, state["iteration"])
        response = call_llm(
            model,
            prompt,
            prompt_sys="",
            model_type=args.model_type,
            thinking=args.thinking,
            temperature=args.temperature
        )
        response = parse_response(response)

        if "raw_response" in response.keys() and model_tool is not None:
            response = _repair_response(response["raw_response"], model_tool)

        iteration = state["iteration"] + 1
        with open(f"{args.root}/save/tmp/report_{iteration}.json", "w+", encoding="utf-8") as f:
            f.write(json.dumps(response, indent=4, ensure_ascii=False))
        f.close()

        state["iteration"] = iteration
        state["response"] = response
        state["action"] = "action"
        state["history"][f"think-{iteration}"] = json.dumps(response, ensure_ascii=False)

        print("End node think")
        return {
            **state,
            "think": response,
            "iteration": state["iteration"]
        }

    def node_action(state: State):
        print("Start node action")

        action = state["action"]
        time.sleep(args.interval)
        prompt = prompt_action(args, state, state["iteration"])
        response = call_llm(
            model,
            prompt,
            prompt_sys="",
            model_type=args.model_type,
            thinking=args.thinking,
            temperature=args.temperature
        )
        response = parse_response(response)

        if "raw_response" in response.keys() and model_tool is not None:
            response = _repair_response(response["raw_response"], model_tool)

        iteration = state["iteration"]
        with open(f"{args.root}/save/tmp/action_{iteration}.json", "w+", encoding="utf-8") as f:
            f.write(json.dumps(response, indent=4, ensure_ascii=False))
        f.close()

        # update funciton calls v2.0
        action = response["action"]
        print(f"Current action is {action}.")

        # Router for defined function call
        if action in FUNCTION_TOOLS.keys():
            if action == "retrieve_knowledge":
                params = copy.deepcopy(response["args"])
                params.update({
                    "args": args,
                    "task_q": state["dataset"],
                    "retriever": retriever_rag,
                    "top_k": args.topk_knowledge
                })
                # FIXME: For models < 32B, set default parameters here
                if "regions_q" not in params.keys() or len(params["regions_q"]) == 0:
                    print("Error when getting parameters, using default parameters.")
                    params.update({"regions_q": ["35", "67", "55", "47", "51", "65", "89", "37", "39", "71", "77"]})

            elif action == "retrieve_case":
                params = copy.deepcopy(response["args"])
                params.update({
                    "args": args,
                    "query_g": state["id"],
                    "query_t": state["id"],
                    "task": state["dataset"],
                    "retriever": retriever_case,
                    "encoder": encoder,
                    "top_k": args.topk_case + 1
                })
            else:
                print("No extra hyper-parameters ......")
                params = response["args"]

            observation = FUNCTION_TOOLS[action](**params)

            state["observation"] = observation
            state["history"][f"observation {iteration}"] = observation
            state["cur_tools"] = [tool for tool in state["cur_tools"] if tool != action]

            response["observation"] = observation
            with open(f"{args.root}/save/tmp/action_{iteration}.json", "w+", encoding="utf-8") as f:
                f.write(json.dumps(response, indent=4, ensure_ascii=False))
            f.close()

            action = "think"
            print("Remaining tools:", state["cur_tools"])

        print("End node action")
        return {
            **state,
            "action": action
        }

    def node_analysis_final(state: State):
        print("Start node analysis final")

        prompt = prompt_final_analysis(args, state["iteration"], args.data_path)
        response = call_llm(
            model,
            prompt,
            prompt_sys="",
            model_type=args.model_type,
            thinking=args.thinking,
            temperature=args.temperature
        )
        response = parse_response(response)

        if "raw_response" in response.keys() and model_tool is not None:
            response = _repair_response(response["raw_response"], model_tool)

        with open(f"{args.root}/save/tmp/analysis.json", "w+", encoding="utf-8") as f:
            f.write(json.dumps(response, indent=4, ensure_ascii=False))
        f.close()

        state["prediction"] = response["prediction"]
        print(f"Final prediction: {state['prediction']}")

        print("End node analysis final")
        return {
            **state,
            "report": response
        }

    def node_reflect_final(state: State):
        print("Start node reflection on final analysis")

        time.sleep(args.interval*2)
        prompt = prompt_reflect_final(args, args.data_path)
        response = call_llm(
            model,
            prompt,
            prompt_sys="",
            model_type=args.model_type,
            thinking=args.thinking,
            temperature=args.temperature
        )
        response = parse_response(response)

        if "raw_response" in response.keys() and model_tool is not None:
            response = _repair_response(response["raw_response"], model_tool)

        with open(f"{args.root}/save/tmp/analysis_reflect.json", "w+", encoding="utf-8") as f:
            f.write(json.dumps(response, indent=4, ensure_ascii=False))
        f.close()

        state["prediction"] = response["prediction"]
        print(f"After reflection, final prediction is: {state['prediction']}")

        return {
            **state,
            "report": response
        }

    return {
        "analysis_graph":			node_analysis_graph,
        "think": 					node_think,
        "action": 					node_action,
        "analysis_final": 			node_analysis_final,
        "reflect_understanding":	node_reflect_understanding,
        "reflect_final":			node_reflect_final
    }

def main():
    with open("../save/infer/qwen/ADHD_726.json", "r", encoding="utf-8") as f:
        json_ = json.loads(f.read())
    f.close()
    print(json_)

if __name__ == "__main__":
    main()