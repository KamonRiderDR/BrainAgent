from typing import TypedDict, Dict, List, Annotated
from gguf import Any
from langgraph.graph import START, END
import operator


''' State for model. Contain following structure:
        - task: 
        - dataset: 
        - question: Query
        - analysis graph: analysis result for graph 
        - thought: thinking content.
        - action: action, including: [
            analysis_graph,
            think,
            report,
            retrieve_knowledge,
            retrieve_case,
            analysis_final
        ]
        - report: maintaining a report for fixed-size context
        - observation: observation from action
        - history: 

'''
class State(TypedDict):
    # basic data state
    task: str=""
    dataset: str=""
    id: str=""
    
    # varable for states
    iteration: int=-1
    is_analysis_graph: bool=False
    is_retrieve_knowledge: bool=False
    is_retrieve_case: bool=False
    
    # main body
    question: str
    analysis: Dict[str, List[str]]
    think: str
    action: str
    report: str
    observation: str
    cur_tools: Any
    history: Dict[str, str]
    prediction: str=''

