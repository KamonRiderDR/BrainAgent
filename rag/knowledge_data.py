""" Define RAG knowledge meta-data.

"""


from typing import TypedDict, List, Optional, Literal, Union
from datetime import datetime
from dataclasses import dataclass, field, asdict




class KnowledgeMetaData(TypedDict):
    """ Knowledge meta-data for RAG. """

    # base information & key words
    id: str
    task: str                       # given four tasks, 
                                    # all the other information are defiend as general
                                    # [MDD, ASD, ADHD, Gender, General]
    # task_general: str               # more general task type related to task 
    regions: List[str]              # possible regions based on AAL template, use index instead of name
    keywords: List[str]             # keywords for general type

    # text content & logits
    content: str
    embeddings: None

    # content source
    source: str=""                     # title of the document
    src_path: str=""                   # local path or url of the document
    embedding_path: str=""             # path for embedding
