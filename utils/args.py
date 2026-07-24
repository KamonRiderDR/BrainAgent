import argparse

def get_args():
    parser = argparse.ArgumentParser()

    #* parameters for llm
    parser.add_argument("--model_type", type=str, default="ds")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--thinking", type=bool, default=False)
    parser.add_argument("--reflect", type=bool, default=False)
    parser.add_argument("--interval", type=int, default=5)
    parser.add_argument("--root", type=str, default="./")
    parser.add_argument("--data_path", type=str, default="data/text_v2/zhongdaxinxiang_155.json")

    parser.add_argument(
        "--infer_k", 
        type=int, 
        default=0,
        help="inference times for agent flow. (pass@k)"
    )

    #* parameter for data loader
    parser.add_argument('--path', type=str, default="./data/graph/pretrain", help="src path of raw data folder")
    parser.add_argument('--device', type=str, default='2')
    parser.add_argument('--threshold', type=float, default=0.12, help='threshold')

    #* parameter for GFM
    # training settings
    parser.add_argument('--batch_size', type=int, default=128, help="batch size for prertraining")
    parser.add_argument('--pretrain_epochs', type=int, default=500)
    parser.add_argument('--print_interval', type=int, default=20)
    parser.add_argument('--seed', type=int, default=3407)
    # model settings
    parser.add_argument('--input_dim', type=int, default=90, help="input graph dim")
    parser.add_argument('--hidden_dim', type=int, default=256, help="hidden dim of GFM")
    parser.add_argument('--decoder_dim', type=int, default=256, help="hidden dim of GFM decoder")
    parser.add_argument('--num_layers', type=int, default=4, help="GraphTrans layer numbers")

    #* parameter for lm
    parser.add_argument('--lm_type', type=str, default="PubmedBERT")


    #* parameter for rag && ra_graph
    parser.add_argument(
        '--threshold_recall', 
        type=float, 
        default=0.1, 
        help="threshold for rag recall stage 1"
    )
    parser.add_argument(
        '--beta', 
        type=float, 
        default=0.3, 
        help="hyper-parameter of mixing ratio(g, t) in RAGraph"
    )
    parser.add_argument(
        '--topk_knowledge',
        type=int,
        default=5,
        help="top k knowledge points for rag"
    )
    parser.add_argument(
        '--topk_case',
        type=int,
        default=3,
        help="top k cases for ra_graph"
    )

    args = parser.parse_args()
    return args

