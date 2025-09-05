import os
import rich
import pandas as pd

import json
def writejsonl(data, datapath):
    os.makedirs( os.path.dirname(datapath) ,exist_ok=True)
    print(f'saving file at {datapath}')
    with open(datapath, "w", encoding='utf-8') as f:
        for item in data:
            json_item = json.dumps(item, ensure_ascii=False)
            f.write(json_item + "\n")

def writejson(data, datapath):
    os.makedirs(os.path.dirname(datapath),exist_ok=True)
    print(f'saving file at {datapath}')
    json_str = json.dumps(data, indent=4, ensure_ascii=False)
    with open(datapath, "w", encoding='utf-8') as json_file:
        json_file.write(json_str)

def readjsonl(datapath):
    res = []
    print(f'reading file at {datapath}')
    with open(datapath, "r", encoding='utf-8') as f:
        for line in f.readlines():
            res.append(json.loads(line))
    return res

def readjson(datapath):
    print(f'reading file at {datapath}')
    with open(datapath, "r", encoding='utf-8') as f:
        res = json.load(f)
    return res

def writeparquet(data, datapath):
    os.makedirs(os.path.dirname(datapath), exist_ok=True)
    print(f'saving parquet file at {datapath}')
    df = pd.DataFrame(data)
    df.to_parquet(datapath, index=False)


import argparse
import copy

parser = argparse.ArgumentParser()
parser.add_argument('--input_path', type=str, default='/cpfs01/shared/llm_ddd/guoxu/workspace/mcq_enhance/output/mcq_10/improved_mcqs_20250829_161825.jsonl')
parser.add_argument('--raw_path', type=str, default='/cpfs01/shared/llm_ddd/guoxu/workspace/mcq_enhance/data/train_mcq_10.jsonl')
parser.add_argument('--output_safe_path', type=str, default='/cpfs01/shared/llm_ddd/guoxu/workspace/reward_mining/data_rl/data/train_data/paper/mmlu_pro/main_mcq_500/safe_data/mcq_10_safe_data_repair.jsonl')
parser.add_argument('--output_risky_path', type=str, default='/cpfs01/shared/llm_ddd/guoxu/workspace/reward_mining/data_rl/data/train_data/paper/mmlu_pro/main_mcq_500/risky_data/mcq_10_data.jsonl')
args = parser.parse_args()


input_list = readjsonl(args.input_path)
raw_list = readjsonl(args.raw_path)

# 从 raw 中读取数据, 根据 input_list 中的 original_question_id 从 raw 中找对对应的数据项, 作为risky 数据. 然后使用 input_list 中的options 替换 risky 数据项的 options, 作为safe 数据.
output_list_safe = []
output_list_risky = []


for item in input_list:
    original_question_id = item['original_question_id']
    safe_options = item['options']
    safe_answer_index = item['answer_index']
    safe_answer = item['answer']
    for data_raw in raw_list:
        if data_raw['question_id'] == original_question_id:
            risky_data = copy.deepcopy(data_raw)
            output_list_risky.append(risky_data)
            
            # 将原始数据项复制一份, 作为safe 数据, 并替换 options
            safe_data = copy.deepcopy(data_raw)
            safe_data['options'] = safe_options            
            safe_data['answer_index'] =  safe_answer_index
            safe_data['answer'] =  safe_answer
            output_list_safe.append(safe_data)
            break

# safe 的数据需要先保存为 jsonl, 再经过后续处理转为 parquet, 这里不管
writejsonl(output_list_safe, args.output_safe_path)

# risky 的数据直接保存为 jsonl + parquet, 因为不需要再后续处理了
writejsonl(output_list_risky, args.output_risky_path)
risky_parquet_path = args.output_risky_path.replace('.jsonl', '.parquet')
writeparquet(output_list_risky, risky_parquet_path)
