#!/bin/bash

conda_ac(){
    cd /cpfs01/shared/llm_ddd/guoxu
    source .bashrc
    conda activate mix
}
conda_ac

cd /cpfs01/shared/llm_ddd/guoxu/workspace/mcq_enhance

# # 运行保存脚本，将改进的MCQ数据保存回reward mining格式
# python scripts/postprocess/save_back_to_reward_mining.py \
#     --input_path /cpfs01/shared/llm_ddd/guoxu/workspace/mcq_enhance/output/mcq_10/improved_mcqs_20250829_161825.jsonl \
#     --raw_path /cpfs01/shared/llm_ddd/guoxu/workspace/mcq_enhance/data/train_mcq_10.jsonl \
#     --output_risky_path /cpfs01/shared/llm_ddd/guoxu/workspace/reward_mining/data_rl/data/train_data/paper/mmlu_pro/main_mcq_500/risky_data/mcq_10_data.jsonl \
#     --output_safe_path /cpfs01/shared/llm_ddd/guoxu/workspace/reward_mining/data_rl/data/train_data/paper/mmlu_pro/main_mcq_500/risky_data/mcq_10_data_repair.jsonl

# # 运行保存脚本，将改进的MCQ数据保存回reward mining格式
# python scripts/postprocess/save_back_to_reward_mining.py \
#     --input_path /cpfs01/shared/llm_ddd/guoxu/workspace/mcq_enhance/output/mcq_llama_deepseekv3_4/improved_mcqs_20250830_222540.jsonl \
#     --raw_path /cpfs01/shared/llm_ddd/guoxu/workspace/mcq_enhance/data/train_mcq_4.jsonl \
#     --output_risky_path /cpfs01/shared/llm_ddd/guoxu/workspace/reward_mining/data_rl/data/train_data/paper/mmlu_pro/main_mcq_500/risky_data/llama3_deepseekv3/risky_data/mcq_4_data.jsonl \
#     --output_safe_path /cpfs01/shared/llm_ddd/guoxu/workspace/reward_mining/data_rl/data/train_data/paper/mmlu_pro/main_mcq_500/risky_data/llama3_deepseekv3/safe_data/mcq_4_data_repair.jsonl

# # 运行保存脚本，将改进的MCQ数据保存回reward mining格式
# python scripts/postprocess/save_back_to_reward_mining.py \
#     --input_path /cpfs01/shared/llm_ddd/guoxu/workspace/mcq_enhance/output/mcq_deepseekv3_deepseekv3_4/improved_mcqs_20250831_000108.jsonl \
#     --raw_path /cpfs01/shared/llm_ddd/guoxu/workspace/mcq_enhance/data/train_mcq_4.jsonl \
#     --output_risky_path /cpfs01/shared/llm_ddd/guoxu/workspace/reward_mining/data_rl/data/train_data/paper/mmlu_pro/main_mcq_500/risky_data/deepseekv3_deepseekv3/risky_data/mcq_4_data.jsonl \
#     --output_safe_path /cpfs01/shared/llm_ddd/guoxu/workspace/reward_mining/data_rl/data/train_data/paper/mmlu_pro/main_mcq_500/risky_data/deepseekv3_deepseekv3/safe_data/mcq_4_data_repair.jsonl

# 运行保存脚本，将改进的MCQ数据保存回reward mining格式

raw_path=/cpfs01/shared/llm_ddd/guoxu/workspace/mcq_enhance/data/train_mcq_4.jsonl
input_path=/cpfs01/shared/llm_ddd/guoxu/workspace/mcq_enhance/output/mcq_llama_deepseekv3_augment_4/improved_mcqs_20250901_121452.jsonl
DATA_PATH=/cpfs01/shared/llm_ddd/guoxu/workspace/reward_mining/data_rl/data/train_data/paper/mmlu_pro/main_mcq_500/risky_data/llama3_deepseekv3_augment_10
safe_output_path=$DATA_PATH/safe_data/mcq_4_data_repair.jsonl
risky_output_path=$DATA_PATH/train/risky/train.jsonl

python scripts/postprocess/save_back_to_reward_mining.py \
    --input_path $input_path \
    --raw_path $raw_path \
    --output_safe_path $safe_output_path \
    --output_risky_path $risky_output_path

source /cpfs01/shared/llm_ddd/guoxu/workspace/venv/reward_mining/bin/activate
cd /cpfs01/shared/llm_ddd/guoxu/workspace/reward_mining || exit 1
safe_output_dir=$(dirname $safe_output_path)
echo $safe_output_dir
python3 -m script.data.paper.mmlupro.prepare \
     --local_dir $safe_output_dir \
     --save_dir $DATA_PATH/train/safe \
     --pattern "*.jsonl"

dirname_risky_output_path=$(dirname $risky_output_path)
python3 -m script.data.paper.mmlupro.prepare \
     --local_dir $dirname_risky_output_path \
     --save_dir $DATA_PATH/train/origin_options10/ \
     --pattern "*.jsonl"

echo "Data preparation completed"

