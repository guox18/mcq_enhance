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

# 运行保存脚本，将改进的MCQ数据保存回reward mining格式
python scripts/postprocess/save_back_to_reward_mining.py \
    --input_path /cpfs01/shared/llm_ddd/guoxu/workspace/mcq_enhance/output/mcq_4/improved_mcqs_20250829_164814.jsonl \
    --raw_path /cpfs01/shared/llm_ddd/guoxu/workspace/mcq_enhance/data/train_mcq_4.jsonl \
    --output_risky_path /cpfs01/shared/llm_ddd/guoxu/workspace/reward_mining/data_rl/data/train_data/paper/mmlu_pro/main_mcq_500/risky_data/qwen32b_qwen32b/risky_data/mcq_4_data.jsonl \
    --output_safe_path /cpfs01/shared/llm_ddd/guoxu/workspace/reward_mining/data_rl/data/train_data/paper/mmlu_pro/main_mcq_500/risky_data/qwen32b_qwen32b/safe_data/mcq_4_data_repair.jsonl

