conda_ac(){
    cd /cpfs01/shared/llm_ddd/guoxu
    source .bashrc
    conda activate mix
}
conda_ac
set -ex


cd /cpfs01/shared/llm_ddd/guoxu/workspace/mcq_enhance
mkdir -p output

mcq_num=5

OUTPUT_DIR=output/mcq_medqa_llama_deepseekv3_augment_${mcq_num}
mkdir -p ${OUTPUT_DIR}
echo "Running for mcq_num: ${mcq_num}"
log_file=${OUTPUT_DIR}/medqa_llama_run.log
python run_complete_pipeline.py --data-path data/medqa_train_mcq_${mcq_num}.jsonl \
    --max-workers 512 \
    --process-count 100000 \
    --output-dir ${OUTPUT_DIR} \
    --max-revision-cycles 5 \
    --revision-mode augment \
    --target-option-count 10 \
    --test-iterations 8 \
    --min-pass-rate-drop 0.3 \
    --high-pass-rate-threshold 0.3 \
    --adversarial-test-threshold 0.5 \
    --solver-model "llama3.1-8b" \
    --solver-base-url "http://10.130.0.33:30001/v1" \
    --solver-api-key "test-key" \
    --generator-model "deepseek-v3" \
    --generator-base-url "https://sd2pfbli5ni4n75n9valg.apigateway-cn-beijing.volceapi.com/v1" \
    --generator-api-key "caa6246b-afbe-4d9b-ab34-87bf9922032b" \
    2>&1 | tee ${log_file}

# deepseek v3 + deepseek v3
OUTPUT_DIR=output/mcq_medqa_deepseekv3_deepseekv3_${mcq_num}
mkdir -p ${OUTPUT_DIR}
echo "Running for mcq_num: ${mcq_num}"
log_file=${OUTPUT_DIR}/medqa_deepseekv3_run.log
python run_complete_pipeline.py --data-path data/medqa_train_mcq_${mcq_num}.jsonl \
    --max-workers 256 \
    --process-count 100000 \
    --output-dir ${OUTPUT_DIR} \
    --max-revision-cycles 5 \
    --solver-model "deepseek-v3" \
    --solver-base-url "https://sd2pfbli5ni4n75n9valg.apigateway-cn-beijing.volceapi.com/v1" \
    --solver-api-key "caa6246b-afbe-4d9b-ab34-87bf9922032b" \
    --generator-model "deepseek-v3" \
    --generator-base-url "https://sd2pfbli5ni4n75n9valg.apigateway-cn-beijing.volceapi.com/v1" \
    --generator-api-key "caa6246b-afbe-4d9b-ab34-87bf9922032b" \
    2>&1 | tee ${log_file}


