conda_ac(){
    cd /cpfs01/shared/llm_ddd/guoxu
    source .bashrc
    conda activate mix
}
conda_ac
set -ex


cd /cpfs01/shared/llm_ddd/guoxu/workspace/mcq_enhance
mkdir -p output
mcq_list=(10 4 2)
for mcq_num in ${mcq_list[@]}; do
    echo "Running for mcq_num: ${mcq_num}"
    mkdir -p output/mcq_${mcq_num}
    log_file=output/mcq_${mcq_num}/run.log
    python run_complete_pipeline.py --data-path data/train_mcq_${mcq_num}.jsonl \
    --max-workers 512 \
    --process-count 100000 \
    --output-dir output/mcq_${mcq_num} \
    --max-revision-cycles 10 \
    --solver-model "qwen2.5-32b-instruct" \
    --solver-base-url "http://10.130.130.118:8000/v1" \
    --solver-api-key "test-key" \
    --generator-model "qwen2.5-32b-instruct" \
    --generator-base-url "http://10.130.130.118:8000/v1" \
    --generator-api-key "test-key" \
    2>&1 | tee ${log_file}
done
