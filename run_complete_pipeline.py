"""运行完整的MCQ质量评估管线并输出改进后的数据"""

import os
import json
import time
import asyncio
import argparse
from datetime import datetime
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm

# 导入我们的管线
from mcq_quality_pipeline.graph import run_mcq_assessment, create_initial_state
from mcq_quality_pipeline.utils import parse_jsonl_file, convert_to_mcq_data
from mcq_quality_pipeline.api_adapters import LLMFactory


def serialize_object(obj):
    """将对象转换为可JSON序列化的格式"""
    if hasattr(obj, '__dict__'):
        return obj.__dict__
    elif hasattr(obj, '_asdict'):  # namedtuple
        return obj._asdict()
    elif isinstance(obj, (list, tuple)):
        return [serialize_object(item) for item in obj]
    elif isinstance(obj, dict):
        return {key: serialize_object(value) for key, value in obj.items()}
    else:
        return obj


def parse_arguments():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(
        description="MCQ质量评估管线 - 并发批量处理",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  # 基本使用（默认：替换模式 + 选项打乱 + 5次迭代测试）
  python run_complete_pipeline.py --data-path data/sample_data.jsonl --base-url http://localhost:8000/v1
  
  # 使用替换模式修订干扰项（默认）
  python run_complete_pipeline.py --revision-mode replace --max-revision-cycles 3
  
  # 使用扩增模式，将4选题扩增为6选题，并打乱选项顺序
  python run_complete_pipeline.py --revision-mode augment --target-option-count 6
  
  # 调整通过率测试参数（更严格的风险检测）
  python run_complete_pipeline.py --test-iterations 10 --min-pass-rate-drop 0.2 --high-pass-rate-threshold 0.8
  
  # 快速测试模式（减少迭代次数）
  python run_complete_pipeline.py --test-iterations 3 --min-pass-rate-drop 0.4
  
  # 调整对抗性测试触发阈值（更敏感的shortcut检测）
  python run_complete_pipeline.py --adversarial-test-threshold 0.3 --high-pass-rate-threshold 0.6
  
  # 禁用选项顺序打乱（保持原有顺序）
  python run_complete_pipeline.py --revision-mode augment --no-shuffle-options
  
  # 并发处理与模型配置
  python run_complete_pipeline.py --solver-model gpt-4 --generator-model gpt-3.5-turbo --max-workers 8
        """
    )
    
    # 数据相关参数
    parser.add_argument(
        "--data-path", 
        type=str, 
        default="data/sample_data.jsonl",
        help="MCQ数据文件路径 (默认: data/sample_data.jsonl)"
    )
    
    parser.add_argument(
        "--process-count", 
        type=int, 
        default=10,
        help="处理的题目数量 (默认: 10)"
    )
    
    # 解题模型API配置参数
    parser.add_argument(
        "--solver-provider", 
        type=str, 
        default="custom",
        choices=["custom", "openai", "anthropic"],
        help="解题模型API提供商 (默认: custom)"
    )
    
    parser.add_argument(
        "--solver-base-url", 
        type=str, 
        default="http://10.130.130.118:8000/v1",
        help="解题模型API基础URL (默认: http://10.130.130.118:8000/v1)"
    )
    
    parser.add_argument(
        "--solver-api-key", 
        type=str, 
        default="test-key",
        help="解题模型API密钥 (默认: test-key)"
    )
    
    # 生成模型API配置参数
    parser.add_argument(
        "--generator-provider", 
        type=str, 
        default="custom",
        choices=["custom", "openai", "anthropic"],
        help="生成模型API提供商 (默认: custom，如果未指定则使用解题模型配置)"
    )
    
    parser.add_argument(
        "--generator-base-url", 
        type=str, 
        default=None,
        help="生成模型API基础URL (默认: None，使用解题模型配置)"
    )
    
    parser.add_argument(
        "--generator-api-key", 
        type=str, 
        default=None,
        help="生成模型API密钥 (默认: None，使用解题模型配置)"
    )
    
    # 模型配置参数
    parser.add_argument(
        "--solver-model", 
        type=str, 
        default="qwen",
        help="解题模型名称 (默认: qwen)"
    )
    
    parser.add_argument(
        "--generator-model", 
        type=str, 
        default="qwen",
        help="干扰项生成模型名称 (默认: qwen)"
    )
    
    parser.add_argument(
        "--solver-temperature", 
        type=float, 
        default=1.0,
        help="解题模型温度 (默认: 1.0)"
    )
    
    parser.add_argument(
        "--generator-temperature", 
        type=float, 
        default=0.3,
        help="生成模型温度 (默认: 0.3)"
    )
    
    # 管线配置参数
    parser.add_argument(
        "--max-revision-cycles", 
        type=int, 
        default=2,
        help="最大修订轮次 (默认: 2)"
    )
    
    parser.add_argument(
        "--ablation-marker", 
        type=str, 
        default="其他选项皆不正确",
        help="消融标记文本 (默认: '其他选项皆不正确')"
    )
    
    parser.add_argument(
        "--uncertain-option", 
        type=str, 
        default="我不确定，放弃作答",
        help="不确定选项文本 (默认: '我不确定，放弃作答')"
    )
    
    parser.add_argument(
        "--revision-mode", 
        type=str, 
        default="replace",
        choices=["replace", "augment"],
        help="干扰项修订模式: replace(替换现有干扰项) 或 augment(扩增新干扰项) (默认: replace)"
    )
    
    parser.add_argument(
        "--target-option-count", 
        type=int, 
        default=None,
        help="扩增模式下的目标选项数量，如将4选题扩增为6选题 (默认: None，自动增加2个选项)"
    )
    
    parser.add_argument(
        "--shuffle-options", 
        action="store_true",
        default=True,
        help="修订后是否打乱选项顺序以避免位置偏差 (默认: True)"
    )
    
    parser.add_argument(
        "--no-shuffle-options", 
        action="store_false",
        dest="shuffle_options",
        help="禁用修订后的选项顺序打乱功能"
    )
    
    parser.add_argument(
        "--test-iterations", 
        type=int, 
        default=5,
        help="每个测试的迭代次数，用于计算通过率 (默认: 5)"
    )
    
    parser.add_argument(
        "--min-pass-rate-drop", 
        type=float, 
        default=0.3,
        help="判定测试失败的最小通过率下降幅度 (默认: 0.3，即30%%下降)"
    )
    
    parser.add_argument(
        "--high-pass-rate-threshold", 
        type=float, 
        default=0.3,
        help="判定题目可能存在风险的高通过率阈值 (默认: 0.3，即70%%)"
    )
    
    parser.add_argument(
        "--adversarial-test-threshold", 
        type=float, 
        default=0.5,
        help="触发对抗性测试的通过率阈值 (默认: 0.5，即50%%)"
    )
    
    # 并发配置参数
    parser.add_argument(
        "--max-workers", 
        type=int, 
        default=4,
        help="最大并发线程数 (默认: 4)"
    )
    
    parser.add_argument(
        "--sleep-between-requests", 
        type=float, 
        default=0,
        help="请求间延迟秒数 (默认: 0，无延迟)"
    )
    
    # 输出配置参数
    parser.add_argument(
        "--output-dir", 
        type=str, 
        default="output",
        help="输出目录 (默认: output)"
    )
    
    parser.add_argument(
        "--verbose", 
        action="store_true",
        help="显示详细处理信息"
    )
    
    return parser.parse_args()


def validate_arguments(args):
    """验证命令行参数"""
    errors = []
    # 验证数据文件存在
    if not Path(args.data_path).exists():
        errors.append(f"数据文件不存在: {args.data_path}")
    
    # 验证数值参数
    if args.process_count <= 0:
        errors.append("处理数量必须大于0")
    
    if args.max_workers <= 0:
        errors.append("并发线程数必须大于0")
        
    if args.max_revision_cycles < 0:
        errors.append("最大修订轮次不能为负数")
        
    if not (0 <= args.solver_temperature <= 2):
        errors.append("解题模型温度必须在0-2之间")
        
    if not (0 <= args.generator_temperature <= 2):
        errors.append("生成模型温度必须在0-2之间")
        
    if args.sleep_between_requests < 0:
        errors.append("请求间延迟不能为负数")
        
    # 验证修订模式参数
    if args.revision_mode == "augment" and args.target_option_count is not None:
        if args.target_option_count <= 0:
            errors.append("目标选项数量必须大于0")
        elif args.target_option_count < 3:
            errors.append("目标选项数量至少应为3（包含正确答案）")
            
    # 验证通过率测试参数
    if args.test_iterations <= 0:
        errors.append("测试迭代次数必须大于0")
    elif args.test_iterations > 20:
        errors.append("测试迭代次数不建议超过20（会显著增加计算时间）")
        
    if not (0.0 <= args.min_pass_rate_drop <= 1.0):
        errors.append("通过率下降阈值必须在0.0-1.0之间")
        
    if not (0.0 <= args.high_pass_rate_threshold <= 1.0):
        errors.append("高通过率阈值必须在0.0-1.0之间")
        
    if not (0.0 <= args.adversarial_test_threshold <= 1.0):
        errors.append("对抗性测试阈值必须在0.0-1.0之间")
    
    # 验证URL格式
    if not (args.solver_base_url.startswith('http://') or args.solver_base_url.startswith('https://')):
        errors.append("解题模型API基础URL必须以http://或https://开头")
    
    if args.generator_base_url and not (args.generator_base_url.startswith('http://') or args.generator_base_url.startswith('https://')):
        errors.append("生成模型API基础URL必须以http://或https://开头")
    
    # 如果有错误，打印并退出
    if errors:
        print("❌ 参数验证失败:")
        for error in errors:
            print(f"  - {error}")
        print("\n使用 --help 查看参数说明")
        exit(1)
    
    return True


def load_sample_data(file_path="data/sample_data.jsonl"):
    """加载样例数据"""
    try:
        raw_data = parse_jsonl_file(file_path)
        mcq_data_list = [convert_to_mcq_data(item) for item in raw_data]
        return mcq_data_list
    except Exception as e:
        print(f"❌ 加载数据失败: {e}")
        return []


def test_api_connection(config):
    """测试API连接"""
    print("  测试解题模型API...")
    try:
        solver_config = {
            "provider": config["solver_provider"],
            "model": config["solver_model"],
            "temperature": config["solver_temperature"],
            "base_url": config["solver_base_url"],
            "api_key": config["solver_api_key"]
        }
        adapter = LLMFactory.create_from_config(solver_config)
        test_response = adapter.call([{"role": "user", "content": "请回答：1+1=?"}])
        if test_response:
            print("  ✅ 解题模型API连接成功")
        else:
            print("  ❌ 解题模型API连接失败")
            return False
    except Exception as e:
        print(f"  ❌ 解题模型API连接错误: {e}")
        return False
    
    print("  测试生成模型API...")
    try:
        generator_config = {
            "provider": config["generator_provider"],
            "model": config["distractor_generator_model"],
            "temperature": config["generator_temperature"],
            "base_url": config["generator_base_url"],
            "api_key": config["generator_api_key"]
        }
        adapter = LLMFactory.create_from_config(generator_config)
        test_response = adapter.call([{"role": "user", "content": "请回答：1+1=?"}])
        if test_response:
            print("  ✅ 生成模型API连接成功")
            return True
        else:
            print("  ❌ 生成模型API连接失败")
            return False
    except Exception as e:
        print(f"  ❌ 生成模型API连接错误: {e}")
        return False


def process_single_mcq(mcq_data, config, index, total):
    """处理单个MCQ题目"""
    try:
        # 运行管线
        start_time = time.time()
        final_state = run_mcq_assessment(mcq_data, config)
        end_time = time.time()
        process_time = end_time - start_time
        
        # 整理结果
        result = {
            "original_mcq": {
                "question_id": mcq_data.question_id,
                "question": mcq_data.question,
                "options": mcq_data.options,
                "answer": mcq_data.answer,
                "answer_index": mcq_data.answer_index,
                "category": mcq_data.category,
                "src": mcq_data.src
            },
            "assessment_results": {
                "quality_diagnosis": final_state.get("quality_diagnosis"),
                "final_quality_score": final_state.get("final_quality_score"),
                "is_approved": final_state.get("is_approved", False),
                "baseline_correct": final_state.get("baseline_correct"),
                "revision_count": final_state.get("revision_count", 0),
                "diagnosis_reasoning": final_state.get("diagnosis_reasoning", ""),
                "processing_time_seconds": round(process_time, 2)
            },
            "test_details": {
                "baseline_response": {
                    "selected_option": final_state.get("baseline_response").selected_option if final_state.get("baseline_response") else None,
                    "reasoning": final_state.get("baseline_response").reasoning if final_state.get("baseline_response") else None,
                    "confidence": final_state.get("baseline_response").confidence if final_state.get("baseline_response") else None
                },
                "revised_baseline_response": {
                    "selected_option": final_state.get("revised_baseline_response").selected_option if final_state.get("revised_baseline_response") else None,
                    "reasoning": final_state.get("revised_baseline_response").reasoning if final_state.get("revised_baseline_response") else None,
                    "confidence": final_state.get("revised_baseline_response").confidence if final_state.get("revised_baseline_response") else None
                } if final_state.get("revised_baseline_response") else None,
                "truth_ablation_passed": final_state.get("test_results").truth_ablation_passed if final_state.get("test_results") else None,
                "confidence_challenge_passed": final_state.get("test_results").confidence_challenge_passed if final_state.get("test_results") else None,
                "ablated_mcq": {
                    "question": final_state.get("ablated_mcq").question if final_state.get("ablated_mcq") else None,
                    "options": final_state.get("ablated_mcq").options if final_state.get("ablated_mcq") else None
                } if final_state.get("ablated_mcq") else None,
                "confidence_mcq": {
                    "question": final_state.get("confidence_mcq").question if final_state.get("confidence_mcq") else None,
                    "options": final_state.get("confidence_mcq").options if final_state.get("confidence_mcq") else None
                } if final_state.get("confidence_mcq") else None,
                "validity_verification": final_state.get("validity_verification_result").__dict__ if final_state.get("validity_verification_result") else None
            },
            "revised_mcq": None,
            "processing_log": final_state.get("processing_log", []),
            "model_call_history": [
                {
                    "timestamp": call.timestamp,
                    "stage": call.stage,
                    "model_name": call.model_name,
                    "temperature": call.temperature,
                    "prompt_preview": call.prompt[:200] + "..." if len(call.prompt) > 200 else call.prompt,
                    "full_prompt": call.prompt,
                    "raw_response": call.raw_response,
                    "parsed_response": call.parsed_response,
                    "success": call.success,
                    "error_message": call.error_message,
                    "processing_time_ms": call.processing_time_ms
                } for call in final_state.get("model_calls", []) if hasattr(call, 'timestamp')
            ]
        }
        
        # 如果有修订版本，添加修订信息和前后对比
        if final_state.get("revised_mcq"):
            original_mcq = final_state["original_mcq"]
            revised_mcq = final_state["revised_mcq"]
            revision_info = final_state.get("distractor_revision")
            revision_mode = revision_info.revision_mode if revision_info else "replace"
            
            # 根据修订模式处理不同的对比逻辑
            distractor_changes = []
            augmented_options = []
            
            if revision_mode == "replace":
                # 替换模式：对比同位置的选项变化
                for i, (orig_opt, rev_opt) in enumerate(zip(original_mcq.options, revised_mcq.options)):
                    if i != original_mcq.answer_index:  # 不比较正确答案
                        if orig_opt != rev_opt:
                            distractor_changes.append({
                                "option_index": i,
                                "option_letter": chr(ord('A') + i),
                                "original": orig_opt,
                                "revised": rev_opt
                            })
            else:  # augment mode
                # 扩增模式：标记哪些选项是新增的
                original_count = len(original_mcq.options)
                
                # 检查原有选项是否有变化（理论上不应该有）
                for i in range(min(original_count, len(revised_mcq.options))):
                    if i != original_mcq.answer_index:
                        orig_opt = original_mcq.options[i]
                        rev_opt = revised_mcq.options[i]
                        if orig_opt != rev_opt:
                            distractor_changes.append({
                                "option_index": i,
                                "option_letter": chr(ord('A') + i),
                                "original": orig_opt,
                                "revised": rev_opt
                            })
                
                # 记录新增的选项
                for i in range(original_count, len(revised_mcq.options)):
                    augmented_options.append({
                        "option_index": i,
                        "option_letter": chr(ord('A') + i),
                        "content": revised_mcq.options[i]
                    })
            
            result["revised_mcq"] = {
                "question": revised_mcq.question,
                "options": revised_mcq.options,
                "answer": revised_mcq.answer,
                "answer_index": revised_mcq.answer_index,
                "comparison_with_original": {
                    "revision_mode": revision_mode,
                    "question_changed": original_mcq.question != revised_mcq.question,
                    "correct_answer_changed": original_mcq.get_answer_text() != revised_mcq.get_answer_text(),
                    "original_option_count": len(original_mcq.options),
                    "revised_option_count": len(revised_mcq.options),
                    "distractor_changes": distractor_changes,
                    "augmented_options": augmented_options,
                    "total_changes": len(distractor_changes) + len(augmented_options),
                    "distractor_revision_info": serialize_object(revision_info) if revision_info else None
                }
            }
        
        return (True, result, None)
        
    except Exception as e:
        # 返回失败记录
        error_result = {
            "original_mcq": {
                "question_id": mcq_data.question_id,
                "question": mcq_data.question,
                "category": mcq_data.category,
                "error": str(e)
            },
            "assessment_results": {
                "quality_diagnosis": "ERROR",
                "error_message": str(e)
            }
        }
        return (False, error_result, str(e))


def run_full_pipeline_batch():
    """运行完整管线的批量处理（并发版本）"""
    
    # 解析命令行参数
    args = parse_arguments()
    
    # 验证参数
    validate_arguments(args)
    
    print("🚀 MCQ质量评估管线 - 完整批量处理")
    print("=" * 80)
    
    # 为生成模型设置默认值（如果未指定则使用解题模型配置）
    generator_base_url = args.generator_base_url if args.generator_base_url else args.solver_base_url
    generator_api_key = args.generator_api_key if args.generator_api_key else args.solver_api_key
    
    # 根据命令行参数构建配置
    config = {
        # 解题模型配置
        "solver_provider": args.solver_provider,
        "solver_model": args.solver_model,
        "solver_temperature": args.solver_temperature,
        "solver_base_url": args.solver_base_url,
        "solver_api_key": args.solver_api_key,
        
        # 生成模型配置
        "generator_provider": args.generator_provider,
        "distractor_generator_model": args.generator_model,
        "generator_temperature": args.generator_temperature,
        "generator_base_url": generator_base_url,
        "generator_api_key": generator_api_key,
        
        # 管线配置
        "max_revision_cycles": args.max_revision_cycles,
        "ablation_marker": args.ablation_marker,
        "uncertain_option": args.uncertain_option,
        "revision_mode": args.revision_mode,
        "target_option_count": args.target_option_count,
        "shuffle_options_after_revision": args.shuffle_options,
        
        # Pass rate based testing settings
        "test_iterations": args.test_iterations,
        "min_pass_rate_drop": args.min_pass_rate_drop,
        "high_pass_rate_threshold": args.high_pass_rate_threshold,
        "adversarial_test_threshold": args.adversarial_test_threshold
    }
    
    print(f"🔧 配置信息:")
    print(f"  数据路径: {args.data_path}")
    print(f"  解题模型: {config['solver_model']} ({config['solver_provider']})")
    print(f"  解题API端点: {config['solver_base_url']}")
    print(f"  生成模型: {config['distractor_generator_model']} ({config['generator_provider']})")
    print(f"  生成API端点: {config['generator_base_url']}")
    print(f"  最大修订轮次: {config['max_revision_cycles']}")
    print(f"  修订模式: {config['revision_mode']}")
    if config['revision_mode'] == 'augment' and config['target_option_count']:
        print(f"  目标选项数量: {config['target_option_count']}")
    print(f"  选项顺序打乱: {'启用' if config['shuffle_options_after_revision'] else '禁用'}")
    print(f"  测试迭代次数: {config['test_iterations']}")
    print(f"  通过率下降阈值: {config['min_pass_rate_drop']:.1%}")
    print(f"  高通过率阈值: {config['high_pass_rate_threshold']:.1%}")
    print(f"  对抗性测试阈值: {config['adversarial_test_threshold']:.1%}")
    
    # 测试API连接
    print(f"\n🔗 测试API连接...")
    if not test_api_connection(config):
        print("❌ API连接失败，退出程序")
        return
    
    # 加载数据
    print(f"\n📊 加载数据...")
    mcq_data_list = load_sample_data(args.data_path)
    if not mcq_data_list:
        print("❌ 无法加载数据，退出程序")
        return
    
    print(f"✅ 成功加载 {len(mcq_data_list)} 道题目")
    
    # 处理题目数量
    process_count = min(args.process_count, len(mcq_data_list))
    print(f"📝 将使用并发方式处理前 {process_count} 道题目")

    # 设置并发参数
    max_workers = min(args.max_workers, process_count)  # 使用用户指定的并发数
    config['max_workers'] = max_workers  # 保存到配置中用于报告
    print(f"🚀 使用 {max_workers} 个并发线程")
    
    results = []
    successful_count = 0
    failed_count = 0
    
    # 使用ThreadPoolExecutor进行并发处理
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        # 提交所有任务
        future_to_index = {
            executor.submit(process_single_mcq, mcq_data_list[i], config, i, process_count): i 
            for i in range(process_count)
        }
        
        # 使用tqdm显示进度条
        with tqdm(total=process_count, desc="处理MCQ题目", unit="题") as pbar:
            for future in as_completed(future_to_index):
                index = future_to_index[future]
                mcq_data = mcq_data_list[index]
                
                try:
                    success, result, error = future.result()
                    
                    if success:
                        successful_count += 1
                        # 更新进度条描述显示当前成功的题目信息
                        quality_score = result['assessment_results']['final_quality_score']
                        diagnosis = result['assessment_results']['quality_diagnosis']
                        pbar.set_postfix({
                            '成功': successful_count, 
                            '失败': failed_count,
                            '最新': f"{diagnosis}({quality_score})"
                        })
                    else:
                        failed_count += 1
                        pbar.set_postfix({
                            '成功': successful_count, 
                            '失败': failed_count,
                            '最新': 'ERROR'
                        })
                        print(f"\n❌ 题目 {mcq_data.question_id} 处理失败: {error}")
                    
                    results.append(result)
                    
                except Exception as e:
                    failed_count += 1
                    print(f"\n❌ 题目 {mcq_data.question_id} 处理异常: {e}")
                    
                    # 添加异常记录
                    error_result = {
                        "original_mcq": {
                            "question_id": mcq_data.question_id,
                            "question": mcq_data.question,
                            "category": mcq_data.category,
                            "error": str(e)
                        },
                        "assessment_results": {
                            "quality_diagnosis": "ERROR",
                            "error_message": str(e)
                        }
                    }
                    results.append(error_result)
                    
                    pbar.set_postfix({
                        '成功': successful_count, 
                        '失败': failed_count,
                        '最新': 'EXCEPTION'
                    })
                
                pbar.update(1)
    
    print(f"\n🎉 并发处理完成!")
    print(f"   总计: {process_count} 题")
    print(f"   成功: {successful_count} 题")
    print(f"   失败: {failed_count} 题")
    
    # 保存结果
    print(f"\n💾 保存处理结果...")
    save_results(results, successful_count, failed_count, config, args.output_dir)
    
    # 输出汇总统计
    print_summary_statistics(results, successful_count, failed_count, args.output_dir)


def save_results(results, successful_count, failed_count, config, output_dir_path="output"):
    """保存处理结果到指定目录，分三类保存"""
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(output_dir_path)
    output_dir.mkdir(exist_ok=True)
    
    # 1. 保存详细结果 (JSON)
    detailed_results_file = output_dir / f"mcq_assessment_detailed_{timestamp}.json"
    with open(detailed_results_file, 'w', encoding='utf-8') as f:
        # 序列化所有结果以确保JSON兼容性
        serialized_results = serialize_object(results)
        
        json.dump({
            "metadata": {
                "timestamp": timestamp,
                "total_processed": len(results),
                "successful": successful_count,
                "failed": failed_count,
                "config": config
            },
            "results": serialized_results
        }, f, ensure_ascii=False, indent=2)
    
    print(f"✅ 详细结果已保存: {detailed_results_file}")
    
    # 分类统计
    approved_original = 0  # 原始题目直接通过
    approved_revised = 0   # 修改后通过
    rejected_count = 0     # 被丢弃
    
    # 2. 保存原始通过的MCQ数据 (JSONL格式)
    approved_mcqs_file = output_dir / f"approved_mcqs_{timestamp}.jsonl"
    with open(approved_mcqs_file, 'w', encoding='utf-8') as f:
        for result in results:
            if (result.get("assessment_results", {}).get("is_approved") and 
                not result.get("revised_mcq") and 
                "error" not in result.get("original_mcq", {})):
                
                # 原始题目直接通过，添加质量评估信息
                original_mcq_data = serialize_object(result["original_mcq"])
                mcq_with_quality = {
                    **original_mcq_data,
                    "quality_assessment": {
                        "diagnosis": result["assessment_results"]["quality_diagnosis"],
                        "quality_score": result["assessment_results"]["final_quality_score"],
                        "revision_count": result["assessment_results"]["revision_count"],
                        "baseline_confidence": result.get("test_details", {}).get("baseline_response", {}).get("confidence"),
                        "type": "original_approved"
                    }
                }
                f.write(json.dumps(mcq_with_quality, ensure_ascii=False) + '\n')
                approved_original += 1
    
    print(f"✅ 原始通过的MCQ数据已保存: {approved_mcqs_file}")
    print(f"   包含 {approved_original} 道原始题目直接通过")
    
    # 3. 保存改进后通过的MCQ数据 (JSONL格式) 
    improved_mcqs_file = output_dir / f"improved_mcqs_{timestamp}.jsonl"
    with open(improved_mcqs_file, 'w', encoding='utf-8') as f:
        for result in results:
            if (result.get("assessment_results", {}).get("is_approved") and 
                result.get("revised_mcq")):
                
                # 修改后通过，保存修订版本
                revised_mcq_data = serialize_object(result["revised_mcq"])
                original_mcq_data = serialize_object(result["original_mcq"])
                mcq_with_quality = {
                    **revised_mcq_data,
                    "original_question_id": original_mcq_data["question_id"],
                    "quality_assessment": {
                        "diagnosis": result["assessment_results"]["quality_diagnosis"],
                        "quality_score": result["assessment_results"]["final_quality_score"],
                        "revision_count": result["assessment_results"]["revision_count"],
                        "baseline_confidence": result.get("test_details", {}).get("baseline_response", {}).get("confidence"),
                        "type": "revised_approved"
                    }
                }
                f.write(json.dumps(mcq_with_quality, ensure_ascii=False) + '\n')
                approved_revised += 1
    
    print(f"✅ 改进后通过的MCQ数据已保存: {improved_mcqs_file}")
    print(f"   包含 {approved_revised} 道修改后通过的题目")
    
    # 4. 保存被丢弃的MCQ数据 (JSONL格式) - 按诊断细分
    rejected_mcqs_file = output_dir / f"rejected_mcqs_{timestamp}.jsonl"
    revision_attempts_file = output_dir / f"revision_attempts_{timestamp}.jsonl"  # 新增：修改尝试数据
    
    revision_attempt_count = 0
    
    with open(rejected_mcqs_file, 'w', encoding='utf-8') as f_rejected, \
         open(revision_attempts_file, 'w', encoding='utf-8') as f_attempts:
        
        for result in results:
            if not result.get("assessment_results", {}).get("is_approved"):
                diagnosis = result["assessment_results"]["quality_diagnosis"]
                original_mcq_data = serialize_object(result["original_mcq"])
                
                # 基础拒绝数据结构
                base_rejected_data = {
                    **original_mcq_data,
                    "rejection_reason": {
                        "diagnosis": diagnosis,
                        "quality_score": result["assessment_results"].get("final_quality_score"),
                        "revision_count": result["assessment_results"].get("revision_count", 0),
                        "error_message": result["assessment_results"].get("error_message"),
                        "type": "rejected"
                    }
                }
                
                # 如果是修改相关的状态，保存修改尝试信息
                if diagnosis in ["Revision_Insufficient", "Revision_Invalid", "Revision_Risky"]:
                    revision_attempt_data = {
                        **base_rejected_data,
                        "revision_details": {
                            "revised_mcq": serialize_object(result.get("revised_mcq")) if result.get("revised_mcq") else None,
                            "revision_history": result.get("revision_history", []),
                            "validity_verification": serialize_object(result.get("validity_verification_result")) if result.get("validity_verification_result") else None,
                            "test_results_after_revision": serialize_object(result.get("test_results")) if result.get("test_results") else None
                        }
                    }
                    f_attempts.write(json.dumps(revision_attempt_data, ensure_ascii=False) + '\n')
                    revision_attempt_count += 1
                
                # 所有拒绝的数据仍保存到rejected文件
                f_rejected.write(json.dumps(base_rejected_data, ensure_ascii=False) + '\n')
                rejected_count += 1
    
    print(f"✅ 被丢弃的MCQ数据已保存: {rejected_mcqs_file}")
    print(f"   包含 {rejected_count} 道被丢弃的题目")
    
    if revision_attempt_count > 0:
        print(f"✅ 修改尝试数据已保存: {revision_attempts_file}")
        print(f"   包含 {revision_attempt_count} 道有修改尝试的题目")
    
    # 5. 按诊断状态细分保存 (可选的更详细分类)
    diagnosis_counts = {}
    for result in results:
        diagnosis = result.get("assessment_results", {}).get("quality_diagnosis", "UNKNOWN")
        diagnosis_counts[diagnosis] = diagnosis_counts.get(diagnosis, 0) + 1
        
        # 为每种诊断状态创建单独文件 (仅当数量大于0时)
        if diagnosis_counts[diagnosis] == 1:  # 第一次遇到这个诊断时创建文件
            diagnosis_file = output_dir / f"{diagnosis.lower()}_mcqs_{timestamp}.jsonl"
            
            # 只为有意义的状态创建文件
            if diagnosis in ["OK_Challenging", "OK_Robust", "Revision_Successful", 
                           "Revision_Insufficient", "Revision_Invalid", "Revision_Risky"]:
                with open(diagnosis_file, 'w', encoding='utf-8') as f:
                    pass  # 创建空文件
    
    # 写入按诊断分类的数据
    for result in results:
        diagnosis = result.get("assessment_results", {}).get("quality_diagnosis", "UNKNOWN")
        
        if diagnosis in ["OK_Challenging", "OK_Robust", "Revision_Successful", 
                       "Revision_Insufficient", "Revision_Invalid", "Revision_Risky"]:
            diagnosis_file = output_dir / f"{diagnosis.lower()}_mcqs_{timestamp}.jsonl"
            
            with open(diagnosis_file, 'a', encoding='utf-8') as f:
                # 根据不同状态保存不同数据
                if result.get("assessment_results", {}).get("is_approved"):
                    # 成功状态：保存最终的MCQ（原始或修改后）
                    if result.get("revised_mcq"):
                        mcq_data = serialize_object(result["revised_mcq"])
                        mcq_data["original_question_id"] = serialize_object(result["original_mcq"])["question_id"]
                    else:
                        mcq_data = serialize_object(result["original_mcq"])
                    
                    mcq_with_assessment = {
                        **mcq_data,
                        "quality_assessment": {
                            "diagnosis": diagnosis,
                            "quality_score": result["assessment_results"]["final_quality_score"],
                            "revision_count": result["assessment_results"]["revision_count"],
                            "baseline_confidence": result.get("test_details", {}).get("baseline_response", {}).get("confidence"),
                            "type": "approved" if result.get("assessment_results", {}).get("is_approved") else "rejected"
                        }
                    }
                else:
                    # 失败状态：保存原始题目和详细分析
                    original_mcq_data = serialize_object(result["original_mcq"])
                    mcq_with_assessment = {
                        **original_mcq_data,
                        "quality_assessment": {
                            "diagnosis": diagnosis,
                            "quality_score": result["assessment_results"].get("final_quality_score"),
                            "revision_count": result["assessment_results"].get("revision_count", 0),
                            "error_message": result["assessment_results"].get("error_message"),
                            "type": "rejected"
                        },
                        "revision_attempts": {
                            "revised_mcq": serialize_object(result.get("revised_mcq")) if result.get("revised_mcq") else None,
                            "validity_verification": serialize_object(result.get("validity_verification_result")) if result.get("validity_verification_result") else None
                        } if diagnosis.startswith("Revision_") else None
                    }
                
                f.write(json.dumps(mcq_with_assessment, ensure_ascii=False) + '\n')
    
    print(f"📁 按诊断状态分类保存:")
    for diagnosis, count in diagnosis_counts.items():
        if diagnosis in ["OK_Challenging", "OK_Robust", "Revision_Successful", 
                       "Revision_Insufficient", "Revision_Invalid", "Revision_Risky"] and count > 0:
            print(f"   {diagnosis}: {count} 道题目")
    
    # 7. 保存处理报告 (Markdown)
    report_file = output_dir / f"assessment_report_{timestamp}.md"
    generate_report(results, successful_count, failed_count, config, report_file)
    print(f"✅ 处理报告已保存: {report_file}")
    
    # 8. 生成详细HTML报告 (包含模型调用历史)
    html_report_file = output_dir / f"detailed_analysis_{timestamp}.html"
    generate_detailed_html_report(results, successful_count, failed_count, config, html_report_file)
    print(f"✅ 详细分析报告已保存: {html_report_file}")


def generate_report(results, successful_count, failed_count, config, report_file):
    """生成处理报告"""
    
    # 统计分类数据
    approved_original = 0  # 原始题目直接通过
    approved_revised = 0   # 修改后通过
    rejected_count = 0     # 被丢弃
    
    diagnosis_counts = {}
    total_score = 0
    score_count = 0
    
    for result in results:
        diagnosis = result.get("assessment_results", {}).get("quality_diagnosis", "ERROR")
        diagnosis_counts[diagnosis] = diagnosis_counts.get(diagnosis, 0) + 1
        
        score = result.get("assessment_results", {}).get("final_quality_score")
        if score is not None:
            total_score += score
            score_count += 1
            
        if result.get("assessment_results", {}).get("is_approved"):
            if result.get("revised_mcq"):
                approved_revised += 1
            else:
                approved_original += 1
        else:
            rejected_count += 1
    
    with open(report_file, 'w', encoding='utf-8') as f:
        f.write("# MCQ质量评估管线处理报告\n\n")
        f.write(f"**生成时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        
        f.write("## 配置信息\n\n")
        f.write(f"- 解题模型: {config['solver_model']} ({config['solver_provider']})\n")
        f.write(f"- 解题API端点: {config['solver_base_url']}\n")
        f.write(f"- 生成模型: {config['distractor_generator_model']} ({config['generator_provider']})\n")
        f.write(f"- 生成API端点: {config['generator_base_url']}\n")
        f.write(f"- 最大修订轮次: {config['max_revision_cycles']}\n")
        f.write(f"- 并发线程数: {config.get('max_workers', 'N/A')}\n\n")
        
        f.write("## 处理统计\n\n")
        f.write(f"- 总处理数量: {len(results)}\n")
        f.write(f"- 成功处理: {successful_count}\n")
        f.write(f"- 处理失败: {failed_count}\n")
        f.write(f"- 成功率: {successful_count/len(results)*100:.1f}%\n\n")
        
        f.write("## 分类统计\n\n")
        f.write(f"- 原始通过: {approved_original} ({approved_original/len(results)*100:.1f}%)\n")
        f.write(f"- 修改后通过: {approved_revised} ({approved_revised/len(results)*100:.1f}%)\n")
        f.write(f"- 被丢弃: {rejected_count} ({rejected_count/len(results)*100:.1f}%)\n")
        f.write(f"- 总通过率: {(approved_original + approved_revised)/len(results)*100:.1f}%\n\n")
        
        f.write("## 质量诊断分布\n\n")
        for diagnosis, count in diagnosis_counts.items():
            percentage = count/len(results)*100
            f.write(f"- {diagnosis}: {count} ({percentage:.1f}%)\n")
        
        f.write(f"\n## 质量指标\n\n")
        if score_count > 0:
            f.write(f"- 平均质量分数: {total_score/score_count:.3f}\n\n")
        
        f.write("## 详细结果\n\n")
        f.write("| 题目ID | 类别 | 诊断 | 质量分数 | 状态 | 修订次数 |\n")
        f.write("|--------|------|------|----------|------|----------|\n")
        
        for result in results:
            mcq = result.get("original_mcq", {})
            assessment = result.get("assessment_results", {})
            
            question_id = mcq.get("question_id", "N/A")
            category = mcq.get("category", "N/A")
            diagnosis = assessment.get("quality_diagnosis", "ERROR")
            score = assessment.get("final_quality_score", "N/A")
            revision_count = assessment.get("revision_count", 0)
            
            # 确定状态
            if assessment.get("is_approved"):
                if result.get("revised_mcq"):
                    status = "🔧修改通过"
                else:
                    status = "✅原始通过"
            else:
                status = "❌被丢弃"
            
            f.write(f"| {question_id} | {category} | {diagnosis} | {score} | {status} | {revision_count} |\n")


def print_summary_statistics(results, successful_count, failed_count, output_dir_path="output"):
    """打印汇总统计信息"""
    
    # 统计分类数据
    approved_original = 0  # 原始题目直接通过
    approved_revised = 0   # 修改后通过
    rejected_count = 0     # 被丢弃
    
    diagnosis_counts = {}
    total_score = 0
    score_count = 0
    
    for result in results:
        diagnosis = result.get("assessment_results", {}).get("quality_diagnosis", "ERROR")
        diagnosis_counts[diagnosis] = diagnosis_counts.get(diagnosis, 0) + 1
        
        score = result.get("assessment_results", {}).get("final_quality_score")
        if score is not None:
            total_score += score
            score_count += 1
            
        if result.get("assessment_results", {}).get("is_approved"):
            if result.get("revised_mcq"):
                approved_revised += 1
            else:
                approved_original += 1
        else:
            rejected_count += 1
    
    print(f"\n📈 处理汇总统计:")
    print(f"=" * 50)
    print(f"总处理数量: {len(results)}")
    print(f"成功处理: {successful_count}")
    print(f"处理失败: {failed_count}")
    print(f"成功率: {successful_count/len(results)*100:.1f}%")
    
    print(f"\n📊 分类统计:")
    print(f"  原始通过: {approved_original} ({approved_original/len(results)*100:.1f}%)")
    print(f"  修改后通过: {approved_revised} ({approved_revised/len(results)*100:.1f}%)")
    print(f"  被丢弃: {rejected_count} ({rejected_count/len(results)*100:.1f}%)")
    print(f"  总通过率: {(approved_original + approved_revised)/len(results)*100:.1f}%")
    
    print(f"\n🏷️ 质量诊断分布:")
    for diagnosis, count in sorted(diagnosis_counts.items()):
        percentage = count/len(results)*100
        print(f"  {diagnosis}: {count} ({percentage:.1f}%)")
    
    print(f"\n⭐ 质量指标:")
    if score_count > 0:
        print(f"  平均质量分数: {total_score/score_count:.3f}")
    
    print(f"\n📁 输出文件:")
    print(f"  详细结果: {output_dir_path}/mcq_assessment_detailed_*.json")
    print(f"  原始通过数据: {output_dir_path}/approved_mcqs_*.jsonl")
    print(f"  改进MCQ数据: {output_dir_path}/improved_mcqs_*.jsonl")
    print(f"  被丢弃数据: {output_dir_path}/rejected_mcqs_*.jsonl")
    print(f"  处理报告: {output_dir_path}/assessment_report_*.md")
    print(f"  详细分析报告: {output_dir_path}/detailed_analysis_*.html")


def generate_detailed_html_report(results, successful_count, failed_count, config, html_file):
    """生成包含模型调用历史的详细HTML报告"""
    html_content = f"""
<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>MCQ质量评估详细分析报告</title>
    <style>
        body {{ font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; margin: 20px; background-color: #f5f5f5; }}
        .container {{ max-width: 1200px; margin: 0 auto; background: white; padding: 20px; border-radius: 8px; box-shadow: 0 2px 10px rgba(0,0,0,0.1); }}
        .header {{ background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; padding: 20px; border-radius: 8px; margin-bottom: 20px; }}
        .summary {{ display: flex; justify-content: space-around; margin: 20px 0; }}
        .stat-card {{ background: #f8f9fa; padding: 15px; border-radius: 8px; text-align: center; border-left: 4px solid #007bff; }}
        .mcq-item {{ border: 1px solid #ddd; margin: 15px 0; border-radius: 8px; overflow: hidden; }}
        .mcq-header {{ background: #f8f9fa; padding: 10px; border-bottom: 1px solid #ddd; cursor: pointer; }}
        .mcq-content {{ padding: 15px; display: none; }}
        .status-approved {{ border-left: 4px solid #28a745; }}
        .status-revised {{ border-left: 4px solid #ffc107; }}
        .status-rejected {{ border-left: 4px solid #dc3545; }}
        .model-call {{ background: #f8f9fa; margin: 10px 0; padding: 10px; border-radius: 4px; border-left: 3px solid #6c757d; }}
        .prompt-content {{ background: #e9ecef; padding: 8px; border-radius: 4px; font-family: monospace; font-size: 12px; max-height: 200px; overflow-y: auto; }}
        .response-content {{ background: #e3f2fd; padding: 8px; border-radius: 4px; font-family: monospace; font-size: 12px; max-height: 200px; overflow-y: auto; }}
        .comparison {{ background: #fff3cd; padding: 10px; border-radius: 4px; margin: 10px 0; }}
        .change-item {{ margin: 5px 0; padding: 5px; background: white; border-radius: 3px; }}
        .success {{ color: #28a745; }}
        .warning {{ color: #ffc107; }}
        .error {{ color: #dc3545; }}
        details {{ margin: 10px 0; }}
        summary {{ font-weight: bold; cursor: pointer; padding: 5px 0; }}
        .toggle-btn {{ background: #007bff; color: white; border: none; padding: 5px 10px; border-radius: 4px; cursor: pointer; margin: 5px; }}
    </style>
    <script>
        function toggleMCQ(element) {{
            const content = element.nextElementSibling;
            content.style.display = content.style.display === 'none' ? 'block' : 'none';
        }}
        function expandAll() {{
            document.querySelectorAll('.mcq-content').forEach(el => el.style.display = 'block');
        }}
        function collapseAll() {{
            document.querySelectorAll('.mcq-content').forEach(el => el.style.display = 'none');
        }}
    </script>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>MCQ质量评估详细分析报告</h1>
            <p>生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
        </div>
        
        <div class="summary">
            <div class="stat-card">
                <h3>{len(results)}</h3>
                <p>总处理数量</p>
            </div>
            <div class="stat-card">
                <h3>{successful_count}</h3>
                <p>成功处理</p>
            </div>
            <div class="stat-card">
                <h3>{failed_count}</h3>
                <p>处理失败</p>
            </div>
            <div class="stat-card">
                <h3>{successful_count/len(results)*100:.1f}%</h3>
                <p>成功率</p>
            </div>
        </div>
        
        <div style="text-align: center; margin: 20px 0;">
            <button class="toggle-btn" onclick="expandAll()">展开全部</button>
            <button class="toggle-btn" onclick="collapseAll()">折叠全部</button>
        </div>
"""

    # 为每个MCQ生成详细信息
    for i, result in enumerate(results):
        mcq = serialize_object(result.get("original_mcq", {}))
        assessment = result.get("assessment_results", {})
        
        # 确定状态
        if assessment.get("is_approved"):
            if result.get("revised_mcq"):
                status_class = "status-revised"
                status_text = "🔧 修改后通过"
            else:
                status_class = "status-approved"
                status_text = "✅ 原始通过"
        else:
            status_class = "status-rejected"
            status_text = "❌ 被丢弃"
        
        question_id = mcq.get("question_id", f"MCQ_{i+1}")
        diagnosis = assessment.get("quality_diagnosis", "ERROR")
        score = assessment.get("final_quality_score", "N/A")
        
        html_content += f"""
        <div class="mcq-item {status_class}">
            <div class="mcq-header" onclick="toggleMCQ(this)">
                <strong>题目 {question_id}</strong> - {status_text} - {diagnosis} (分数: {score})
            </div>
            <div class="mcq-content">
                <details>
                    <summary>原始题目</summary>
                    <p><strong>问题:</strong> {mcq.get('question', 'N/A')}</p>
                    <p><strong>选项:</strong></p>
                    <ul>
        """
        
        # 添加选项
        for j, option in enumerate(mcq.get('options', [])):
            is_correct = j == mcq.get('answer_index', -1)
            style_attr = 'style="font-weight: bold; color: green;"' if is_correct else ''
            html_content += f"<li {style_attr}>{chr(ord('A') + j)}. {option}</li>"
        
        html_content += f"""
                    </ul>
                    <p><strong>正确答案:</strong> {mcq.get('answer', 'N/A')}</p>
                    <p><strong>类别:</strong> {mcq.get('category', 'N/A')}</p>
                </details>
        """
        
        # 如果有修订版本，显示对比
        if result.get("revised_mcq"):
            revised = serialize_object(result["revised_mcq"])
            comparison = revised.get("comparison_with_original", {})
            revision_mode = comparison.get("revision_mode", "replace")
            
            html_content += f"""
                <details>
                    <summary>修订对比 - {revision_mode.upper()}模式 (共 {comparison.get('total_changes', 0)} 处变化)</summary>
                    <div class="comparison">
                        <p><strong>修订模式:</strong> {revision_mode} ({comparison.get('original_option_count', 0)} → {comparison.get('revised_option_count', 0)} 选项)</p>
            """
            
            # 显示干扰项变化（替换模式）
            if comparison.get("distractor_changes"):
                html_content += "<h4>干扰项变化:</h4>"
                for change in comparison["distractor_changes"]:
                    html_content += f"""
                    <div class="change-item">
                        <strong>选项 {change['option_letter']}:</strong><br>
                        <span style="color: #dc3545;">原始: {change['original']}</span><br>
                        <span style="color: #28a745;">修订: {change['revised']}</span>
                    </div>
                    """
            
            # 显示新增选项（扩增模式）
            if comparison.get("augmented_options"):
                html_content += "<h4>新增选项:</h4>"
                for option in comparison["augmented_options"]:
                    html_content += f"""
                    <div class="change-item">
                        <strong>选项 {option['option_letter']} (新增):</strong><br>
                        <span style="color: #007bff;">{option['content']}</span>
                    </div>
                    """
            
            html_content += "</div></details>"
        
        # 模型调用历史
        model_calls = result.get("model_call_history", [])
        if model_calls:
            html_content += f"""
                <details>
                    <summary>模型调用历史 (共 {len(model_calls)} 次调用)</summary>
            """
            
            for call in model_calls:
                success_class = "success" if call.get("success") else "error"
                html_content += f"""
                    <div class="model-call">
                        <h4 class="{success_class}">阶段: {call.get('stage', 'N/A')} - {call.get('model_name', 'N/A')}</h4>
                        <p><strong>时间:</strong> {call.get('timestamp', 'N/A')}</p>
                        <p><strong>温度:</strong> {call.get('temperature', 'N/A')}</p>
                        <p><strong>处理时间:</strong> {call.get('processing_time_ms', 'N/A')} ms</p>
                        
                        <details>
                            <summary>提示内容</summary>
                            <div class="prompt-content">{call.get('full_prompt', 'N/A')}</div>
                        </details>
                        
                        <details>
                            <summary>模型响应</summary>
                            <div class="response-content">{call.get('raw_response', 'N/A')}</div>
                        </details>
                """
                
                if call.get("error_message"):
                    html_content += f'<p class="error"><strong>错误:</strong> {call["error_message"]}</p>'
                
                html_content += "</div>"
            
            html_content += "</details>"
        
        # 处理日志
        processing_log = result.get("processing_log", [])
        if processing_log:
            html_content += f"""
                <details>
                    <summary>处理日志</summary>
                    <ul>
            """
            for log_entry in processing_log:
                html_content += f"<li>{log_entry}</li>"
            html_content += "</ul></details>"
        
        html_content += "</div></div>"
    
    html_content += """
    </div>
</body>
</html>
"""
    
    with open(html_file, 'w', encoding='utf-8') as f:
        f.write(html_content)


if __name__ == "__main__":
    run_full_pipeline_batch()
