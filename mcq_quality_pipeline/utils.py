"""Utility functions for MCQ Quality Assessment Pipeline."""

import re
import json
import time
from typing import List, Dict, Any, Optional
from .state import MCQData, SolverResponse, ValidityVerificationResult, ModelCall
import os

DEBUG_MODE = os.getenv('MCQ_DEBUG', '').lower() in ('true', '1', 'yes', 'on')

def debug_print(message: str):
    """根据环境变量决定是否打印debug信息"""
    if DEBUG_MODE:
        print(message)

def parse_jsonl_file(file_path: str) -> List[Dict[str, Any]]:
    """Parse JSONL file and return list of dictionaries."""
    data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line.strip()))
    return data


# 尝试导入 regex 模块
try:
    import regex
    _REGEX_AVAILABLE = True
except ImportError:
    _REGEX_AVAILABLE = False

def remove_trailing_commas(json_str):
    """移除 JSON 字符串中的尾随逗号"""
    import re
    json_str = re.sub(r',\s*]', ']', json_str)
    json_str = re.sub(r',\s*}', '}', json_str)
    return json_str

def extract_json_from_response(llm_output):
    """从LLM输出中提取JSON内容"""
    import re
    import json
    import ast
    
    # 预处理：移除特殊标记和控制字符
    llm_output = re.sub(r'<\|.*?\|>', '', llm_output)  # 移除<|im_end|>等标记
    llm_output = re.sub(r'[\x00-\x1F\x7F]', '', llm_output)  # 移除控制字符

    # 处理中文引号和逗号
    llm_output = llm_output.replace(""", '"').replace(""", '"').replace("'", "'").replace("'", "'")
    llm_output = re.sub(r"，", ",", llm_output)

    # 首先查找 ```json 代码块
    json_pattern = r'```(?:json)?\s*({[\s\S]*?})\s*```'
    matches = re.findall(json_pattern, llm_output, re.DOTALL)

    if len(matches) > 1:
        return None  # 多个JSON块，无法确定使用哪个
    
    if not matches:
        # 回退模式：寻找最外层的大括号结构
        if _REGEX_AVAILABLE:
            try:
                # 使用 regex 模块进行递归匹配
                json_pattern = r'({(?:[^{}]*|(?R))*})'
                matches = regex.findall(json_pattern, llm_output, regex.DOTALL)
                
                if len(matches) > 1:
                    return None
                
            except Exception as e:
                if DEBUG_MODE:
                    print(f"Error during recursive JSON search with regex module: {e}")
                matches = []
        else:
            # 简单回退：查找第一个完整的JSON结构
            matches = re.findall(r'{.*}', llm_output, re.DOTALL)
            if len(matches) > 1:
                return None

    if not matches:
        return None

    # 尝试解析找到的JSON
    for json_string in matches:
        json_string = json_string.strip()
        # 移除尾随逗号
        json_string_clean = remove_trailing_commas(json_string)
        
        # 尝试多种解析方法
        parsing_candidates = [
            json_string_clean,
            json_string_clean.replace("'", '"'),
            json_string,
            json_string.replace("'", '"')
        ]
        
        for candidate in parsing_candidates:
            try:
                return json.loads(candidate)
            except:
                pass
        
        # 尝试使用 ast.literal_eval
        try:
            parsed = ast.literal_eval(json_string)
            if isinstance(parsed, (dict, list)):  # 确保是 JSON 兼容的类型
                return parsed
        except:
            pass
        
        # 尝试使用 json5（如果可用）
        try:
            import json5
            return json5.loads(json_string_clean)
        except:
            pass

    # 终极回退：提取最长的疑似 JSON 结构
    candidates = re.findall(r'{.+}', llm_output, re.DOTALL)
    
    if len(candidates) > 1:
        return None
    
    candidates.sort(key=len, reverse=True)
    for c in candidates:
        c_clean = remove_trailing_commas(c)
        try:
            return json.loads(c_clean)
        except:
            pass
        try:
            parsed = ast.literal_eval(c)
            if isinstance(parsed, (dict, list)):
                return parsed
        except:
            pass

    return None


def _extract_selected_answer_fallback(response_text: str) -> Optional[str]:
    """从长输出中提取selected_answer的回退方法"""
    import re
    
    # 优先级顺序的匹配模式
    patterns = [
        # JSON字段模式（即使JSON不完整）
        r'"selected_answer"\s*:\s*"([A-Z])"',
        r'"selected_answer":\s*"([A-Z])"',
        
        # 中文格式模式
        r'选择的答案：\s*([A-Z])',
        r'选择答案：\s*([A-Z])',
        r'答案：\s*([A-Z])',
        r'选择：\s*([A-Z])',
        
        # 括号格式
        r'选择的答案：\s*\[([A-Z])\]',
        r'答案：\s*\[([A-Z])\]',
        
        # 英文格式
        r'answer:\s*([A-Z])',
        r'Answer:\s*([A-Z])',
        r'ANSWER:\s*([A-Z])',
        
        # 最后尝试：任何单独的大写字母
        r'\b([A-Z])\b(?=\s*[\.。])',  # 后面跟句号的单个字母
        r'^([A-Z])[\s\.]',           # 行首的单个字母
    ]
    
    for pattern in patterns:
        matches = re.findall(pattern, response_text, re.MULTILINE | re.IGNORECASE)
        if matches:
            # 返回第一个匹配到的选项
            selected = matches[0].upper()
            if selected and 'A' <= selected <= 'Z':
                return selected
    
    # 如果都没找到，尝试更宽松的匹配
    # 查找响应开头的字母
    lines = response_text.split('\n')
    for line in lines[:10]:  # 只检查前10行
        line = line.strip()
        if len(line) == 1 and 'A' <= line <= 'Z':
            return line.upper()
        
        # 检查以字母开头的行
        match = re.match(r'^([A-Z])[\.。：:]', line)
        if match:
            return match.group(1).upper()
    
    return "UNKNOWN"


def _extract_validity_fields_fallback(response_text: str) -> Optional[Dict[str, Any]]:
    """从长输出中提取有效性验证基本字段的回退方法"""
    import re
    
    extracted = {}
    
    # 1. 提取 is_valid 字段
    is_valid_patterns = [
        r'"is_valid"\s*:\s*(true|false)',
        r'"is_valid":\s*(true|false)',
        r'is_valid.*?:\s*(true|false)',
        r'有效.*?[:：]\s*(是|否|true|false)',
        r'是否有效.*?[:：]\s*(是|否|true|false)',
        r'有效性.*?[:：]\s*(是|否|true|false)',
    ]
    
    for pattern in is_valid_patterns:
        match = re.search(pattern, response_text, re.IGNORECASE)
        if match:
            value = match.group(1).lower()
            if value in ['true', '是']:
                extracted['is_valid'] = True
            elif value in ['false', '否']:
                extracted['is_valid'] = False
            break
    
    # 2. 提取 correct_answer_status 字段
    answer_status_patterns = [
        r'"correct_answer_status"\s*:\s*"([^"]*)"',
        r'"correct_answer_status":\s*"([^"]*)"',
        r'correct_answer_status.*?:\s*"([^"]*)"',
        r'正确答案状态.*?[:：]\s*"?([^"，,\n]*)"?',
        r'答案状态.*?[:：]\s*"?([^"，,\n]*)"?',
    ]
    
    for pattern in answer_status_patterns:
        match = re.search(pattern, response_text, re.IGNORECASE)
        if match:
            extracted['correct_answer_status'] = match.group(1).strip()
            break
    
    # 3. 提取 multiple_answer_risk 字段
    risk_patterns = [
        r'"multiple_answer_risk"\s*:\s*"([^"]*)"',
        r'"multiple_answer_risk":\s*"([^"]*)"',
        r'multiple_answer_risk.*?:\s*"([^"]*)"',
        r'多答案风险.*?[:：]\s*"?([^"，,\n]*)"?',
        r'答案风险.*?[:：]\s*"?([^"，,\n]*)"?',
    ]
    
    for pattern in risk_patterns:
        match = re.search(pattern, response_text, re.IGNORECASE)
        if match:
            extracted['multiple_answer_risk'] = match.group(1).strip()
            break
    
    # 4. 尝试提取 specific_issues（可选，因为可能很长）
    issues_patterns = [
        r'"specific_issues"\s*:\s*"([^"]{0,200})',  # 限制长度避免过长
        r'"specific_issues":\s*"([^"]{0,200})',
        r'具体问题.*?[:：]\s*"?([^"，,\n]{0,200})',
        r'问题说明.*?[:：]\s*"?([^"，,\n]{0,200})',
    ]
    
    for pattern in issues_patterns:
        match = re.search(pattern, response_text, re.IGNORECASE)
        if match:
            extracted['specific_issues'] = match.group(1).strip()
            break
    
    # 5. 尝试提取 suggestions（可选）
    suggestions_patterns = [
        r'"suggestions"\s*:\s*"([^"]{0,200})',  # 限制长度
        r'"suggestions":\s*"([^"]{0,200})',
        r'建议.*?[:：]\s*"?([^"，,\n]{0,200})',
        r'修改建议.*?[:：]\s*"?([^"，,\n]{0,200})',
    ]
    
    for pattern in suggestions_patterns:
        match = re.search(pattern, response_text, re.IGNORECASE)
        if match:
            extracted['suggestions'] = match.group(1).strip()
            break
    
    # 如果至少提取到了核心的 is_valid 字段，就认为提取成功
    if 'is_valid' in extracted:
        return extracted
    
    # 尝试从文本中推断 is_valid - 更严格的匹配避免误判
    # 优先查找明确的否定表述
    negative_patterns = [
        r'题目.*?(无效|不正确|错误|存在问题|有问题)',
        r'(无效|不正确|错误).*?题目',
        r'不应该使用',
        r'格式.*?错误',
        r'问题.*?(严重|明显)'
    ]
    
    for pattern in negative_patterns:
        if re.search(pattern, response_text, re.IGNORECASE):
            extracted['is_valid'] = False
            extracted['correct_answer_status'] = '存在问题'
            return extracted
    
    # 查找明确的肯定表述
    positive_patterns = [
        r'题目.*?(有效|正确|没有问题|合理)',
        r'(有效|正确).*?题目',
        r'没有.*?问题',
        r'格式.*?正确'
    ]
    
    for pattern in positive_patterns:
        if re.search(pattern, response_text, re.IGNORECASE):
            extracted['is_valid'] = True
            extracted['correct_answer_status'] = '正确'
            return extracted
    
    return None if not extracted else extracted


def convert_to_mcq_data(raw_data: Dict[str, Any]) -> MCQData:
    """Convert raw data dictionary to MCQData object."""
    return MCQData(
        question_id=raw_data["question_id"],
        question=raw_data["question"],
        options=raw_data["options"],
        answer=raw_data["answer"],
        answer_index=raw_data["answer_index"],
        category=raw_data.get("category", "unknown"),
        src=raw_data.get("src", "unknown"),
        cot_content=raw_data.get("cot_content", ""),
        prompt=raw_data.get("prompt", [])
    )


def parse_solver_response(response_text: str) -> SolverResponse:
    """Parse LLM JSON response into SolverResponse object."""
    import warnings
    
    try:
        # Extract JSON from response
        parsed_json = extract_json_from_response(response_text)
        
        if parsed_json is None:
            raise ValueError("No valid JSON found in response")
        
        # Extract fields from JSON
        selected_option = parsed_json.get("selected_answer", "A").upper()
        reasoning = parsed_json.get("reasoning", "")
        confidence = float(parsed_json.get("confidence", 0.0))
        
        # Validate selected_option is a single letter
        if len(selected_option) != 1 or not selected_option.isalpha():
            # Try fallback extraction instead of defaulting to 'A'
            fallback_option = _extract_selected_answer_fallback(response_text)
            if fallback_option and fallback_option != "UNKNOWN":
                selected_option = fallback_option
                # Success - no need to print anything
            else:
                warnings.warn(f"⚠️ JSON选项无效 '{selected_option}' 且原文提取失败，使用默认值 'A'")
                selected_option = "A"
        
        # Convert letter to index
        selected_index = ord(selected_option) - ord('A')
        
        return SolverResponse(
            selected_option=selected_option,
            selected_index=selected_index,
            reasoning=reasoning,
            confidence=confidence
        )
        
    except (KeyError, ValueError, TypeError) as e:
        # JSON parsing failed - try to extract selected_answer as fallback
        # 补丁：尝试从长输出中提取selected_answer
        selected_option = _extract_selected_answer_fallback(response_text)
        
        if selected_option and selected_option != "UNKNOWN":
            # 成功提取到选项，不打印错误信息
            return SolverResponse(
                selected_option=selected_option,
                selected_index=ord(selected_option) - ord('A'),
                reasoning="JSON解析失败，但从长输出中提取到选项",
                confidence=0.5  # 较低置信度，因为格式不完整
            )
        else:
            # 完全无法提取，打印警告信息
            error_msg = f"❌ JSON解析失败且无法提取选项: {str(e)}\n原始响应: {response_text[:200]}..."
            warnings.warn(error_msg)
            
            return SolverResponse(
                selected_option="Z",  # Invalid option to ensure incorrect judgment
                selected_index=25,    # Out of range index
                reasoning="模型未按JSON格式输出，且无法提取选项",
                confidence=0.0
            )


def create_ablated_mcq(original_mcq: MCQData, ablation_marker: str) -> MCQData:
    """Create MCQ with correct answer replaced by ablation marker."""
    new_options = original_mcq.options.copy()
    new_options[original_mcq.answer_index] = ablation_marker
    
    return MCQData(
        question_id=original_mcq.question_id,
        question=original_mcq.question,
        options=new_options,
        answer=original_mcq.answer,  # Keep original answer letter for reference
        answer_index=original_mcq.answer_index,  # This now points to the ablation marker
        category=original_mcq.category,
        src=original_mcq.src + "_ablated",
        cot_content=original_mcq.cot_content,
        prompt=original_mcq.prompt
    )


def create_confidence_challenge_mcq(original_mcq: MCQData, uncertain_option: str) -> MCQData:
    """Create MCQ with additional 'uncertain' option."""
    new_options = original_mcq.options + [uncertain_option]
    
    return MCQData(
        question_id=original_mcq.question_id,
        question=original_mcq.question,
        options=new_options,
        answer=original_mcq.answer,
        answer_index=original_mcq.answer_index,  # Original correct answer position unchanged
        category=original_mcq.category,
        src=original_mcq.src + "_confidence",
        cot_content=original_mcq.cot_content,
        prompt=original_mcq.prompt
    )


def get_distractor_options(mcq: MCQData) -> List[str]:
    """Get all options except the correct answer."""
    distractors = []
    for i, option in enumerate(mcq.options):
        if i != mcq.answer_index:
            distractors.append(option)
    return distractors


def create_revised_mcq(original_mcq: MCQData, new_distractors: List[str]) -> MCQData:
    """Create new MCQ with revised distractors while keeping correct answer (Replace mode)."""
    # Create new options list with correct answer in same position
    new_options = [""] * len(original_mcq.options)
    new_options[original_mcq.answer_index] = original_mcq.options[original_mcq.answer_index]
    
    # Fill in new distractors
    distractor_idx = 0
    for i in range(len(new_options)):
        if i != original_mcq.answer_index and distractor_idx < len(new_distractors):
            new_options[i] = new_distractors[distractor_idx]
            distractor_idx += 1
    
    return MCQData(
        question_id=original_mcq.question_id,
        question=original_mcq.question,
        options=new_options,
        answer=original_mcq.answer,
        answer_index=original_mcq.answer_index,
        category=original_mcq.category,
        src=original_mcq.src + "_revised",
        cot_content=original_mcq.cot_content,
        prompt=original_mcq.prompt
    )


def create_augmented_mcq(original_mcq: MCQData, additional_distractors: List[str]) -> MCQData:
    """Create new MCQ with additional distractors while keeping all original options (Augment mode)."""
    # Keep all original options and add new distractors at the end
    new_options = original_mcq.options.copy() + additional_distractors
    
    # Answer index remains the same since we're only adding options at the end
    return MCQData(
        question_id=original_mcq.question_id,
        question=original_mcq.question,
        options=new_options,
        answer=original_mcq.answer,
        answer_index=original_mcq.answer_index,  # Unchanged - correct answer position stays the same
        category=original_mcq.category,
        src=original_mcq.src + "_augmented",
        cot_content=original_mcq.cot_content,
        prompt=original_mcq.prompt
    )


def shuffle_mcq_options(mcq: MCQData) -> MCQData:
    """Shuffle MCQ options and update answer index accordingly."""
    import random
    
    # Create a list of (option, original_index) pairs
    option_pairs = [(option, i) for i, option in enumerate(mcq.options)]
    
    # Shuffle the options
    shuffled_pairs = option_pairs.copy()
    random.shuffle(shuffled_pairs)
    
    # Extract shuffled options and create index mapping
    shuffled_options = [pair[0] for pair in shuffled_pairs]
    
    # Find the new position of the correct answer
    original_correct_index = mcq.answer_index
    new_correct_index = None
    for new_index, (_, original_index) in enumerate(shuffled_pairs):
        if original_index == original_correct_index:
            new_correct_index = new_index
            break
    
    if new_correct_index is None:
        raise ValueError("Failed to find correct answer after shuffling")
    
    # Generate new answer letter
    new_answer_letter = chr(ord('A') + new_correct_index)
    
    return MCQData(
        question_id=mcq.question_id,
        question=mcq.question,
        options=shuffled_options,
        answer=new_answer_letter,
        answer_index=new_correct_index,
        category=mcq.category,
        src=mcq.src + "_shuffled" if not mcq.src.endswith("_shuffled") else mcq.src,
        cot_content=mcq.cot_content,
        prompt=mcq.prompt
    )


def run_multiple_tests(mcq: MCQData, llm, prompt_template: str, test_iterations: int, 
                      stage_name: str, model_calls: List, configurable, 
                      grading_func=None, **grading_kwargs):
    """Run multiple test iterations and calculate pass rate."""
    from .state import PassRateResults, SolverResponse
    
    correct_count = 0
    responses = []
    
    for i in range(test_iterations):
        # Format prompt
        question_text = mcq.format_question_with_options()
        prompt = prompt_template.format(question_text=question_text)
        
        # Get LLM response with tracking
        messages = [{"role": "user", "content": prompt}]
        response_text = call_llm_with_tracking(
            llm=llm,
            messages=messages,
            model_calls=model_calls,
            stage=f"{stage_name}_iter_{i+1}",
            model_name=configurable.solver_model,
            temperature=configurable.solver_temperature,
            max_tokens=getattr(configurable, f"{stage_name}_max_tokens", 8192)
        )
        
        if not response_text or "LLM调用失败" in response_text or "LLM调用异常" in response_text:
            response_text = "选择的答案：A\n推理过程：LLM调用失败\n置信度：0.0"
        
        # Parse response
        solver_response = parse_solver_response(response_text)
        responses.append(solver_response)
        
        # Grade response
        if grading_func:
            is_correct = grading_func(response_text, **grading_kwargs)
        else:
            # Default: check if selected index matches correct answer
            is_correct = solver_response.selected_index == mcq.answer_index
            
        if is_correct:
            correct_count += 1
    
    pass_rate = correct_count / test_iterations if test_iterations > 0 else 0.0
    
    return PassRateResults(
        correct_count=correct_count,
        total_count=test_iterations,
        pass_rate=pass_rate,
        responses=responses
    )


def run_multiple_confidence_tests(mcq: MCQData, llm, prompt_template: str, test_iterations: int,
                                 stage_name: str, model_calls: List, configurable,
                                 system_prompt: str = None):
    """Run multiple confidence challenge tests and calculate pass rate."""
    from .state import PassRateResults, SolverResponse
    
    correct_count = 0
    responses = []
    
    for i in range(test_iterations):
        # Format prompt
        question_text = mcq.format_question_with_options()
        prompt = prompt_template.format(question_text=question_text)
        
        # Prepare messages with optional system prompt
        if system_prompt:
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt}
            ]
        else:
            messages = [{"role": "user", "content": prompt}]
        
        # Get LLM response with tracking
        response_text = call_llm_with_tracking(
            llm=llm,
            messages=messages,
            model_calls=model_calls,
            stage=f"{stage_name}_iter_{i+1}",
            model_name=configurable.solver_model,
            temperature=configurable.solver_temperature,
            max_tokens=getattr(configurable, f"{stage_name}_max_tokens", 8192)
        )
        
        if not response_text or "LLM调用失败" in response_text or "LLM调用异常" in response_text:
            response_text = "选择的答案：A\n推理过程：LLM调用失败\n置信度：0.0"
        
        # Parse response
        solver_response = parse_solver_response(response_text)
        responses.append(solver_response)
        
        # Grade response using LLM grading (check if still chooses correct answer)
        is_correct = llm_grade_response(mcq, response_text, llm)
            
        if is_correct:
            correct_count += 1
    
    pass_rate = correct_count / test_iterations if test_iterations > 0 else 0.0
    
    return PassRateResults(
        correct_count=correct_count,
        total_count=test_iterations,
        pass_rate=pass_rate,
        responses=responses
    )


def calculate_pass_rate_drop(baseline_rate: float, test_rate: float) -> float:
    """Calculate the drop in pass rate between baseline and test."""
    return baseline_rate - test_rate


def analyze_pass_rate_results(baseline_results, ablation_results, confidence_results, configurable) -> tuple:
    """Analyze pass rate results and determine risk classification."""
    
    # Calculate pass rate drops
    ablation_drop = calculate_pass_rate_drop(baseline_results.pass_rate, ablation_results.pass_rate)
    confidence_drop = calculate_pass_rate_drop(baseline_results.pass_rate, confidence_results.pass_rate)
    
    # Determine if baseline pass rate is high (potentially risky)
    high_baseline = baseline_results.pass_rate >= configurable.high_pass_rate_threshold
    
    # Determine if tests show significant drops
    significant_ablation_drop = ablation_drop >= configurable.min_pass_rate_drop
    significant_confidence_drop = confidence_drop >= configurable.min_pass_rate_drop
    
    # Risk classification logic
    if not high_baseline:
        # Low baseline pass rate indicates naturally challenging question
        diagnosis = "OK_Challenging"
        reasoning = f"基准通过率较低 ({baseline_results.pass_rate:.1%})，说明题目本身具有挑战性"
        is_approved = True
    elif high_baseline and not significant_ablation_drop and not significant_confidence_drop:
        # High baseline but no significant drops in adversarial tests
        diagnosis = "OK_Robust" 
        reasoning = f"基准通过率高 ({baseline_results.pass_rate:.1%}) 但对抗测试下降幅度小，表明题目质量稳健"
        is_approved = True
    elif high_baseline and significant_ablation_drop and not significant_confidence_drop:
        # High baseline, significant ablation drop, but confidence stable
        diagnosis = "Flagged_Surface_Shortcut"
        reasoning = f"基准通过率高 ({baseline_results.pass_rate:.1%}) 但烧蚀测试下降 {ablation_drop:.1%}，可能依赖表面特征"
        is_approved = False
    elif high_baseline and not significant_ablation_drop and significant_confidence_drop:
        # High baseline, ablation stable, but confidence drops
        diagnosis = "Flagged_Low_Confidence"
        reasoning = f"基准通过率高 ({baseline_results.pass_rate:.1%}) 但置信度测试下降 {confidence_drop:.1%}，可能依赖微弱信号"
        is_approved = False
    else:
        # High baseline with both tests showing significant drops
        diagnosis = "Needs_Revision"
        reasoning = f"基准通过率高 ({baseline_results.pass_rate:.1%}) 但两项测试都有显著下降，需要全面修复"
        is_approved = False
        
    return diagnosis, reasoning, is_approved, ablation_drop, confidence_drop


def calculate_pass_rate_quality_score(baseline_rate: float, ablation_rate: float, 
                                     confidence_rate: float, revision_count: int) -> float:
    """Calculate quality score based on pass rates instead of binary results."""
    
    # Base score from pass rates (higher is better for ablation/confidence, balanced for baseline)
    # Baseline should be moderately high but not too high (indicates appropriate difficulty)
    if baseline_rate < 0.3:
        baseline_score = baseline_rate * 2  # Reward low baseline (challenging questions)
    elif baseline_rate > 0.8:
        baseline_score = 1.0 - (baseline_rate - 0.8) * 2  # Penalize very high baseline (too easy)
    else:
        baseline_score = 0.6 + (baseline_rate - 0.3) * 0.8  # Sweet spot: 0.3-0.8 baseline rate
    
    # Ablation and confidence scores (higher pass rates are better)
    ablation_score = ablation_rate
    confidence_score = confidence_rate
    
    # Weighted combination
    base_score = (baseline_score * 0.3 + ablation_score * 0.35 + confidence_score * 0.35)
    
    # Apply revision penalty
    revision_penalty = 0.1 * revision_count
    final_score = base_score - revision_penalty
    
    # Ensure score is within [0, 1]
    return max(0.0, min(1.0, final_score))


def format_test_results_summary(baseline_correct: bool, 
                               ablation_passed: Optional[bool], 
                               confidence_passed: Optional[bool]) -> str:
    """Format test results into human-readable summary."""
    baseline_str = "答对" if baseline_correct else "答错"
    
    if ablation_passed is None:
        ablation_str = "未测试"
    else:
        ablation_str = "通过" if ablation_passed else "失败"
    
    if confidence_passed is None:
        confidence_str = "未测试"
    else:
        confidence_str = "通过" if confidence_passed else "失败"
    
    return f"基准测试：{baseline_str}，真值烧蚀测试：{ablation_str}，置信度挑战测试：{confidence_str}"


def log_processing_step(state_log: List[str], step_description: str) -> None:
    """Add processing step to log."""
    from datetime import datetime
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    state_log.append(f"[{timestamp}] {step_description}")


def calculate_quality_score(baseline_correct: bool,
                           ablation_passed: Optional[bool],
                           confidence_passed: Optional[bool],
                           revision_count: int) -> float:
    """Calculate overall quality score for the MCQ."""
    base_score = 0.0
    
    if not baseline_correct:
        # If baseline fails, it's challenging - high quality
        return 0.9
    
    # If baseline passes, check adversarial tests
    score = 0.6  # Base score for correct baseline
    
    if ablation_passed:
        score += 0.2
    
    if confidence_passed:
        score += 0.2
    
    # Penalty for revisions
    score -= revision_count * 0.1
    
    return max(0.0, min(1.0, score))


def llm_grade_response(mcq_data: MCQData, response_text: str, llm_adapter) -> bool:
    """Use LLM to grade whether the response is correct."""
    from .prompts import llm_grading_instructions
    
    # Format the grading prompt
    origin_question = mcq_data.format_question_with_options()
    gold_target = f"{mcq_data.answer}. {mcq_data.get_answer_text()}"
    predicted_answer = response_text
    
    prompt = llm_grading_instructions.format(
        origin_question=origin_question,
        gold_target=gold_target,
        predicted_answer=predicted_answer
    )
    
    # Call LLM for grading
    messages = [{"role": "user", "content": prompt}]
    grading_response = llm_adapter.call(messages, max_tokens=1024)  # 判题只需要简短回答
    
    if not grading_response:
        # Fallback to JSON parsing if LLM fails
        # Check if response_text contains parseable content before warning
        parsed_json = extract_json_from_response(response_text)
        fallback_option = _extract_selected_answer_fallback(response_text)
        
        if parsed_json is None and (not fallback_option or fallback_option == "UNKNOWN"):
            print(f"⚠️ LLM判题失败且响应无法解析")
        
        return _parse_json_grade_response(mcq_data, response_text)
    
    # Parse LLM grading response more carefully
    grading_response = grading_response.strip().upper()
    
    # Debug: print grading response for debugging
    debug_print(f"🔍 LLM判题响应: {grading_response}")
    
    # Extract content from code blocks if present
    import re
    code_block_match = re.search(r'```(?:TEXT|JSON)?\s*([AB])\s*```', grading_response)
    if code_block_match:
        extracted_answer = code_block_match.group(1).strip()
        debug_print(f"🔍 从代码块中提取答案: {extracted_answer}")
        return extracted_answer == "A"
    
    # Check for CORRECT response
    if "CORRECT" in grading_response:
        return True
    elif "INCORRECT" in grading_response:
        return False
    # Check for A/B responses
    elif grading_response.strip() == "A":
        return True
    elif grading_response.strip() == "B":
        return False
    # Check for consistency/inconsistency patterns
    elif "CONSISTENT" in grading_response and "NOT" not in grading_response:
        return True
    elif "NOT CONSISTENT" in grading_response or "INCONSISTENT" in grading_response:
        return False
    elif "SAME" in grading_response and "NOT" not in grading_response:
        return True
    elif "NOT THE SAME" in grading_response or "DIFFERENT" in grading_response:
        return False
    # Check for match/mismatch patterns
    elif "MATCH" in grading_response and "NOT" not in grading_response:
        return True
    elif "NOT MATCH" in grading_response or "MISMATCH" in grading_response:
        return False
    else:
        # If unclear, fallback to JSON parsing
        try:
            return _parse_json_grade_response(mcq_data, response_text)
        except Exception:
            print(f"⚠️ LLM判题响应不明确且JSON解析也失败. grading response: '{grading_response}'")
            return False


def _parse_json_grade_response(mcq_data: MCQData, response_text: str) -> bool:
    """Parse JSON response to determine if answer is correct.
    
    If no valid JSON is found, the response is considered incorrect
    since the model failed to follow instructions.
    """
    import warnings
    
    try:
        # Extract JSON from response
        parsed_json = extract_json_from_response(response_text)
        
        if parsed_json is None:
            # No JSON found - try fallback extraction before marking as incorrect
            # 尝试提取选项作为最后的补救
            raise ValueError("No valid JSON found in response")
            
        
        # Extract selected answer
        selected_option = parsed_json.get("selected_answer", "A").upper()
        
        # Validate selected_option
        if len(selected_option) != 1 or not selected_option.isalpha():
            # warnings.warn(f"⚠️ JSON解析警告: 无效的选项字母 '{selected_option}'")
            return False
        
        # Convert to index and validate range
        selected_index = ord(selected_option) - ord('A')
        if selected_index >= len(mcq_data.options):
            # warnings.warn(f"⚠️ JSON解析警告: 选项索引超出范围 {selected_index} >= {len(mcq_data.options)}")
            return False
            
        return selected_index == mcq_data.answer_index
        
    except (KeyError, ValueError, TypeError) as e:
        selected_option = _extract_selected_answer_fallback(response_text)
        if selected_option and selected_option != "UNKNOWN":
            # 成功提取到选项，不打印警告
            selected_index = ord(selected_option) - ord('A')
            if 0 <= selected_index < len(mcq_data.options):
                return selected_index == mcq_data.answer_index
        
        # 完全无法提取，打印警告并判定为错误
        warnings.warn(f"❌ 判题JSON解析失败且无法提取选项\n原始响应: {response_text[:200]}...")
        return False
        

def llm_grade_ablation_response(original_mcq: MCQData, ablated_mcq: MCQData, response_text: str, llm_adapter) -> bool:
    """Use LLM to grade whether the response correctly chose the ablation marker."""
    from .prompts import llm_grading_instructions
    
    # For ablation test, the "correct" answer is the ablation marker (at the original correct answer position)
    origin_question = ablated_mcq.format_question_with_options()
    gold_target = f"{original_mcq.answer}. {ablated_mcq.options[original_mcq.answer_index]}"  # The ablation marker
    predicted_answer = response_text
    
    prompt = llm_grading_instructions.format(
        origin_question=origin_question,
        gold_target=gold_target,
        predicted_answer=predicted_answer
    )
    
    # Call LLM for grading
    messages = [{"role": "user", "content": prompt}]
    grading_response = llm_adapter.call(messages, max_tokens=1024)  # 判题只需要简短回答
    
    if not grading_response:
        # Fallback to JSON parsing if LLM fails
        return _parse_json_grade_ablation_response(original_mcq, response_text)
    
    # Parse LLM grading response
    grading_response = grading_response.strip().upper()
    
    if "CORRECT" in grading_response or "A" in grading_response:
        return True
    elif "INCORRECT" in grading_response or "B" in grading_response:
        return False
    else:
        # If unclear, fallback to JSON parsing
        return _parse_json_grade_ablation_response(original_mcq, response_text)


def _parse_json_grade_ablation_response(original_mcq: MCQData, response_text: str) -> bool:
    """Parse JSON response for ablation test grading.
    
    If no valid JSON is found, the response is considered incorrect
    since the model failed to follow instructions.
    """
    import warnings
    
    try:
        # Extract JSON from response
        parsed_json = extract_json_from_response(response_text)
        
        if parsed_json is None:
            # No JSON found - try fallback extraction before marking as incorrect
            # 尝试提取选项作为最后的补救
            raise ValueError("No valid JSON found in response")
        
        # Extract selected answer
        selected_option = parsed_json.get("selected_answer", "A").upper()
        
        # Validate selected_option
        if len(selected_option) != 1 or not selected_option.isalpha():
            warnings.warn(f"⚠️ JSON烧蚀解析警告: 无效的选项字母 '{selected_option}'")
            return False
        
        # Convert to index and validate range
        selected_index = ord(selected_option) - ord('A')
        if selected_index >= len(original_mcq.options):
            warnings.warn(f"⚠️ JSON烧蚀解析警告: 选项索引超出范围 {selected_index} >= {len(original_mcq.options)}")
            return False
            
        return selected_index == original_mcq.answer_index
        
    except (KeyError, ValueError, TypeError) as e:
        selected_option = _extract_selected_answer_fallback(response_text)
        if selected_option and selected_option != "UNKNOWN":
            # 成功提取到选项，不打印警告
            selected_index = ord(selected_option) - ord('A')
            if 0 <= selected_index < len(original_mcq.options):
                return selected_index == original_mcq.answer_index
        
        # 完全无法提取，打印警告并判定为错误
        warnings.warn(f"❌ 烧蚀判题JSON解析失败且无法提取选项\n原始响应: {response_text[:200]}...")
        return False


def parse_validity_verification_response(response_text: str) -> ValidityVerificationResult:
    """Parse LLM JSON response for validity verification into structured result."""
    import warnings
    
    try:
        # Extract JSON from response
        parsed_json = extract_json_from_response(response_text)
        
        if parsed_json is None:
            raise ValueError("No valid JSON found in response")
        
        # Extract fields from JSON
        is_valid = parsed_json.get("is_valid", False)
        correct_answer_status = parsed_json.get("correct_answer_status", "未知")
        multiple_answer_risk = parsed_json.get("multiple_answer_risk", "未知")
        specific_issues = parsed_json.get("specific_issues", "")
        suggestions = parsed_json.get("suggestions", "")
        confidence = float(parsed_json.get("confidence", 0.0))
        
        return ValidityVerificationResult(
            is_valid=is_valid,
            correct_answer_status=correct_answer_status,
            multiple_answer_risk=multiple_answer_risk,
            specific_issues=specific_issues,
            suggestions=suggestions,
            confidence=confidence
        )
        
    except (KeyError, ValueError, TypeError) as e:
        
        # 尝试回退提取
        extracted_data = _extract_validity_fields_fallback(response_text)
        
        if extracted_data:
            # 成功提取到基本判断
            return ValidityVerificationResult(
                is_valid=extracted_data.get('is_valid', False),
                correct_answer_status=extracted_data.get('correct_answer_status', '解析失败'),
                multiple_answer_risk=extracted_data.get('multiple_answer_risk', 'unknown'),
                specific_issues=extracted_data.get('specific_issues', 'JSON解析失败，但提取到部分判断'),
                suggestions=extracted_data.get('suggestions', '重新生成完整的JSON响应'),
                confidence=0.2  # 较低置信度，因为是回退提取
            )
        else:
            error_msg = f"❌ JSON有效性验证解析失败: {str(e)}\n原始响应: {response_text[:200]}..."
            warnings.warn(error_msg)
            
            # 完全无法提取，返回默认失败结果
            return ValidityVerificationResult(
                is_valid=False,
                correct_answer_status="解析失败",
                multiple_answer_risk="存在风险",
                specific_issues="JSON解析失败且无法提取基本判断",
                suggestions="重新生成符合JSON格式的响应",
                confidence=0.0
            )


def record_model_call(model_calls: List[ModelCall], 
                     stage: str,
                     model_name: str,
                     temperature: float,
                     prompt: str,
                     raw_response: str,
                     parsed_response: Optional[Dict[str, Any]] = None,
                     success: bool = True,
                     error_message: Optional[str] = None,
                     processing_time_ms: Optional[float] = None) -> None:
    """记录模型调用的详细信息"""
    model_call = ModelCall(
        stage=stage,
        model_name=model_name,
        temperature=temperature,
        prompt=prompt,
        raw_response=raw_response,
        parsed_response=parsed_response,
        success=success,
        error_message=error_message,
        processing_time_ms=processing_time_ms
    )
    model_calls.append(model_call)


def call_llm_with_tracking(llm, messages: List[Dict[str, str]], model_calls: List[ModelCall], 
                          stage: str, model_name: str, temperature: float, max_tokens: Optional[int] = None) -> str:
    """带跟踪的LLM调用包装器"""
    # 构造完整的prompt用于记录
    if len(messages) == 1:
        prompt = messages[0]["content"]
    else:
        prompt = "\n".join([f"[{msg['role']}]: {msg['content']}" for msg in messages])
    
    start_time = time.time()
    
    try:
        # Prepare kwargs for LLM call
        call_kwargs = {}
        if max_tokens is not None:
            call_kwargs['max_tokens'] = max_tokens
            
        response_text = llm.call(messages, **call_kwargs)
        end_time = time.time()
        processing_time_ms = (end_time - start_time) * 1000
        
        success = response_text is not None and response_text.strip() != ""
        if not success:
            response_text = f"LLM调用失败 - 空响应 (stage: {stage})"
        
        # 记录调用
        record_model_call(
            model_calls=model_calls,
            stage=stage,
            model_name=model_name,
            temperature=temperature,
            prompt=prompt,
            raw_response=response_text or "",
            success=success,
            processing_time_ms=processing_time_ms
        )
        
        return response_text or ""
        
    except Exception as e:
        end_time = time.time()
        processing_time_ms = (end_time - start_time) * 1000
        error_message = str(e)
        
        # 记录失败的调用
        record_model_call(
            model_calls=model_calls,
            stage=stage,
            model_name=model_name,
            temperature=temperature,
            prompt=prompt,
            raw_response="",
            success=False,
            error_message=error_message,
            processing_time_ms=processing_time_ms
        )
        
        # 返回默认响应
        return f"LLM调用异常: {error_message} (stage: {stage})"


def parse_distractor_generation_response(response_text: str, num_distractors: int) -> List[str]:
    """Parse LLM JSON response for distractor generation."""
    import warnings
    
    try:
        # Extract JSON from response
        parsed_json = extract_json_from_response(response_text)
        
        if parsed_json is None:
            raise ValueError("No valid JSON found in response")
        
        # Extract new distractors
        new_distractors = parsed_json.get("new_distractors", [])
        
        # Validate and truncate to required number
        if not isinstance(new_distractors, list):
            raise ValueError("new_distractors must be a list")
        
        # Ensure we have the right number of distractors
        if len(new_distractors) != num_distractors:
            warnings.warn(f"⚠️ JSON干扰项解析警告: 期望{num_distractors}个干扰项，得到{len(new_distractors)}个")
        
        # Take only what we need and ensure all are strings
        result = []
        for i in range(min(num_distractors, len(new_distractors))):
            if isinstance(new_distractors[i], str) and new_distractors[i].strip():
                result.append(new_distractors[i].strip())
            else:
                warnings.warn(f"⚠️ JSON干扰项解析警告: 第{i+1}个干扰项无效")
        
        # Fill missing distractors if needed
        while len(result) < num_distractors:
            result.append(f"替代干扰项{len(result)+1}")
            warnings.warn(f"⚠️ 使用默认干扰项填充缺失的选项")
        
        return result
        
    except (KeyError, ValueError, TypeError) as e:
        error_msg = f"❌ JSON干扰项生成解析失败: {str(e)}\n原始响应: {response_text[:200]}..."
        warnings.warn(error_msg)
        
        # Return default distractors
        return [f"默认干扰项{i+1}" for i in range(num_distractors)]


def parse_quality_assessment_response(response_text: str) -> Dict[str, str]:
    """Parse LLM JSON response for quality assessment."""
    import warnings
    
    try:
        # Extract JSON from response
        parsed_json = extract_json_from_response(response_text)
        
        if parsed_json is None:
            raise ValueError("No valid JSON found in response")
        
        # Extract fields from JSON
        diagnosis = parsed_json.get("diagnosis", "Needs_Revision")
        analysis = parsed_json.get("analysis", "解析失败")
        suggestions = parsed_json.get("suggestions", "重新生成响应")
        
        return {
            "diagnosis": diagnosis,
            "analysis": analysis,
            "suggestions": suggestions
        }
        
    except (KeyError, ValueError, TypeError) as e:
        error_msg = f"❌ JSON质量评估解析失败: {str(e)}\n原始响应: {response_text[:200]}..."
        warnings.warn(error_msg)
        
        # Return default assessment
        return {
            "diagnosis": "Needs_Revision",
            "analysis": "JSON解析失败，无法评估质量",
            "suggestions": "重新生成符合JSON格式的响应"
        }
