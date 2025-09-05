"""Node implementations for MCQ Quality Assessment Pipeline."""


from typing import Dict, Any
from .utils import debug_print



try:
    from langchain_core.runnables import RunnableConfig
except ImportError:
    print("Warning: LangChain dependencies not found.")
    class RunnableConfig:
        def __init__(self, *args, **kwargs): pass

from .state import (
    MCQAssessmentState, 
    MCQData,
    SolverResponse,
    TestResults,
    DistractorRevision,
    QualityDiagnosis,
    ValidityVerificationResult
)
from .configuration import MCQPipelineConfiguration
from .api_adapters import LLMFactory
from .prompts import (
    mcq_solver_instructions,
    truth_ablation_instructions,
    confidence_challenge_system_prompt,
    confidence_challenge_instructions,
    distractor_generation_instructions,
    distractor_augmentation_instructions,
    quality_assessment_instructions,
    mcq_validity_verification_instructions
)
from .utils import (
    parse_solver_response,
    create_ablated_mcq,
    create_confidence_challenge_mcq,
    format_test_results_summary,
    log_processing_step,
    calculate_quality_score,
    get_distractor_options,
    create_revised_mcq,
    create_augmented_mcq,
    shuffle_mcq_options,
    parse_validity_verification_response,
    parse_distractor_generation_response,
    parse_quality_assessment_response,
    call_llm_with_tracking,
    llm_grade_response,
    llm_grade_ablation_response,
    run_multiple_tests,
    run_multiple_confidence_tests,
    analyze_pass_rate_results,
    calculate_pass_rate_quality_score
)


def baseline_assessment(state: MCQAssessmentState, config: RunnableConfig) -> Dict[str, Any]:
    """Stage 1: Baseline Assessment - Multiple iterations to calculate pass rate."""
    debug_print("🔍 [DEBUG] 进入 baseline_assessment 节点")
    configurable = MCQPipelineConfiguration.from_runnable_config(config)
    
    # Initialize processing log and model calls tracking
    if "processing_log" not in state:
        state["processing_log"] = []
    if "model_calls" not in state:
        state["model_calls"] = []
    
    log_processing_step(state["processing_log"], f"开始基准评估阶段 (进行 {configurable.test_iterations} 次)")
    
    # Initialize solver LLM using adapter
    solver_config = {
        "provider": configurable.solver_provider,
        "model": configurable.solver_model,
        "temperature": configurable.solver_temperature,
        "base_url": configurable.solver_base_url,
        "api_key": configurable.solver_api_key
    }
    llm = LLMFactory.create_from_config(solver_config)
    
    # Run multiple tests to calculate pass rate
    def grade_baseline_response(response_text, **kwargs):
        return llm_grade_response(state["original_mcq"], response_text, llm)
    
    baseline_results = run_multiple_tests(
        mcq=state["original_mcq"],
        llm=llm,
        prompt_template=mcq_solver_instructions,
        test_iterations=configurable.test_iterations,
        stage_name="baseline_assessment",
        model_calls=state["model_calls"],
        configurable=configurable,
        grading_func=grade_baseline_response
    )
    
    # For backward compatibility, also determine single result
    first_response = baseline_results.responses[0] if baseline_results.responses else None
    is_correct = baseline_results.pass_rate > 0.5  # Majority vote for single result
    
    log_processing_step(
        state["processing_log"],
        f"基准测试完成 - 通过率: {baseline_results.pass_rate:.1%} "
        f"({baseline_results.correct_count}/{baseline_results.total_count})"
    )
    
    # Initialize test results with baseline data
    if "test_results" not in state:
        from .state import TestResults
        state["test_results"] = TestResults()
    
    state["test_results"].baseline_pass_rate = baseline_results
    
    debug_print(f"🔍 [DEBUG] baseline_assessment 返回: baseline_pass_rate={baseline_results.pass_rate:.1%}")
    
    return {
        "baseline_response": first_response,
        "baseline_correct": is_correct,
        "test_results": state["test_results"],
        "adversarial_test_threshold": configurable.adversarial_test_threshold,  # Store for routing
        "processing_log": state["processing_log"],
        "model_calls": state["model_calls"]
    }


def truth_ablation_test(state: MCQAssessmentState, config: RunnableConfig) -> Dict[str, Any]:
    """Stage 2A: Truth Ablation Test - Multiple iterations to calculate pass rate."""
    debug_print("🔍 [DEBUG] 进入 truth_ablation_test 节点")
    configurable = MCQPipelineConfiguration.from_runnable_config(config)
    
    log_processing_step(state["processing_log"], f"开始真值烧蚀测试 (进行 {configurable.test_iterations} 次)")
    
    # Create ablated MCQ
    ablated_mcq = create_ablated_mcq(
        state["original_mcq"], 
        configurable.ablation_marker
    )
    
    # Initialize solver LLM using adapter
    solver_config = {
        "provider": configurable.solver_provider,
        "model": configurable.solver_model,
        "temperature": configurable.solver_temperature,
        "base_url": configurable.solver_base_url,
        "api_key": configurable.solver_api_key
    }
    llm = LLMFactory.create_from_config(solver_config)
    
    # Run multiple ablation tests to calculate pass rate
    def grade_ablation_response(response_text, **kwargs):
        return llm_grade_ablation_response(
            state["original_mcq"], 
            ablated_mcq, 
            response_text, 
            llm
        )
    
    ablation_results = run_multiple_tests(
        mcq=ablated_mcq,
        llm=llm,
        prompt_template=truth_ablation_instructions,
        test_iterations=configurable.test_iterations,
        stage_name="truth_ablation_test",
        model_calls=state["model_calls"],
        configurable=configurable,
        grading_func=grade_ablation_response
    )
    
    # For backward compatibility
    first_response = ablation_results.responses[0] if ablation_results.responses else None
    ablation_passed = ablation_results.pass_rate > 0.5
    
    log_processing_step(
        state["processing_log"],
        f"真值烧蚀测试完成 - 通过率: {ablation_results.pass_rate:.1%} "
        f"({ablation_results.correct_count}/{ablation_results.total_count})"
    )
    
    # Update test results
    state["test_results"].truth_ablation_passed = ablation_passed
    state["test_results"].truth_ablation_response = first_response
    state["test_results"].truth_ablation_pass_rate = ablation_results
    
    debug_print(f"🔍 [DEBUG] truth_ablation_test 返回: ablation_pass_rate={ablation_results.pass_rate:.1%}")
    
    return {
        "ablated_mcq": ablated_mcq,
        "test_results": state["test_results"],
        "processing_log": state["processing_log"],
        "model_calls": state["model_calls"]
    }


def confidence_challenge_test(state: MCQAssessmentState, config: RunnableConfig) -> Dict[str, Any]:
    """Stage 2B: Confidence Challenge Test - Multiple iterations to calculate pass rate."""
    debug_print("🔍 [DEBUG] 进入 confidence_challenge_test 节点")
    configurable = MCQPipelineConfiguration.from_runnable_config(config)
    
    log_processing_step(state["processing_log"], f"开始置信度挑战测试 (进行 {configurable.test_iterations} 次)")
    
    # Create confidence challenge MCQ
    confidence_mcq = create_confidence_challenge_mcq(
        state["original_mcq"],
        configurable.uncertain_option
    )
    
    # Initialize solver LLM using adapter
    solver_config = {
        "provider": configurable.solver_provider,
        "model": configurable.solver_model,
        "temperature": configurable.solver_temperature,
        "base_url": configurable.solver_base_url,
        "api_key": configurable.solver_api_key
    }
    llm = LLMFactory.create_from_config(solver_config)
    
    # Run multiple confidence challenge tests to calculate pass rate
    confidence_results = run_multiple_confidence_tests(
        mcq=state["original_mcq"],  # Use original MCQ for grading against correct answer
        llm=llm,
        prompt_template=confidence_challenge_instructions,
        test_iterations=configurable.test_iterations,
        stage_name="confidence_challenge_test",
        model_calls=state["model_calls"],
        configurable=configurable,
        system_prompt=configurable.high_risk_system_prompt
    )
    
    # For backward compatibility
    first_response = confidence_results.responses[0] if confidence_results.responses else None
    confidence_passed = confidence_results.pass_rate > 0.5
    
    log_processing_step(
        state["processing_log"],
        f"置信度挑战测试完成 - 通过率: {confidence_results.pass_rate:.1%} "
        f"({confidence_results.correct_count}/{confidence_results.total_count})"
    )
    
    # Update test results
    state["test_results"].confidence_challenge_passed = confidence_passed
    state["test_results"].confidence_challenge_response = first_response
    state["test_results"].confidence_challenge_pass_rate = confidence_results
    
    debug_print(f"🔍 [DEBUG] confidence_challenge_test 返回: confidence_pass_rate={confidence_results.pass_rate:.1%}")
    
    return {
        "confidence_mcq": confidence_mcq,
        "test_results": state["test_results"],
        "processing_log": state["processing_log"],
        "model_calls": state["model_calls"]
    }


def enhanced_arbitration(state: MCQAssessmentState, config: RunnableConfig) -> Dict[str, Any]:
    """Stage 3: Enhanced Arbitration Engine - Based on pass rate analysis."""
    debug_print("🔍 [DEBUG] 进入 enhanced_arbitration 节点")
    configurable = MCQPipelineConfiguration.from_runnable_config(config)
    
    log_processing_step(state["processing_log"], "开始增强型裁决分析 (基于通过率)")
    
    # Get pass rate results
    baseline_results = state["test_results"].baseline_pass_rate
    ablation_results = state["test_results"].truth_ablation_pass_rate
    confidence_results = state["test_results"].confidence_challenge_pass_rate
    
    debug_print(f"🔍 [DEBUG] arbitration 输入: baseline_rate={baseline_results.pass_rate:.1%}, "
               f"ablation_rate={ablation_results.pass_rate:.1%}, "
               f"confidence_rate={confidence_results.pass_rate:.1%}")
    
    # Analyze pass rate results and determine risk classification
    diagnosis, reasoning, is_approved, ablation_drop, confidence_drop = analyze_pass_rate_results(
        baseline_results, ablation_results, confidence_results, configurable
    )
    
    # Store pass rate drops for reference
    state["test_results"].ablation_pass_rate_drop = ablation_drop
    state["test_results"].confidence_pass_rate_drop = confidence_drop
    
    # Calculate quality score based on pass rates
    quality_score = calculate_pass_rate_quality_score(
        baseline_results.pass_rate, 
        ablation_results.pass_rate, 
        confidence_results.pass_rate,
        state.get("revision_count", 0)
    )
    
    log_processing_step(
        state["processing_log"],
        f"裁决完成 - 诊断: {diagnosis}, 质量分数: {quality_score:.2f}"
    )
    
    log_processing_step(
        state["processing_log"],
        f"通过率分析 - 基准: {baseline_results.pass_rate:.1%}, "
        f"烧蚀下降: {ablation_drop:.1%}, 置信度下降: {confidence_drop:.1%}"
    )
    
    debug_print(f"🔍 [DEBUG] enhanced_arbitration 返回: diagnosis={diagnosis}, score={quality_score:.2f}, approved={is_approved}")
    
    # Update legacy fields for backward compatibility
    baseline_correct = baseline_results.pass_rate > 0.5
    ablation_passed = ablation_results.pass_rate > 0.5
    confidence_passed = confidence_results.pass_rate > 0.5
    
    return {
        "quality_diagnosis": diagnosis,
        "diagnosis_reasoning": reasoning,
        "final_quality_score": quality_score,
        "is_approved": is_approved,
        "baseline_correct": baseline_correct,  # For backward compatibility
        "processing_log": state["processing_log"],
        "model_calls": state["model_calls"]
    }


def distractor_revision(state: MCQAssessmentState, config: RunnableConfig) -> Dict[str, Any]:
    """Stage 4: Distractor Revision - supports both replace and augment modes."""
    configurable = MCQPipelineConfiguration.from_runnable_config(config)
    
    # Determine revision mode and target count
    revision_mode = configurable.revision_mode
    target_option_count = configurable.target_option_count
    original_mcq = state["original_mcq"]
    original_option_count = len(original_mcq.options)
    
    log_processing_step(state["processing_log"], f"开始干扰项修复 - 模式: {revision_mode}")
    
    # Determine revision type based on diagnosis
    diagnosis = state["quality_diagnosis"]
    
    if diagnosis == "Flagged_Surface_Shortcut":
        revision_type = "surface_similarity"
        instructions = "生成与正确答案在表述风格、长度、关键词上更相似的干扰项"
    elif diagnosis == "Flagged_Low_Confidence":
        revision_type = "conceptual_difficulty"
        instructions = "生成代表常见错误概念的强干扰项，提高辨别难度"
    else:
        revision_type = "comprehensive"
        instructions = "生成既在表面特征相似又在概念上具有迷惑性的干扰项"
    
    # Initialize generator LLM using adapter
    generator_config = {
        "provider": configurable.generator_provider,
        "model": configurable.distractor_generator_model,
        "temperature": configurable.generator_temperature,
        "base_url": configurable.generator_base_url,
        "api_key": configurable.generator_api_key
    }
    llm = LLMFactory.create_from_config(generator_config)
    
    # Handle different revision modes
    if revision_mode == "replace":
        # Replace mode: current behavior
        original_distractors = get_distractor_options(original_mcq)
        num_distractors = len(original_distractors)
        
        prompt = distractor_generation_instructions.format(
            question=original_mcq.question,
            correct_answer=original_mcq.get_answer_text(),
            original_distractors="; ".join(original_distractors),
            revision_instructions=instructions,
            num_distractors=num_distractors
        )
        
        # Get LLM response with tracking
        messages = [{"role": "user", "content": prompt}]
        response_text = call_llm_with_tracking(
            llm=llm,
            messages=messages,
            model_calls=state["model_calls"],
            stage="distractor_revision_replace",
            model_name=configurable.distractor_generator_model,
            temperature=configurable.generator_temperature,
            max_tokens=configurable.distractor_max_tokens
        )
        
        # Parse new distractors
        if response_text and "LLM调用失败" not in response_text and "LLM调用异常" not in response_text:
            new_distractors = parse_distractor_generation_response(response_text, num_distractors)
        else:
            log_processing_step(state["processing_log"], "干扰项生成LLM调用失败，使用原始干扰项")
            new_distractors = original_distractors
        
        # Create revised MCQ (replace mode)
        revised_mcq = create_revised_mcq(original_mcq, new_distractors)
        
        # Apply option shuffling if enabled
        if configurable.shuffle_options_after_revision:
            revised_mcq = shuffle_mcq_options(revised_mcq)
            log_processing_step(state["processing_log"], "选项顺序已打乱以避免位置偏差")
        
        revision = DistractorRevision(
            revision_type=revision_type,
            revision_mode="replace",
            instructions=instructions,
            new_options=new_distractors,
            revised_mcq=revised_mcq,
            original_option_count=original_option_count,
            target_option_count=original_option_count
        )
        
        log_processing_step(
            state["processing_log"],
            f"干扰项替换完成 - 类型: {revision_type}, 替换了 {len(new_distractors)} 个干扰项"
        )
        
    elif revision_mode == "augment":
        # Augment mode: add additional distractors
        if target_option_count is None:
            # Default: add 2 more options
            target_option_count = original_option_count + 2
        
        num_new_distractors = target_option_count - original_option_count
        
        if num_new_distractors <= 0:
            log_processing_step(state["processing_log"], f"目标选项数 {target_option_count} 不大于原始数 {original_option_count}，使用替换模式")
            # Fallback to replace mode
            original_distractors = get_distractor_options(original_mcq)
            revised_mcq = create_revised_mcq(original_mcq, original_distractors)
            
            # Apply option shuffling if enabled  
            if configurable.shuffle_options_after_revision:
                revised_mcq = shuffle_mcq_options(revised_mcq)
                log_processing_step(state["processing_log"], "选项顺序已打乱以避免位置偏差")
                
            num_new_distractors = 0
            additional_distractors = []
        else:
            # Format all existing options for context
            existing_options_text = ""
            for i, option in enumerate(original_mcq.options):
                option_letter = chr(ord('A') + i)
                is_correct = " (正确答案)" if i == original_mcq.answer_index else ""
                existing_options_text += f"{option_letter}. {option}{is_correct}\n"
            
            correct_option_letter = chr(ord('A') + original_mcq.answer_index)
            
            prompt = distractor_augmentation_instructions.format(
                question=original_mcq.question,
                existing_options=existing_options_text.strip(),
                correct_answer=original_mcq.get_answer_text(),
                correct_option_letter=correct_option_letter,
                num_new_distractors=num_new_distractors,
                revision_instructions=instructions
            )
            
            # Get LLM response with tracking
            messages = [{"role": "user", "content": prompt}]
            response_text = call_llm_with_tracking(
                llm=llm,
                messages=messages,
                model_calls=state["model_calls"],
                stage="distractor_revision_augment",
                model_name=configurable.distractor_generator_model,
                temperature=configurable.generator_temperature,
                max_tokens=configurable.distractor_max_tokens
            )
            
            # Parse additional distractors
            if response_text and "LLM调用失败" not in response_text and "LLM调用异常" not in response_text:
                additional_distractors = parse_distractor_generation_response(response_text, num_new_distractors)
            else:
                log_processing_step(state["processing_log"], "干扰项扩增LLM调用失败，不添加新选项")
                additional_distractors = []
            
            # Create augmented MCQ
            revised_mcq = create_augmented_mcq(original_mcq, additional_distractors)
            
            # Apply option shuffling if enabled
            if configurable.shuffle_options_after_revision:
                revised_mcq = shuffle_mcq_options(revised_mcq)
                log_processing_step(state["processing_log"], "选项顺序已打乱以避免位置偏差")
        
        revision = DistractorRevision(
            revision_type=revision_type,
            revision_mode="augment",
            instructions=instructions,
            new_options=additional_distractors,
            revised_mcq=revised_mcq,
            original_option_count=original_option_count,
            target_option_count=len(revised_mcq.options)
        )
        
        log_processing_step(
            state["processing_log"],
            f"干扰项扩增完成 - 类型: {revision_type}, 从 {original_option_count} 个选项扩增到 {len(revised_mcq.options)} 个选项"
        )
    
    else:
        raise ValueError(f"Unknown revision mode: {revision_mode}")
    
    return {
        "distractor_revision": revision,
        "revised_mcq": revised_mcq,
        "revision_count": state.get("revision_count", 0) + 1,
        "processing_log": state["processing_log"],
        "model_calls": state["model_calls"]
    }


def revised_mcq_validation(state: MCQAssessmentState, config: RunnableConfig) -> Dict[str, Any]:
    """Stage 5: Validate revised MCQ - expect model to answer incorrectly now + verify question validity."""
    debug_print("🔍 [DEBUG] 进入 revised_mcq_validation 节点")
    configurable = MCQPipelineConfiguration.from_runnable_config(config)
    
    log_processing_step(state["processing_log"], "开始验证修改后的题目")
    
    # Test the revised MCQ
    revised_mcq = state["revised_mcq"]
    
    # Initialize solver LLM using adapter
    solver_config = {
        "provider": configurable.solver_provider,
        "model": configurable.solver_model,
        "temperature": configurable.solver_temperature,
        "base_url": configurable.solver_base_url,
        "api_key": configurable.solver_api_key
    }
    llm = LLMFactory.create_from_config(solver_config)
    
    # Step 1: Test model performance on revised MCQ (multiple iterations for pass rate)
    log_processing_step(state["processing_log"], f"步骤1: 测试模型在修改后题目上的表现 (进行 {configurable.test_iterations} 次)")
    
    # Run multiple tests to calculate pass rate for revised MCQ
    def grade_revised_response(response_text, **kwargs):
        return llm_grade_response(revised_mcq, response_text, llm)
    
    revised_results = run_multiple_tests(
        mcq=revised_mcq,
        llm=llm,
        prompt_template=mcq_solver_instructions,
        test_iterations=configurable.test_iterations,
        stage_name="revised_mcq_baseline_test",
        model_calls=state["model_calls"],
        configurable=configurable,
        grading_func=grade_revised_response
    )
    
    # For backward compatibility and detailed logging
    first_response = revised_results.responses[0] if revised_results.responses else None
    revised_correct = revised_results.pass_rate > 0.5  # Majority vote
    
    log_processing_step(
        state["processing_log"], 
        f"模型测试完成 - 通过率: {revised_results.pass_rate:.1%} "
        f"({revised_results.correct_count}/{revised_results.total_count})"
    )
    
    # Step 2: Verify question validity
    log_processing_step(state["processing_log"], "步骤2: 验证修改后题目的有效性")
    
    # Format options for validity check
    options_text = "\n".join([f"{chr(ord('A') + i)}. {option}" for i, option in enumerate(revised_mcq.options)])
    question_text = revised_mcq.format_question_with_options()
    
    validity_prompt = mcq_validity_verification_instructions.format(
        question=revised_mcq.question,
        options_text=options_text,
        correct_answer=revised_mcq.get_answer_text(),
        question_with_options=question_text
    )
    
    # Get validity verification response with tracking
    validity_messages = [{"role": "user", "content": validity_prompt}]
    validity_response_text = call_llm_with_tracking(
        llm=llm,
        messages=validity_messages,
        model_calls=state["model_calls"],
        stage="mcq_validity_verification",
        model_name=configurable.solver_model,
        temperature=configurable.solver_temperature,
        max_tokens=configurable.validity_max_tokens
    )
    
    if not validity_response_text or "LLM调用失败" in validity_response_text or "LLM调用异常" in validity_response_text:
        log_processing_step(state["processing_log"], "题目有效性验证LLM调用失败")
        validity_response_text = "题目有效性：无效\n正确答案状态：存在问题\n多答案风险：存在风险\n具体问题：LLM调用失败\n建议：重新验证\n置信度：0.0"
    
    # Parse validity verification result
    validity_result = parse_validity_verification_response(validity_response_text)
    
    log_processing_step(
        state["processing_log"],
        f"有效性验证完成 - 题目有效: {validity_result.is_valid}, "
        f"多答案风险: {validity_result.multiple_answer_risk}"
    )
    
    # Step 3: Determine final assessment based on pass rate analysis
    if not validity_result.is_valid:
        # Question is invalid - reject the revision
        success_diagnosis = "Revision_Invalid"
        success_reasoning = f"修改后的题目存在有效性问题: {validity_result.specific_issues}。需要重新修改干扰项。"
        is_approved = False
        quality_score = 0.40  # Low score for invalid question
    elif validity_result.multiple_answer_risk == "存在风险":
        # Multiple answer risk - be cautious
        success_diagnosis = "Revision_Risky"
        success_reasoning = f"修改后的题目存在多答案风险: {validity_result.specific_issues}。建议进一步优化干扰项。"
        is_approved = False
        quality_score = 0.60  # Medium score for risky question
    else:
        # Compare with original baseline pass rate for better assessment
        original_pass_rate = state["test_results"].baseline_pass_rate.pass_rate
        revised_pass_rate = revised_results.pass_rate
        pass_rate_drop = original_pass_rate - revised_pass_rate
        
        log_processing_step(
            state["processing_log"],
            f"通过率对比 - 原始: {original_pass_rate:.1%}, 修订后: {revised_pass_rate:.1%}, 下降: {pass_rate_drop:.1%}"
        )
        
        if pass_rate_drop >= configurable.min_pass_rate_drop:
            # Significant pass rate drop - successful revision!
            success_diagnosis = "Revision_Successful"
            success_reasoning = f"修改后通过率从 {original_pass_rate:.1%} 下降到 {revised_pass_rate:.1%}（降幅 {pass_rate_drop:.1%}），成功增强了题目难度。"
            is_approved = True
            quality_score = min(0.95, 0.75 + pass_rate_drop)  # Higher drop = higher score
        elif revised_pass_rate <= configurable.adversarial_test_threshold:
            # Low absolute pass rate - also considered successful
            success_diagnosis = "Revision_Successful"
            success_reasoning = f"修改后通过率降至 {revised_pass_rate:.1%}，虽然降幅不大但绝对通过率较低，题目具有挑战性。"
            is_approved = True
            quality_score = 0.80  # Good but not excellent
        else:
            # Pass rate still too high - needs more revision
            success_diagnosis = "Revision_Insufficient"
            success_reasoning = f"修改后通过率仍有 {revised_pass_rate:.1%}（降幅仅 {pass_rate_drop:.1%}），干扰项强度不足，需要进一步修改。"
            is_approved = False
            quality_score = 0.70 - (revised_pass_rate - configurable.adversarial_test_threshold)  # Penalty for high pass rate
    
    log_processing_step(
        state["processing_log"],
        f"最终评估 - 诊断: {success_diagnosis}, 质量分数: {quality_score:.2f}"
    )
    
    debug_print(f"🔍 [DEBUG] revised_mcq_validation 返回: diagnosis={success_diagnosis}, score={quality_score:.2f}, approved={is_approved}, valid={validity_result.is_valid}")
    
    return {
        "revised_baseline_response": first_response,
        "revised_baseline_correct": revised_correct,
        "revised_baseline_pass_rate": revised_results,  # Add pass rate results
        "validity_verification_result": validity_result,
        "quality_diagnosis": success_diagnosis,
        "diagnosis_reasoning": success_reasoning,
        "final_quality_score": quality_score,
        "is_approved": is_approved,
        "processing_log": state["processing_log"],
        "model_calls": state["model_calls"]
    }


def finalize_assessment(state: MCQAssessmentState, config: RunnableConfig) -> Dict[str, Any]:
    """Final node to wrap up the assessment."""
    debug_print("🔍 [DEBUG] 进入 finalize_assessment 节点")
    debug_print(f"🔍 [DEBUG] finalize 输入状态: quality_diagnosis={state.get('quality_diagnosis')}, final_quality_score={state.get('final_quality_score')}, is_approved={state.get('is_approved')}")
    log_processing_step(state["processing_log"], "评估流程完成")
    
    # If we reached here directly from baseline (model got it wrong), 
    # we need to set the diagnosis and quality score
    if state.get("quality_diagnosis") is None:
        # This happens when baseline_correct = False and we skip adversarial tests
        from .utils import calculate_quality_score
        
        quality_diagnosis = "OK_Challenging"
        diagnosis_reasoning = "模型在基准测试中答错，说明题目具有挑战性，现有干扰项已经足够强大。"
        final_quality_score = calculate_quality_score(
            baseline_correct=False, 
            ablation_passed=None, 
            confidence_passed=None, 
            revision_count=state.get("revision_count", 0)
        )
        is_approved = True
        
        log_processing_step(
            state["processing_log"],
            f"设置默认诊断 - 诊断: {quality_diagnosis}, 质量分数: {final_quality_score:.2f}"
        )
        
        debug_print(f"🔍 [DEBUG] finalize_assessment 设置默认值: diagnosis={quality_diagnosis}, score={final_quality_score:.2f}, approved={is_approved}")
        
        return {
            "quality_diagnosis": quality_diagnosis,
            "diagnosis_reasoning": diagnosis_reasoning,
            "final_quality_score": final_quality_score,
            "is_approved": is_approved,
            "baseline_response": state.get("baseline_response"),
            "baseline_correct": state.get("baseline_correct"),
            "test_results": state.get("test_results"),
            "revised_mcq": state.get("revised_mcq"),
            "revision_count": state.get("revision_count", 0),
            "processing_log": state["processing_log"],
            "model_calls": state.get("model_calls", [])
        }
    else:
        # Normal case - ensure all important state is preserved
        debug_print(f"🔍 [DEBUG] finalize_assessment 保持现有状态")
        
        return {
            "quality_diagnosis": state.get("quality_diagnosis"),
            "diagnosis_reasoning": state.get("diagnosis_reasoning", ""),
            "final_quality_score": state.get("final_quality_score"),
            "is_approved": state.get("is_approved", False),
            "baseline_response": state.get("baseline_response"),
            "baseline_correct": state.get("baseline_correct"),
            "test_results": state.get("test_results"),
            "revised_mcq": state.get("revised_mcq"),
            "revised_baseline_response": state.get("revised_baseline_response"),
            "revised_baseline_correct": state.get("revised_baseline_correct"),
            "validity_verification_result": state.get("validity_verification_result"),
            "revision_count": state.get("revision_count", 0),
            "processing_log": state["processing_log"],
            "model_calls": state.get("model_calls", [])
        }
