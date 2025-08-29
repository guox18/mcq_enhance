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
    parse_validity_verification_response,
    parse_distractor_generation_response,
    parse_quality_assessment_response,
    call_llm_with_tracking,
    llm_grade_response,
    llm_grade_ablation_response
)


def baseline_assessment(state: MCQAssessmentState, config: RunnableConfig) -> Dict[str, Any]:
    """Stage 1: Baseline Assessment - Initial solve and rapid triage."""
    debug_print("🔍 [DEBUG] 进入 baseline_assessment 节点")
    configurable = MCQPipelineConfiguration.from_runnable_config(config)
    
    # Initialize processing log and model calls tracking
    if "processing_log" not in state:
        state["processing_log"] = []
    if "model_calls" not in state:
        state["model_calls"] = []
    
    log_processing_step(state["processing_log"], "开始基准评估阶段")
    
    # Initialize solver LLM using adapter
    solver_config = {
        "provider": configurable.solver_provider,
        "model": configurable.solver_model,
        "temperature": configurable.solver_temperature,
        "base_url": configurable.solver_base_url,
        "api_key": configurable.solver_api_key
    }
    llm = LLMFactory.create_from_config(solver_config)
    
    # Format prompt
    question_text = state["original_mcq"].format_question_with_options()
    prompt = mcq_solver_instructions.format(question_text=question_text)
    
    # Get LLM response with tracking
    messages = [{"role": "user", "content": prompt}]
    response_text = call_llm_with_tracking(
        llm=llm,
        messages=messages,
        model_calls=state["model_calls"],
        stage="baseline_assessment",
        model_name=configurable.solver_model,
        temperature=configurable.solver_temperature,
        max_tokens=configurable.solver_max_tokens
    )
    
    if not response_text or "LLM调用失败" in response_text or "LLM调用异常" in response_text:
        log_processing_step(state["processing_log"], "LLM调用失败，使用默认响应")
        response_text = "选择的答案：A\n推理过程：LLM调用失败\n置信度：0.0"
    
    # Parse response
    solver_response = parse_solver_response(response_text)
    
    # Check if correct using LLM grading
    is_correct = llm_grade_response(state["original_mcq"], response_text, llm)
    
    # Log the grading result
    log_processing_step(
        state["processing_log"],
        f"LLM判题完成 - 结果: {'正确' if is_correct else '错误'}"
    )
    
    log_processing_step(
        state["processing_log"], 
        f"基准测试完成 - 模型选择: {solver_response.selected_option}, "
        f"正确答案: {state['original_mcq'].answer}, "
        f"结果: {'正确' if is_correct else '错误'}"
    )
    
    debug_print(f"🔍 [DEBUG] baseline_assessment 返回: baseline_correct={is_correct}")
    
    return {
        "baseline_response": solver_response,
        "baseline_correct": is_correct,
        "processing_log": state["processing_log"],
        "model_calls": state["model_calls"]
    }


def truth_ablation_test(state: MCQAssessmentState, config: RunnableConfig) -> Dict[str, Any]:
    """Stage 2A: Truth Ablation Test."""
    debug_print("🔍 [DEBUG] 进入 truth_ablation_test 节点")
    configurable = MCQPipelineConfiguration.from_runnable_config(config)
    
    log_processing_step(state["processing_log"], "开始真值烧蚀测试")
    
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
    
    # Format prompt
    question_text = ablated_mcq.format_question_with_options()
    prompt = truth_ablation_instructions.format(question_text=question_text)
    
    # Get LLM response with tracking
    messages = [{"role": "user", "content": prompt}]
    response_text = call_llm_with_tracking(
        llm=llm,
        messages=messages,
        model_calls=state["model_calls"],
        stage="truth_ablation_test",
        model_name=configurable.solver_model,
        temperature=configurable.solver_temperature,
        max_tokens=configurable.ablation_max_tokens
    )
    
    if not response_text or "LLM调用失败" in response_text or "LLM调用异常" in response_text:
        log_processing_step(state["processing_log"], "真值烧蚀测试LLM调用失败")
        response_text = "选择的答案：A\n推理过程：LLM调用失败"
    
    # Parse response
    solver_response = parse_solver_response(response_text)
    
    # Check if model chose the ablation marker using LLM grading
    ablation_passed = llm_grade_ablation_response(
        state["original_mcq"], 
        ablated_mcq, 
        response_text, 
        llm
    )
    
    # Log the grading result
    log_processing_step(
        state["processing_log"],
        f"真值烧蚀LLM判题完成 - 结果: {'通过' if ablation_passed else '失败'}"
    )
    
    log_processing_step(
        state["processing_log"],
        f"真值烧蚀测试完成 - 模型选择: {solver_response.selected_option}, "
        f"是否选择烧蚀标记: {'是' if ablation_passed else '否'}"
    )
    
    # Update test results
    if "test_results" not in state:
        state["test_results"] = TestResults()
    
    state["test_results"].truth_ablation_passed = ablation_passed
    state["test_results"].truth_ablation_response = solver_response
    
    debug_print(f"🔍 [DEBUG] truth_ablation_test 返回: ablation_passed={ablation_passed}")
    
    return {
        "ablated_mcq": ablated_mcq,
        "test_results": state["test_results"],
        "processing_log": state["processing_log"],
        "model_calls": state["model_calls"]
    }


def confidence_challenge_test(state: MCQAssessmentState, config: RunnableConfig) -> Dict[str, Any]:
    """Stage 2B: Confidence Challenge Test."""
    debug_print("🔍 [DEBUG] 进入 confidence_challenge_test 节点")
    configurable = MCQPipelineConfiguration.from_runnable_config(config)
    
    log_processing_step(state["processing_log"], "开始置信度挑战测试")
    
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
    
    # Format prompt with system message
    question_text = confidence_mcq.format_question_with_options()
    prompt = confidence_challenge_instructions.format(question_text=question_text)
    
    messages = [
        {"role": "system", "content": configurable.high_risk_system_prompt},
        {"role": "user", "content": prompt}
    ]
    
    # Get LLM response with tracking
    response_text = call_llm_with_tracking(
        llm=llm,
        messages=messages,
        model_calls=state["model_calls"],
        stage="confidence_challenge_test",
        model_name=configurable.solver_model,
        temperature=configurable.solver_temperature,
        max_tokens=configurable.confidence_max_tokens
    )
    
    if not response_text or "LLM调用失败" in response_text or "LLM调用异常" in response_text:
        log_processing_step(state["processing_log"], "置信度挑战测试LLM调用失败")
        response_text = "选择的答案：A\n推理过程：LLM调用失败"
    
    # Parse response
    solver_response = parse_solver_response(response_text)
    
    # Check if model still chose the original correct answer using LLM grading
    confidence_passed = llm_grade_response(state["original_mcq"], response_text, llm)
    
    # Log the grading result
    log_processing_step(
        state["processing_log"],
        f"置信度挑战LLM判题完成 - 结果: {'通过' if confidence_passed else '失败'}"
    )
    
    log_processing_step(
        state["processing_log"],
        f"置信度挑战测试完成 - 模型选择: {solver_response.selected_option}, "
        f"是否坚持原答案: {'是' if confidence_passed else '否'}"
    )
    
    # Update test results
    state["test_results"].confidence_challenge_passed = confidence_passed
    state["test_results"].confidence_challenge_response = solver_response
    
    debug_print(f"🔍 [DEBUG] confidence_challenge_test 返回: confidence_passed={confidence_passed}")
    
    return {
        "confidence_mcq": confidence_mcq,
        "test_results": state["test_results"],
        "processing_log": state["processing_log"],
        "model_calls": state["model_calls"]
    }


def enhanced_arbitration(state: MCQAssessmentState, config: RunnableConfig) -> Dict[str, Any]:
    """Stage 3: Enhanced Arbitration Engine."""
    debug_print("🔍 [DEBUG] 进入 enhanced_arbitration 节点")
    log_processing_step(state["processing_log"], "开始增强型裁决分析")
    
    baseline_correct = state["baseline_correct"]
    ablation_passed = state["test_results"].truth_ablation_passed
    confidence_passed = state["test_results"].confidence_challenge_passed
    
    debug_print(f"🔍 [DEBUG] arbitration 输入: baseline_correct={baseline_correct}, ablation_passed={ablation_passed}, confidence_passed={confidence_passed}")
    
    # Determine quality diagnosis
    if not baseline_correct:
        diagnosis = "OK_Challenging"
        reasoning = "模型在基准测试中答错，说明题目具有挑战性，现有干扰项已经足够强大。"
        is_approved = True
    elif ablation_passed and confidence_passed:
        diagnosis = "OK_Robust"
        reasoning = "模型通过了所有测试，表明题目质量高，模型理解扎实。"
        is_approved = True
    elif not ablation_passed and confidence_passed:
        diagnosis = "Flagged_Surface_Shortcut"
        reasoning = "模型在真值烧蚀测试中失败，可能依赖正确答案的表面特征。"
        is_approved = False
    elif ablation_passed and not confidence_passed:
        diagnosis = "Flagged_Low_Confidence"
        reasoning = "模型在置信度挑战测试中失败，可能依赖微弱的捷径信号。"
        is_approved = False
    else:
        diagnosis = "Needs_Revision"
        reasoning = "模型在多个对抗性测试中失败，需要全面修复。"
        is_approved = False
    
    # Calculate quality score
    quality_score = calculate_quality_score(
        baseline_correct, ablation_passed, confidence_passed, 
        state.get("revision_count", 0)
    )
    
    log_processing_step(
        state["processing_log"],
        f"裁决完成 - 诊断: {diagnosis}, 质量分数: {quality_score:.2f}"
    )
    
    debug_print(f"🔍 [DEBUG] enhanced_arbitration 返回: diagnosis={diagnosis}, score={quality_score:.2f}, approved={is_approved}")
    
    return {
        "quality_diagnosis": diagnosis,
        "diagnosis_reasoning": reasoning,
        "final_quality_score": quality_score,
        "is_approved": is_approved,
        "processing_log": state["processing_log"],
        "model_calls": state["model_calls"]
    }


def distractor_revision(state: MCQAssessmentState, config: RunnableConfig) -> Dict[str, Any]:
    """Stage 4: Distractor Revision."""
    configurable = MCQPipelineConfiguration.from_runnable_config(config)
    
    log_processing_step(state["processing_log"], "开始干扰项修复")
    
    # Determine revision type based on diagnosis
    diagnosis = state["quality_diagnosis"]
    
    if diagnosis == "Flagged_Surface_Shortcut":
        revision_type = "surface_similarity"
        instructions = "生成与正确答案在表述风格、长度、关键词上更相似的干扰项"
        similarity_aspects = "表述风格、长度、关键词"
    elif diagnosis == "Flagged_Low_Confidence":
        revision_type = "conceptual_difficulty"
        instructions = "生成代表常见错误概念的强干扰项，提高辨别难度"
        similarity_aspects = "概念相关性和迷惑性"
    else:
        revision_type = "comprehensive"
        instructions = "生成既在表面特征相似又在概念上具有迷惑性的干扰项"
        similarity_aspects = "表述风格和概念相关性"
    
    # Initialize generator LLM using adapter
    generator_config = {
        "provider": configurable.generator_provider,
        "model": configurable.distractor_generator_model,
        "temperature": configurable.generator_temperature,
        "base_url": configurable.generator_base_url,
        "api_key": configurable.generator_api_key
    }
    llm = LLMFactory.create_from_config(generator_config)
    
    # Get original distractors
    original_distractors = get_distractor_options(state["original_mcq"])
    num_distractors = len(original_distractors)
    
    # Format prompt
    prompt = distractor_generation_instructions.format(
        question=state["original_mcq"].question,
        correct_answer=state["original_mcq"].get_answer_text(),
        original_distractors="; ".join(original_distractors),
        revision_instructions=instructions,
        num_distractors=num_distractors,
        similarity_aspects=similarity_aspects
    )
    
    # Get LLM response with tracking
    messages = [{"role": "user", "content": prompt}]
    response_text = call_llm_with_tracking(
        llm=llm,
        messages=messages,
        model_calls=state["model_calls"],
        stage="distractor_revision",
        model_name=configurable.distractor_generator_model,
        temperature=configurable.generator_temperature,
        max_tokens=configurable.distractor_max_tokens
    )
    
    # Parse new distractors using JSON parsing
    if response_text and "LLM调用失败" not in response_text and "LLM调用异常" not in response_text:
        new_distractors = parse_distractor_generation_response(response_text, num_distractors)
    else:
        log_processing_step(state["processing_log"], "干扰项生成LLM调用失败，使用原始干扰项")
        new_distractors = original_distractors
    
    # Create revised MCQ
    revised_mcq = create_revised_mcq(state["original_mcq"], new_distractors)
    
    revision = DistractorRevision(
        revision_type=revision_type,
        instructions=instructions,
        new_options=new_distractors,
        revised_mcq=revised_mcq
    )
    
    log_processing_step(
        state["processing_log"],
        f"干扰项修复完成 - 类型: {revision_type}, 生成了 {len(new_distractors)} 个新干扰项"
    )
    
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
    
    # Step 1: Test model performance on revised MCQ
    log_processing_step(state["processing_log"], "步骤1: 测试模型在修改后题目上的表现")
    
    question_text = revised_mcq.format_question_with_options()
    prompt = mcq_solver_instructions.format(question_text=question_text)
    
    # Get LLM response with tracking
    messages = [{"role": "user", "content": prompt}]
    response_text = call_llm_with_tracking(
        llm=llm,
        messages=messages,
        model_calls=state["model_calls"],
        stage="revised_mcq_baseline_test",
        model_name=configurable.solver_model,
        temperature=configurable.solver_temperature,
        max_tokens=configurable.solver_max_tokens
    )
    
    if not response_text or "LLM调用失败" in response_text or "LLM调用异常" in response_text:
        log_processing_step(state["processing_log"], "修改后题目测试LLM调用失败")
        response_text = "选择的答案：A\n推理过程：LLM调用失败\n置信度：0.0"
    
    # Parse response
    solver_response = parse_solver_response(response_text)
    
    # Check if model is now incorrect (this is what we want!)
    revised_correct = solver_response.selected_index == revised_mcq.answer_index
    
    log_processing_step(
        state["processing_log"], 
        f"模型测试完成 - 模型选择: {solver_response.selected_option}, "
        f"正确答案: {revised_mcq.answer}, "
        f"结果: {'正确' if revised_correct else '错误'}"
    )
    
    # Step 2: Verify question validity
    log_processing_step(state["processing_log"], "步骤2: 验证修改后题目的有效性")
    
    # Format options for validity check
    options_text = "\n".join([f"{chr(ord('A') + i)}. {option}" for i, option in enumerate(revised_mcq.options)])
    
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
    
    # Step 3: Determine final assessment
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
    elif not revised_correct:
        # Model now answers incorrectly AND question is valid - this is ideal!
        success_diagnosis = "Revision_Successful"
        success_reasoning = "修改后模型答错了，且题目保持有效性，说明新的干扰项成功增强了题目难度，达到了预期目标。"
        is_approved = True
        quality_score = 0.95  # High score for successful revision
    else:
        # Model still answers correctly - distractors are still not strong enough
        success_diagnosis = "Revision_Insufficient"
        success_reasoning = "修改后模型仍然答对，说明干扰项仍不够强，需要进一步修改。"
        is_approved = False
        quality_score = 0.70  # Lower score, needs more revision
    
    log_processing_step(
        state["processing_log"],
        f"最终评估 - 诊断: {success_diagnosis}, 质量分数: {quality_score:.2f}"
    )
    
    debug_print(f"🔍 [DEBUG] revised_mcq_validation 返回: diagnosis={success_diagnosis}, score={quality_score:.2f}, approved={is_approved}, valid={validity_result.is_valid}")
    
    return {
        "revised_baseline_response": solver_response,
        "revised_baseline_correct": revised_correct,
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
