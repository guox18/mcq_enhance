"""Main graph implementation for MCQ Quality Assessment Pipeline."""

import os
from typing import Literal

# 检查是否启用debug模式
DEBUG_MODE = os.getenv('MCQ_DEBUG', '').lower() in ('true', '1', 'yes', 'on')

def debug_print(message: str):
    """根据环境变量决定是否打印debug信息"""
    if DEBUG_MODE:
        print(message)

from langgraph.graph import StateGraph, START, END
from langgraph.types import Send  # Send is in langgraph.graph, not langraph.types
from langchain_core.runnables import RunnableConfig


from .state import MCQAssessmentState
from .configuration import MCQPipelineConfiguration
from .nodes import (
    baseline_assessment,
    truth_ablation_test,
    confidence_challenge_test,
    enhanced_arbitration,
    distractor_revision,
    revised_mcq_validation,
    finalize_assessment
)


def should_continue_to_adversarial_tests(state: MCQAssessmentState) -> Literal["adversarial_tests", "approved"]:
    """Routing function after baseline assessment - based on pass rate."""
    # Use pass rate instead of single test result
    baseline_results = state["test_results"].baseline_pass_rate
    baseline_pass_rate = baseline_results.pass_rate if baseline_results else 0.0
    
    # Get threshold from state (stored during assessment)
    adversarial_threshold = state.get("adversarial_test_threshold", 0.5)
    
    debug_print(f"🔍 [DEBUG] should_continue_to_adversarial_tests: baseline_pass_rate={baseline_pass_rate:.1%}, threshold={adversarial_threshold:.1%}")
    
    # If pass rate is high (> threshold), need adversarial testing to check for shortcuts
    if baseline_pass_rate > adversarial_threshold:
        # High pass rate - need adversarial testing
        debug_print("🔍 [DEBUG] 路由到 adversarial_tests (truth_ablation)")
        return "adversarial_tests"
    else:
        # Low pass rate - challenging question, approved directly
        debug_print("🔍 [DEBUG] 路由到 approved (finalize)")
        return "approved"


def route_after_adversarial_tests(state: MCQAssessmentState) -> Literal["arbitration"]:
    """Route to arbitration after adversarial tests."""
    return "arbitration"


def should_revise_distractors(state: MCQAssessmentState) -> Literal["revision", "approved"]:
    """Routing function after arbitration."""
    is_approved = state["is_approved"]
    revision_count = state.get("revision_count", 0)
    debug_print(f"🔍 [DEBUG] should_revise_distractors: is_approved={is_approved}, revision_count={revision_count}")
    
    if is_approved:
        debug_print("🔍 [DEBUG] 路由到 approved (finalize)")
        return "approved"
    else:
        # Check if we've exceeded max revision cycles
        max_cycles = 3  # Could be configurable
        if revision_count >= max_cycles:
            debug_print("🔍 [DEBUG] 达到最大修订次数，路由到 approved (finalize)")
            return "approved"  # Stop revising after max cycles
        else:
            debug_print("🔍 [DEBUG] 路由到 revision")
            return "revision"


def should_validate_revision(state: MCQAssessmentState) -> Literal["validation", "approved"]:
    """Routing function after distractor revision."""
    # After revision, validate the revised MCQ directly
    if state.get("revised_mcq") is not None:
        debug_print("🔍 [DEBUG] 路由到 validation (revised_mcq_validation)")
        return "validation"
    else:
        debug_print("🔍 [DEBUG] 没有修改的MCQ，路由到 approved (finalize)")
        return "approved"


def should_continue_revision(state: MCQAssessmentState) -> Literal["revision", "approved"]:
    """Routing function after validation of revised MCQ."""
    is_approved = state.get("is_approved", False)
    revision_count = state.get("revision_count", 0)
    
    debug_print(f"🔍 [DEBUG] should_continue_revision: is_approved={is_approved}, revision_count={revision_count}")
    
    if is_approved:
        # Validation successful - model now answers incorrectly
        debug_print("🔍 [DEBUG] 验证成功，路由到 approved (finalize)")
        return "approved"
    else:
        # Still need more revision
        max_cycles = 3  # Could be configurable
        if revision_count >= max_cycles:
            debug_print("🔍 [DEBUG] 达到最大修订次数，路由到 approved (finalize)")
            return "approved"  # Stop revising after max cycles
        else:
            debug_print("🔍 [DEBUG] 需要继续修订，路由到 revision")
            return "revision"


def parallel_adversarial_tests(state: MCQAssessmentState):
    """Run adversarial tests in parallel."""
    return [
        Send("truth_ablation", state),
        Send("confidence_challenge", state)
    ]


# Create the graph
builder = StateGraph(MCQAssessmentState, config_schema=MCQPipelineConfiguration)

# Add nodes
builder.add_node("baseline_assessment", baseline_assessment)
builder.add_node("truth_ablation", truth_ablation_test)
builder.add_node("confidence_challenge", confidence_challenge_test)
builder.add_node("arbitration", enhanced_arbitration)
builder.add_node("revision", distractor_revision)
builder.add_node("validation", revised_mcq_validation)
builder.add_node("finalize", finalize_assessment)

# Set entry point
builder.add_edge(START, "baseline_assessment")

# Add conditional edges
builder.add_conditional_edges(
    "baseline_assessment",
    should_continue_to_adversarial_tests,
    {
        "adversarial_tests": "truth_ablation",  # Start with truth ablation
        "approved": "finalize"
    }
)

# Connect truth ablation to confidence challenge
builder.add_edge("truth_ablation", "confidence_challenge")

# After both adversarial tests, go to arbitration
builder.add_edge("confidence_challenge", "arbitration")

# After arbitration, decide whether to revise
builder.add_conditional_edges(
    "arbitration",
    should_revise_distractors,
    {
        "revision": "revision",
        "approved": "finalize"
    }
)

# After revision, validate the revised MCQ
builder.add_conditional_edges(
    "revision",
    should_validate_revision,
    {
        "validation": "validation",
        "approved": "finalize"
    }
)

# After validation, decide whether to continue revision or approve
builder.add_conditional_edges(
    "validation",
    should_continue_revision,
    {
        "revision": "revision",
        "approved": "finalize"
    }
)

# Final node connects to END
builder.add_edge("finalize", END)

# Compile the graph
mcq_quality_graph = builder.compile(name="mcq-quality-assessment")


def create_initial_state(mcq_data) -> MCQAssessmentState:
    """Create initial state for MCQ assessment."""
    from .state import TestResults
    
    return MCQAssessmentState(
        original_mcq=mcq_data,
        baseline_response=None,
        baseline_correct=None,
        test_results=TestResults(),
        ablated_mcq=None,
        confidence_mcq=None,
        quality_diagnosis=None,
        diagnosis_reasoning="",
        distractor_revision=None,
        revised_mcq=None,
        revised_baseline_response=None,
        revised_baseline_correct=None,
        validity_verification_result=None,
        final_quality_score=None,
        is_approved=False,
        revision_count=0,
        processing_log=[],
        model_calls=[]
    )


def run_mcq_assessment(mcq_data, config: dict = None) -> MCQAssessmentState:
    """Run complete MCQ quality assessment pipeline."""
    
    # Create initial state
    initial_state = create_initial_state(mcq_data)
    
    # Set up configuration
    if config is None:
        config = {}
    
    runnable_config = RunnableConfig(configurable=config)
    
    # Run the graph
    final_state = mcq_quality_graph.invoke(initial_state, config=runnable_config)
    
    return final_state
