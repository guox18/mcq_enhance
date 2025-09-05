"""State definitions for MCQ Quality Assessment Pipeline."""

from typing import List, Dict, Any, Optional, Literal
from typing_extensions import TypedDict
from pydantic import BaseModel, Field
from datetime import datetime


class MCQData(BaseModel):
    """Structure for MCQ question data."""
    question_id: int
    question: str
    options: List[str]
    answer: str  # Letter (A, B, C, etc.)
    answer_index: int
    category: str
    src: str
    cot_content: str = ""
    prompt: List[Dict[str, str]] = Field(default_factory=list)
    
    def get_answer_text(self) -> str:
        """Get the text of the correct answer option."""
        return self.options[self.answer_index]
    
    def format_question_with_options(self) -> str:
        """Format question with lettered options."""
        formatted = f"{self.question}\n"
        for i, option in enumerate(self.options):
            letter = chr(ord('A') + i)
            formatted += f"{letter}. {option}\n"
        return formatted.strip()


class SolverResponse(BaseModel):
    """Response from solver LLM."""
    selected_option: str  # Letter (A, B, C, etc.)
    selected_index: int
    reasoning: str = ""
    confidence: float = 0.0


class PassRateResults(BaseModel):
    """Results from multiple test iterations to calculate pass rates."""
    correct_count: int = 0
    total_count: int = 0
    pass_rate: float = 0.0
    responses: List[SolverResponse] = Field(default_factory=list)


class TestResults(BaseModel):
    """Results from adversarial probing tests."""
    # Legacy single-test results (for backward compatibility)
    truth_ablation_passed: Optional[bool] = None
    truth_ablation_response: Optional[SolverResponse] = None
    confidence_challenge_passed: Optional[bool] = None
    confidence_challenge_response: Optional[SolverResponse] = None
    
    # New pass rate based results
    baseline_pass_rate: Optional[PassRateResults] = None
    truth_ablation_pass_rate: Optional[PassRateResults] = None
    confidence_challenge_pass_rate: Optional[PassRateResults] = None
    
    # Pass rate analysis
    ablation_pass_rate_drop: Optional[float] = None  # Baseline - Ablation
    confidence_pass_rate_drop: Optional[float] = None  # Baseline - Confidence


QualityDiagnosis = Literal[
    "OK_Challenging",  # Model got it wrong - challenging question
    "OK_Robust",       # Passed all tests - high quality
    "Flagged_Surface_Shortcut",    # Failed truth ablation
    "Flagged_Low_Confidence",      # Failed confidence challenge
    "Needs_Revision",   # Failed multiple tests
    "Revision_Successful",  # Model now answers incorrectly after revision + question is valid
    "Revision_Insufficient",  # Model still answers correctly after revision
    "Revision_Invalid",  # Revised question is invalid/broken
    "Revision_Risky"   # Revised question has multiple answer risk
]


class DistractorRevision(BaseModel):
    """Instructions and results for distractor revision."""
    revision_type: Literal["surface_similarity", "conceptual_difficulty", "comprehensive"]
    revision_mode: Literal["replace", "augment"] = "replace"  # New field to track revision mode
    instructions: str
    new_options: Optional[List[str]] = None
    revised_mcq: Optional[MCQData] = None
    original_option_count: Optional[int] = None  # Track original number of options
    target_option_count: Optional[int] = None    # Track target number of options


class ValidityVerificationResult(BaseModel):
    """Result from MCQ validity verification."""
    is_valid: bool
    correct_answer_status: str  # "仍然正确" or "存在问题"
    multiple_answer_risk: str   # "无风险" or "存在风险"
    specific_issues: str = ""
    suggestions: str = ""
    confidence: float = 0.0


class ModelCall(BaseModel):
    """详细的模型调用记录"""
    timestamp: str = Field(default_factory=lambda: datetime.now().isoformat())
    stage: str  # 'baseline', 'truth_ablation', 'confidence_challenge', 'distractor_revision', etc.
    model_name: str
    temperature: float
    prompt: str
    raw_response: str
    parsed_response: Optional[Dict[str, Any]] = None
    success: bool = True
    error_message: Optional[str] = None
    processing_time_ms: Optional[float] = None


class MCQAssessmentState(TypedDict):
    """Main state for MCQ quality assessment pipeline."""
    
    # Input data
    original_mcq: MCQData
    
    # Stage 1: Baseline Assessment
    baseline_response: Optional[SolverResponse]
    baseline_correct: Optional[bool]
    
    # Stage 2: Adversarial Probing
    test_results: TestResults
    ablated_mcq: Optional[MCQData]  # MCQ with correct answer ablated
    confidence_mcq: Optional[MCQData]  # MCQ with "uncertain" option
    
    # Stage 3: Enhanced Arbitration
    quality_diagnosis: Optional[QualityDiagnosis]
    diagnosis_reasoning: str
    
    # Stage 4: Distractor Revision (if needed)
    distractor_revision: Optional[DistractorRevision]
    revised_mcq: Optional[MCQData]
    
    # Stage 5: Revised MCQ Validation
    revised_baseline_response: Optional[SolverResponse]
    revised_baseline_correct: Optional[bool]
    validity_verification_result: Optional[ValidityVerificationResult]
    
    # Final results
    final_quality_score: Optional[float]
    is_approved: bool
    revision_count: int
    processing_log: List[str]
    
    # Detailed tracking
    model_calls: List[ModelCall]  # 所有模型调用的详细记录


class ConfidenceChallengeState(TypedDict):
    """Specific state for confidence challenge test."""
    mcq_with_uncertain_option: MCQData
    high_risk_prompt: str
    solver_response: SolverResponse


class TruthAblationState(TypedDict):
    """Specific state for truth ablation test."""
    ablated_mcq: MCQData
    ablation_marker: str
    solver_response: SolverResponse
