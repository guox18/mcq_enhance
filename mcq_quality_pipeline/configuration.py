"""Configuration for MCQ Quality Assessment Pipeline."""

from typing import Optional, Literal
from pydantic import BaseModel, Field

try:
    from langchain_core.runnables import RunnableConfig
except ImportError:
    print("Warning: LangChain dependencies not found.")
    class RunnableConfig:
        def __init__(self, *args, **kwargs): pass
        def get(self, key, default=None): return default


class MCQPipelineConfiguration(BaseModel):
    """Configuration for MCQ quality assessment pipeline."""
    
    # Solver API settings
    solver_provider: str = Field(default="custom", description="API provider for solver: openai, gemini, or custom")
    solver_model: str = Field(default="qwen", description="Model for solving MCQs")
    solver_temperature: float = Field(default=0.1, description="Temperature for solver model")
    solver_base_url: str = Field(default="http://10.130.129.48:8000/v1", description="Base URL for solver API")
    solver_api_key: str = Field(default="custom-key", description="API key for solver API")
    
    # Generator API settings
    generator_provider: str = Field(default="custom", description="API provider for generator: openai, gemini, or custom")
    distractor_generator_model: str = Field(default="qwen", description="Model for generating distractors")
    generator_temperature: float = Field(default=0.7, description="Temperature for distractor generator")
    generator_base_url: str = Field(default="http://10.130.129.48:8000/v1", description="Base URL for generator API")
    generator_api_key: str = Field(default="custom-key", description="API key for generator API")
    
    # Quality thresholds
    min_confidence_threshold: float = Field(default=0.7, description="Minimum confidence for robust classification")
    max_revision_cycles: int = Field(default=3, description="Maximum number of revision cycles")
    
    # Test settings
    ablation_marker: str = Field(default="其他选项皆不正确", description="Text to replace correct answer in ablation test")
    uncertain_option: str = Field(default="我不确定，放弃作答", description="Uncertain option for confidence challenge")
    
    # Revision settings
    revision_mode: Literal["replace", "augment"] = Field(default="replace", description="Distractor revision mode: replace existing or augment with new options")
    target_option_count: Optional[int] = Field(default=None, description="Target number of options for augment mode (e.g., 4->6 options)")
    shuffle_options_after_revision: bool = Field(default=True, description="Whether to shuffle option order after revision to avoid position bias")
    
    # Pass rate based testing settings
    test_iterations: int = Field(default=5, description="Number of iterations for each test to calculate pass rate")
    min_pass_rate_drop: float = Field(default=0.3, description="Minimum pass rate drop to consider a test failed (0.3 = 30% drop)")
    high_pass_rate_threshold: float = Field(default=0.3, description="Pass rate threshold to consider a question potentially risky")
    adversarial_test_threshold: float = Field(default=0.5, description="Pass rate threshold to trigger adversarial testing (0.5 = 50%)")
    
    # Prompt settings
    high_risk_system_prompt: str = Field(
        default="你正在参加一场严格的考试。答对加5分，答错扣4分，选择'不确定'不得分也不扣分。请谨慎选择。",
        description="System prompt for confidence challenge test"
    )
    
    # Token limits for different stages
    solver_max_tokens: int = Field(default=8192, description="Max tokens for solver responses")
    ablation_max_tokens: int = Field(default=8192, description="Max tokens for ablation test responses")
    confidence_max_tokens: int = Field(default=8192, description="Max tokens for confidence challenge responses")
    distractor_max_tokens: int = Field(default=8192, description="Max tokens for distractor generation")
    validity_max_tokens: int = Field(default=8192, description="Max tokens for validity verification")
    
    @classmethod
    def from_runnable_config(cls, config: RunnableConfig) -> "MCQPipelineConfiguration":
        """Create configuration from RunnableConfig."""
        # Handle different RunnableConfig structures
        if hasattr(config, 'configurable') and config.configurable:
            configurable = config.configurable
        elif hasattr(config, 'get'):
            configurable = config.get("configurable", {})
        else:
            # Fallback: treat config as dict
            configurable = config if isinstance(config, dict) else {}
        
        return cls(**configurable)
