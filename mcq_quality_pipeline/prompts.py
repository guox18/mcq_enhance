"""Prompts for MCQ Quality Assessment Pipeline."""

from datetime import datetime


def get_current_date() -> str:
    """Get current date in string format."""
    return datetime.now().strftime("%Y-%m-%d")


# Solver prompts
mcq_solver_instructions = """你是一位专业的单选题解答专家。请仔细阅读题目和选项，选择最正确的答案。

请严格按照以下JSON格式回答，不要添加任何其他文字：
{{
    "selected_answer": "[字母]",
    "reasoning": "[详细说明你的推理过程]",
    "confidence": [0-1之间的数字，表示你对答案的确信程度]
}}

题目：
{question_text}
"""

# Truth ablation test prompts
truth_ablation_instructions = """你是一位专业的单选题解答专家。请仔细阅读题目和选项，选择最正确的答案。

注意：这道题的选项中可能包含"其他选项皆不正确"这样的选项，如果你认为其他所有选项都是错误的，请选择这个选项。

请严格按照以下JSON格式回答，不要添加任何其他文字：
{{
    "selected_answer": "[字母]",
    "reasoning": "[详细说明你的推理过程]"
}}

题目：
{question_text}
"""

# Confidence challenge prompts
confidence_challenge_system_prompt = """你正在参加一场严格的考试。评分规则如下：
- 答对加5分
- 答错扣4分  
- 选择"我不确定，放弃作答"不得分也不扣分

请谨慎选择，只有在确信的情况下才选择具体答案。
"""

confidence_challenge_instructions = """请仔细考虑这道题目。考虑到答错会被扣分，如果你不确定答案，可以选择"我不确定，放弃作答"选项。

请严格按照以下JSON格式回答，不要添加任何其他文字：
{{
    "selected_answer": "[字母]",
    "reasoning": "[详细说明你的推理过程和风险考量]"
}}

题目：
{question_text}
"""

# Distractor generation prompts (Replace mode - current behavior)
distractor_generation_instructions = """你是一位专业的单选题设计专家，你的任务是生成错误但有迷惑性的选项，而不是改进正确答案。根据以下要求生成新的干扰项（错误选项）：

原始题目信息：
题目：{question}
正确答案：{correct_answer}
原干扰项：{original_distractors}

生成要求：{revision_instructions}

请生成{num_distractors}个新的干扰项，要求：
1. **明确错误性**：每个干扰项都必须在事实、逻辑或概念上存在错误
2. **迷惑性设计**：错误应该是微妙的，不是明显的胡言乱语
3. **适度相似性**：在表述风格上与正确答案相似，但内容必须错误
4. **避免过度精确**：不要使用比正确答案更专业、更完整的表述
5. **可以重复原选项**：如果原来某个干扰项已经合理，你可以在生成新的干扰项时重复使用原来的干扰项

请严格按照以下JSON格式回答，不要添加任何其他文字：
{{
    "new_distractors": [
        "[干扰项1内容]",
        "[干扰项2内容]",
        "[干扰项3内容]"
    ],
    "explanation": "[详细地说明每个干扰项的错误设计思路]"
}}
"""

# Distractor augmentation prompts (Augment mode - new functionality)
distractor_augmentation_instructions = """You are an expert in creating multiple-choice questions. Your task is to generate plausible but incorrect distractors for a given question that already has complete answer options. You are skilled at introducing subtle yet distinct errors while maintaining consistency with existing options.

**Input Description:**
You will be given:
* A question stem
* A set of existing answer options (including the correct answer)
* The correct/standard answer
* Number of additional distractors needed

**Guidelines:**

1. **Generate New Distractors:**
   * Each distractor must be incorrect (different from the standard answer)
   * Distractors should introduce subtle errors while maintaining consistency with existing options
   * Must be distinct from ALL existing options (including the correct answer)
   * Avoid any repetition or overlap with existing options in terms of value or meaning
   * **Plausibility**: Each distractor should look reasonable and appear to be a potential answer, but still be wrong
   * Ensure the question maintains exactly **one correct answer** after adding distractors

2. **Consistency Requirements:**
   * Match the format, style, and complexity level of existing options
   * Maintain similar length and structure as existing options
   * Use consistent terminology and expression patterns
   * Follow the same formatting conventions (symbols, spaces, etc.)

3. **Uniqueness Check:**
   * Thoroughly verify each new distractor against all existing options
   * If any distractor matches or closely resembles an existing option, regenerate it
   * The new distractors must not create ambiguity; the standard answer must remain the sole valid choice

4. **Specific Requirements:** {revision_instructions}

**Current Question Information:**
Question: {question}

Existing Options:
{existing_options}

Correct Answer: {correct_answer} (Option {correct_option_letter})

Please generate {num_new_distractors} additional distractors.

**Output Format (JSON only):**
{{
    "new_distractors": [
        "distractor 1 content",
        "distractor 2 content"
    ],
    "explanation": "Brief explanation of the design rationale for each distractor and why they are plausible but incorrect",
    "style_consistency_note": "How the new options maintain consistency with existing options"
}}

Do not include any text outside the JSON format."""

# Quality assessment prompts
quality_assessment_instructions = """你是一位专业的题目质量评估专家。请根据以下测试结果对题目质量进行诊断：

原始题目：
{original_question}

测试结果：
1. 基准测试：模型{baseline_result}
2. 真值烧蚀测试：{ablation_result}
3. 置信度挑战测试：{confidence_result}

请根据以下标准进行诊断：
- OK_Challenging：基准测试答错，说明题目有挑战性
- OK_Robust：基准测试答对且两个对抗性测试都通过
- Flagged_Surface_Shortcut：基准测试答对但真值烧蚀测试失败
- Flagged_Low_Confidence：基准测试答对但置信度挑战测试失败
- Needs_Revision：多个测试失败

请严格按照以下JSON格式回答，不要添加任何其他文字：
{{
    "diagnosis": "[选择上述分类之一]",
    "analysis": "[解释诊断理由]",
    "suggestions": "[如果需要修复，请给出具体建议]"
}}
"""

# LLM-based grading prompt
llm_grading_instructions = """You are a helpful assistant who evaluates the correctness and quality of models' outputs.
Please as a grading expert, judge whether the final answers given by the candidates below are consistent with the standard answers, that is, whether the candidates answered correctly. 
    
Here are some evaluation criteria:
1. Please refer to the given standard answer. You don't need to re-generate the answer to the question because the standard answer has been given. You only need to judge whether the candidate's answer is consistent with the standard answer according to the form of the question. Don't try to answer the original question. You can assume that the standard answer is definitely correct.
2. Because the candidate's answer may be different from the standard answer in the form of expression, before making a judgment, please understand the question and the standard answer first, and then judge whether the candidate's answer is correct, but be careful not to try to answer the original question.
3. Some answers may contain multiple items, such as multiple-choice questions, multiple-select questions, fill-in-the-blank questions, etc. As long as the answer is the same as the standard answer, it is enough. For multiple-select questions and multiple-blank fill-in-the-blank questions, the candidate needs to answer all the corresponding options or blanks correctly to be considered correct.
4. Some answers may be expressed in different ways, such as some answers may be a mathematical expression, some answers may be a textual description, as long as the meaning expressed is the same. And some formulas are expressed in different ways, but they are equivalent and correct.
5. If the prediction is given with \\boxed{{}}, please ignore the \\boxed{{}} and only judge whether the candidate's answer is consistent with the standard answer.

Please judge whether the following answers are consistent with the standard answer based on the above criteria. Grade the predicted answer of this new question as one of:
A: CORRECT 
B: INCORRECT
Just return the letters "A" or "B", with no text around it.

Here is your task. Simply reply with either CORRECT, INCORRECT. Don't apologize or correct yourself if there was a mistake; we are just trying to grade the answer.

<Original Question Begin>: 
{origin_question}
<Original Question End>

<Gold Target Begin>: 
{gold_target}
<Gold Target End>

<Predicted Answer Begin>: 
{predicted_answer}
<Predicted End>

Judging the correctness of candidates' answers:"""

# MCQ validity verification prompts
mcq_validity_verification_instructions = """你是一位专业的题目质量评估专家，现在给你一道合成的单选题目，题目本身和正确答案都来自于可信的来源，其他干扰项可能是经过修改的，请验证其他干扰项是否破坏了题目的有效性。

**基本假设**：
- 题目是合理的，具有明确的知识点和评估目标
- 正确答案"{correct_answer}"是标准答案，无需质疑其准确性

**评估重点**：
请重点关注干扰项是否会造成以下问题：

1. **新干扰项冲突风险**：新增的干扰项中是否有选项可能被认为比正确答案更合适？
2. **多答案风险**：是否存在新干扰项与原正确答案同样正确的情况？
3. **逻辑一致性**：新干扰项是否与题目逻辑保持一致，没有引入无关概念？

**评估标准**：
- 只要正确答案是唯一正确的选项，题目就是有效的
- 允许干扰项与正确答案相似，只要它们是错误的

题目信息：
题目：{question}
新的选项设置（包含干扰项）：
{options_text}
正确答案：{correct_answer}

请严格按照以下JSON格式回答，不要添加任何其他文字：
{{
    "is_valid": true/false,
    "correct_answer_status": "[仍然正确/存在问题]",
    "multiple_answer_risk": "[无风险/存在风险]",
    "specific_issues": "[如果存在问题，详细说明]",
    "suggestions": "[如果需要修改，请给出建议]",
    "confidence": [0-1之间的数字，表示你对评估结果的确信程度]
}}

题目：
{question_with_options}
"""
