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

# Distractor generation prompts
distractor_generation_instructions = """你是一位专业的单选题设计专家。根据以下要求生成新的干扰项（错误选项）：

原始题目信息：
题目：{question}
正确答案：{correct_answer}
原干扰项：{original_distractors}

生成要求：{revision_instructions}

请生成{num_distractors}个新的干扰项，要求：
1. 语法正确，表述清晰
2. 看起来合理但实际错误
3. 与正确答案在{similarity_aspects}方面相似
4. 不要直接复制原有选项

请严格按照以下JSON格式回答，不要添加任何其他文字：
{{
    "new_distractors": [
        "[干扰项1内容]",
        "[干扰项2内容]",
        "[干扰项3内容]"
    ],
    "explanation": "[生成这些干扰项的说明]"
}}
"""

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
mcq_validity_verification_instructions = """你是一位专业的题目质量评估专家。请验证以下修改后的单选题是否仍然是一道有效的题目。

题目信息：
题目：{question}
选项：
{options_text}
原定正确答案：{correct_answer}

请从以下角度进行评估：

1. **正确答案唯一性**：原定的正确答案是否仍然是唯一正确的选项？
2. **干扰项有效性**：所有干扰项是否都是明确错误的选项？
3. **题目完整性**：题目和选项是否语义清晰、逻辑完整？
4. **多答案风险**：是否存在多个选项都可能被认为是正确的？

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
