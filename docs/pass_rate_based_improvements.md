# 基于通过率的MCQ质量评估改进

## 🎯 改进概述

基于您的建议，我们将MCQ质量评估管线从**单次测试**改进为**基于通过率的多次测试**，显著提高了风险检测的可靠性和准确性。

## 💡 核心改进理念

### 原有逻辑的局限性
- **随机性问题**：单次测试结果具有较大随机性
- **稳定性不足**：偶然的答对/答错可能导致误判
- **精度有限**：无法量化shortcut的严重程度

### 新逻辑的优势
- **统计稳定性**：多次测试降低随机性影响
- **量化分析**：通过率变化幅度反映shortcut程度
- **精确控制**：可配置的阈值参数适应不同场景

## 🔧 技术实现详情

### 1. 配置系统扩展

新增三个关键参数：

```python
# 测试迭代次数（默认5次）
test_iterations: int = 5

# 通过率下降阈值（默认30%）
min_pass_rate_drop: float = 0.3

# 高通过率阈值（默认70%）
high_pass_rate_threshold: float = 0.7
```

### 2. 状态结构增强

```python
class PassRateResults(BaseModel):
    correct_count: int = 0
    total_count: int = 0
    pass_rate: float = 0.0
    responses: List[SolverResponse] = []

class TestResults(BaseModel):
    # 新增通过率结果
    baseline_pass_rate: Optional[PassRateResults] = None
    truth_ablation_pass_rate: Optional[PassRateResults] = None
    confidence_challenge_pass_rate: Optional[PassRateResults] = None
    
    # 通过率分析
    ablation_pass_rate_drop: Optional[float] = None
    confidence_pass_rate_drop: Optional[float] = None
```

### 3. 多次测试核心逻辑

```python
def run_multiple_tests(mcq, llm, prompt_template, test_iterations, ...):
    """执行多次测试并计算通过率"""
    correct_count = 0
    responses = []
    
    for i in range(test_iterations):
        # 执行单次测试
        response = call_llm_with_tracking(...)
        is_correct = grading_func(response)
        
        if is_correct:
            correct_count += 1
        responses.append(response)
    
    pass_rate = correct_count / test_iterations
    return PassRateResults(...)
```

### 4. 基于通过率的风险分类

| 基准通过率 | 烧蚀降幅 | 置信度降幅 | 风险分类 | 解释 |
|-----------|---------|-----------|---------|------|
| < 70% | - | - | **OK_Challenging** | 自然挑战性 |
| ≥ 70% | < 30% | < 30% | **OK_Robust** | 高质量稳健 |
| ≥ 70% | ≥ 30% | < 30% | **Flagged_Surface_Shortcut** | 表面特征依赖 |
| ≥ 70% | < 30% | ≥ 30% | **Flagged_Low_Confidence** | 微弱信号依赖 |
| ≥ 70% | ≥ 30% | ≥ 30% | **Needs_Revision** | 多重风险 |

### 5. 智能质量评分

```python
def calculate_pass_rate_quality_score(baseline_rate, ablation_rate, confidence_rate, revision_count):
    """基于通过率的质量评分"""
    
    # 基准评分：适中最佳（30%-80%）
    if baseline_rate < 0.3:
        baseline_score = baseline_rate * 2  # 奖励低基准
    elif baseline_rate > 0.8:
        baseline_score = 1.0 - (baseline_rate - 0.8) * 2  # 惩罚过高基准
    else:
        baseline_score = 0.6 + (baseline_rate - 0.3) * 0.8  # 最佳区间
    
    # 加权计算
    final_score = baseline_score * 0.3 + ablation_rate * 0.35 + confidence_rate * 0.35
    return max(0.0, min(1.0, final_score - 0.1 * revision_count))
```

## 🚀 使用方法

### 基本使用
```bash
# 默认配置（5次迭代，30%下降阈值，70%高通过率阈值）
python run_complete_pipeline.py --data-path data/sample_data.jsonl
```

### 高精度模式
```bash
# 更多迭代次数，更严格的检测
python run_complete_pipeline.py \
  --test-iterations 10 \
  --min-pass-rate-drop 0.2 \
  --high-pass-rate-threshold 0.8
```

### 快速测试模式
```bash
# 减少迭代次数，放宽检测标准
python run_complete_pipeline.py \
  --test-iterations 3 \
  --min-pass-rate-drop 0.4 \
  --high-pass-rate-threshold 0.6
```

## 📊 改进效果对比

### 单次测试 vs 通过率测试

| 方面 | 单次测试 | 通过率测试 |
|-----|---------|-----------|
| **稳定性** | 随机性大 | 统计稳定 |
| **精确度** | 二元判断 | 连续量化 |
| **可靠性** | 易误判 | 降低误判 |
| **计算成本** | 低 | 中等 |
| **检测能力** | 基础 | 精细化 |

### 风险检测示例

**场景1：表面特征shortcut**
```
原逻辑：基准答对 + 烧蚀答错 → 表面shortcut（可能误判）
新逻辑：基准80% + 烧蚀45%（降35%） → 确认表面shortcut
```

**场景2：自然挑战题目**
```
原逻辑：基准答错 → 挑战性题目
新逻辑：基准30% → 确认自然挑战性（排除偶然答错）
```

## 🎯 核心优势

### 1. 统计可靠性
- 多次测试平滑随机波动
- 通过率提供稳定的统计指标
- 降低单次偶然结果的影响

### 2. 量化精度
- 连续的通过率值vs二元的对错判断
- 降幅大小反映shortcut严重程度
- 支持精细化的风险分级

### 3. 可配置性
- 可调节的迭代次数适应计算预算
- 灵活的阈值参数适应不同严格程度
- 支持不同场景的定制化配置

### 4. 向后兼容
- 保留原有的二元判断字段
- 现有API接口完全兼容
- 渐进式升级路径

## 📈 性能考虑

### 计算成本
- **增加倍数**：约5倍（默认5次迭代）
- **可调节性**：通过`--test-iterations`参数控制
- **并发优化**：多次测试间可并行执行

### 时间效率
- **单个题目**：约增加4-10倍时间
- **批量处理**：并发机制有效缓解
- **快速模式**：`--test-iterations 3`可减少成本

## 🔮 未来扩展

### 自适应迭代
根据前几次结果的方差动态调整迭代次数

### 更复杂的统计分析
- 置信区间计算
- 贝叶斯统计方法
- 异常值检测

### 模型特异性配置
针对不同模型特点调整检测阈值

---

这个改进显著提升了MCQ质量评估的科学性和可靠性，为构建高质量的题目数据集提供了更加精确的工具。
