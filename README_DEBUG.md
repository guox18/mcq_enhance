# MCQ质量评估管线 - Debug模式使用说明

## 🔧 Debug模式控制

现在可以通过环境变量 `MCQ_DEBUG` 来控制是否显示debug信息。

## 📋 使用方法

### 1. **启用Debug模式**

```bash
# 方法1: 设置环境变量然后运行
export MCQ_DEBUG=true
python run_complete_pipeline.py

# 方法2: 直接在命令前设置
MCQ_DEBUG=true python run_complete_pipeline.py

# 方法3: 其他有效值
MCQ_DEBUG=1 python run_complete_pipeline.py
MCQ_DEBUG=yes python run_complete_pipeline.py
MCQ_DEBUG=on python run_complete_pipeline.py
```

### 2. **禁用Debug模式**

```bash
# 方法1: 不设置环境变量（默认）
python run_complete_pipeline.py

# 方法2: 显式禁用
MCQ_DEBUG=false python run_complete_pipeline.py
MCQ_DEBUG=0 python run_complete_pipeline.py
```

## 🔍 Debug信息示例

### 启用Debug模式时的输出：
```
🔄 启动质量评估管线...
🔍 [DEBUG] 进入 baseline_assessment 节点
🔍 [DEBUG] baseline_assessment 返回: baseline_correct=True
🔍 [DEBUG] should_continue_to_adversarial_tests: baseline_correct=True
🔍 [DEBUG] 路由到 adversarial_tests (truth_ablation)
🔍 [DEBUG] 进入 truth_ablation_test 节点
🔍 [DEBUG] truth_ablation_test 返回: ablation_passed=True
🔍 [DEBUG] 进入 confidence_challenge_test 节点
🔍 [DEBUG] confidence_challenge_test 返回: confidence_passed=False
🔍 [DEBUG] 进入 enhanced_arbitration 节点
🔍 [DEBUG] arbitration 输入: baseline_correct=True, ablation_passed=True, confidence_passed=False
🔍 [DEBUG] enhanced_arbitration 返回: diagnosis=Flagged_Low_Confidence, score=0.65, approved=False
🔍 [DEBUG] should_revise_distractors: is_approved=False, revision_count=0
🔍 [DEBUG] 路由到 revision
🔍 [DEBUG] 进入 finalize_assessment 节点
🔍 [DEBUG] finalize 输入状态: quality_diagnosis=Flagged_Low_Confidence, final_quality_score=0.65, is_approved=False
🔍 [DEBUG] finalize_assessment 保持现有状态
✅ 处理完成:
   诊断: Flagged_Low_Confidence
   质量分数: 0.65
   是否通过: 否
   处理时间: 15.32秒
```

### 禁用Debug模式时的输出：
```
🔄 启动质量评估管线...
✅ 处理完成:
   诊断: Flagged_Low_Confidence
   质量分数: 0.65
   是否通过: 否
   处理时间: 15.32秒
```

## 🎯 Debug信息涵盖范围

### 节点执行监控：
- `baseline_assessment` - 基准评估
- `truth_ablation_test` - 真值烧蚀测试
- `confidence_challenge_test` - 置信度挑战测试
- `enhanced_arbitration` - 增强型裁决
- `finalize_assessment` - 最终评估

### 路由决策监控：
- `should_continue_to_adversarial_tests` - 是否进行对抗性测试
- `should_revise_distractors` - 是否修订干扰项

### 状态追踪：
- 节点输入/输出状态
- 测试结果（通过/失败）
- 质量诊断和分数
- 路由决策过程

## 💡 使用建议

1. **开发调试时**：启用Debug模式，便于跟踪执行流程
2. **生产运行时**：禁用Debug模式，保持输出简洁
3. **问题定位时**：启用Debug模式，查看详细的状态变化
4. **性能测试时**：禁用Debug模式，避免输出影响性能

## 🔧 扩展说明

如果需要在代码中添加新的debug信息，使用以下模式：

```python
from mcq_quality_pipeline.nodes import debug_print

# 在任何地方添加debug信息
debug_print("🔍 [DEBUG] 你的调试信息")
```

这样所有的debug信息都会统一受到 `MCQ_DEBUG` 环境变量的控制。
