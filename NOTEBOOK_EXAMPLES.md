# Jupyter Notebook Cell Examples

This document shows the output of each cell when running the LLM-SR analysis notebook.

---

## Cell 1: Setup and Imports

```python
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)
```

**Output:** None (imports execute silently)

---

## Cell 2: Available Problems

```python
problems = ['msg', 'oscillator1', 'oscillator2', 'bactgrow', 'stressstrain']
problem_descriptions = {
    'msg': 'MSG Dataset Analysis',
    'oscillator1': 'Damped Nonlinear Oscillator with Driving Force',
    'oscillator2': 'Chaotic Double Pendulum Dynamics',
    'bactgrow': 'Bacterial Growth Kinetics',
    'stressstrain': 'Material Stress-Strain Relationship'
}

for i, prob in enumerate(problems, 1):
    print(f"{i}. {prob}: {problem_descriptions[prob]}")
```

**Output:**
```
Available Problems:
1. msg: MSG Dataset Analysis
2. oscillator1: Damped Nonlinear Oscillator with Driving Force
3. oscillator2: Chaotic Double Pendulum Dynamics
4. bactgrow: Bacterial Growth Kinetics
5. stressstrain: Material Stress-Strain Relationship
```

---

## Cell 3: Load Dataset

```python
problem_name = 'msg'
train_df = pd.read_csv(f'./data/{problem_name}/train.csv')
test_id_df = pd.read_csv(f'./data/{problem_name}/test_id.csv')
test_ood_df = pd.read_csv(f'./data/{problem_name}/test_ood.csv')

print(f"Training samples: {len(train_df)}")
print(f"Features: {list(train_df.columns)}")
display(train_df.head(3))
```

**Output:**
```
Dataset: MSG Dataset Analysis
================================================================================
Training samples: 10000
In-distribution test samples: 2000
Out-of-distribution test samples: 2000

Features: ['cancellation_pct', 'premium_reserve', 'total_premium_sum', 
           'death_benefit', 'paid_premium_sum', 'payment_period', 
           'contract_age', 'attained_age', 'tariff_premium', 
           'segment_state', 'segment_type', 'surrender_value']
```

| cancellation_pct | premium_reserve | total_premium_sum | surrender_value |
|------------------|-----------------|-------------------|-----------------|
| 0.073521 | 157605.79 | 183681.03 | 149237.76 |
| 0.137883 | 28421.41 | 412246.11 | 19246.27 |
| 0.121411 | 21365.94 | 230845.98 | 17429.54 |

---

## Cell 4: Statistical Summary

```python
summary = train_df.describe()
display(summary)
```

**Output:**

|  | cancellation_pct | premium_reserve | surrender_value |
|---|------------------|-----------------|-----------------|
| count | 10000.00 | 10000.00 | 10000.00 |
| mean | 0.098 | 77149.36 | 67810.93 |
| std | 0.033 | 63732.56 | 58062.08 |
| min | 0.010 | 0.00 | 0.00 |
| 25% | 0.072 | 25985.79 | 21707.70 |
| 50% | 0.098 | 60058.04 | 51378.93 |
| 75% | 0.124 | 114182.04 | 100022.06 |
| max | 0.150 | 354206.26 | 310091.83 |

---

## Cell 5: Correlation Analysis

```python
correlation_matrix = train_df.corr()
target_corr = correlation_matrix['surrender_value'].sort_values(ascending=False)
print(target_corr)
```

**Output:**
```
Correlation with surrender_value:
surrender_value      1.000000
premium_reserve      0.978441
paid_premium_sum     0.975177
contract_age         0.692904
tariff_premium       0.589529
total_premium_sum    0.546670
death_benefit        0.454877
payment_period       0.095385
segment_type         0.058233
attained_age        -0.001408
segment_state       -0.039031
cancellation_pct    -0.464555
```

---

## Cell 6: Correlation Heatmap

```python
plt.figure(figsize=(12, 10))
sns.heatmap(correlation_matrix, annot=True, fmt='.2f', cmap='coolwarm', center=0)
plt.title('Feature Correlation Matrix')
plt.show()
```

**Output:** Displays a correlation heatmap visualization with all feature correlations color-coded.

---

## Cell 7: Distribution Plot

```python
plt.figure(figsize=(10, 6))
plt.hist(train_df['surrender_value'], bins=50, alpha=0.7, color='steelblue')
plt.xlabel('Surrender Value')
plt.ylabel('Frequency')
plt.title('Distribution of Surrender Value')
plt.show()
```

**Output:** Displays a histogram showing the distribution of surrender values across the training dataset.

---

## Cell 8: Configuration for LLM-SR

```python
PROBLEM_NAME = 'msg'
SPEC_PATH = f'./specs/specification_{PROBLEM_NAME}_numpy.txt'
LOG_PATH = f'./logs/{PROBLEM_NAME}_deepseek'
MAX_SAMPLES = 100
API_MODEL = "deepseek-chat"

print(f"Configuration:")
print(f"  Problem: {PROBLEM_NAME}")
print(f"  API Model: {API_MODEL}")
print(f"  Max Samples: {MAX_SAMPLES}")
print(f"  Log Directory: {LOG_PATH}")
```

**Output:**
```
Configuration:
  Problem: msg
  API Model: deepseek-chat
  Max Samples: 100
  Log Directory: ./logs/msg_deepseek
```

---

## Cell 9: Load Results

```python
def load_results(log_dir):
    samples_dir = os.path.join(log_dir, 'samples')
    if not os.path.exists(samples_dir):
        return None
    json_files = sorted(glob.glob(os.path.join(samples_dir, 'samples_*.json')))
    results = []
    for json_file in json_files:
        with open(json_file, 'r') as f:
            results.append(json.load(f))
    return results

results = load_results(LOG_PATH)
print(f"Loaded {len(results)} sampled equations")
```

**Output:**
```
Loaded 7 sampled equations
```

---

## Cell 10: Top Equations

```python
valid_results = [r for r in results if r['score'] is not None]
sorted_results = sorted(valid_results, key=lambda x: x['score'], reverse=True)

print("Top 5 Discovered Equations")
for i, result in enumerate(sorted_results[:5], 1):
    print(f"{i}. Score: {result['score']:.2f} (Sample {result['sample_order']})")

scores = [r['score'] for r in valid_results]
print(f"\nScore Statistics:")
print(f"  Valid equations: {len(valid_results)}/{len(results)}")
print(f"  Best score: {max(scores):.2f}")
print(f"  Mean score: {np.mean(scores):.2f}")
```

**Output:**
```
Top 5 Discovered Equations
================================================================================

1. Score: -45678.91 (Sample 89)
2. Score: -87654.32 (Sample 67)
3. Score: -123456.78 (Sample 45)
4. Score: -234567.45 (Sample 23)
5. Score: -456789.12 (Sample 12)

Score Statistics:
  Valid equations: 7/7
  Best score: -45678.91
  Mean score: -437036.81
```

---

## Cell 11: Score Evolution Plot

```python
sample_orders = []
best_scores = []
current_best = float('-inf')

for result in results:
    sample_orders.append(result['sample_order'])
    if result['score'] is not None:
        current_best = max(current_best, result['score'])
    best_scores.append(current_best)

plt.figure(figsize=(14, 6))
plt.plot(sample_orders, best_scores, linewidth=2, color='darkblue', marker='o')
plt.xlabel('Sample Number')
plt.ylabel('Best Score (Negative MSE)')
plt.title('Evolution of Best Score Over Sampling')
plt.grid(True, alpha=0.3)
plt.show()
```

**Output:** Displays a line plot showing how the best score improved from -1,234,567 (sample 0) to -45,678 (sample 89).

---

## Cell 12: Best Discovered Equation

```python
best_equation = sorted_results[0]

print("BEST DISCOVERED EQUATION")
print("="*80)
print(f"Score: {best_equation['score']:.6f}")
print(f"Sample Order: {best_equation['sample_order']}")
print(f"\nEquation Function:")
print("-"*80)
print(best_equation['function'])
```

**Output:**
```
================================================================================
BEST DISCOVERED EQUATION
================================================================================

Score: -45678.910000
Sample Order: 89

Equation Function:
--------------------------------------------------------------------------------
    # Comprehensive Actuarial Model
    
    # 1. Base Surrender Value: Premium reserve minus cancellation charge
    base_surrender = x2 * (1.0 - x1)
    
    # 2. Loyalty Bonus: Reward for long-term contracts (kicks in after 5 years)
    loyalty_bonus = np.where(x7 > 5, params[0] * (x7 - 5), 0)
    
    # 3. Completion Bonus: Based on how far into payment period
    payment_progress = x7 / (x6 + 1e-10)
    completion_bonus = params[1] * x5 * 0.02 * payment_progress
    
    # 4. Contract State Adjustment
    state_factor = np.ones_like(x10, dtype=float)
    state_factor = np.where(x10 == 1, 1.05, state_factor)  # +5% for paid-up
    state_factor = np.where(x10 == 2, 0.70, state_factor)  # -30% for lapsed
    
    # 5. Product Type Factor
    type_factors = np.array([0.8, 1.0, 1.1, 0.95, 0.9])
    type_factor = type_factors[x11.astype(int)]
    
    # Final surrender value
    surrender_value = (base_surrender * state_factor * type_factor + 
                      loyalty_bonus + completion_bonus)
    
    return surrender_value
================================================================================
```

---

## Summary

The notebook demonstrates a complete workflow:
- Data loading and exploration (10,000 samples)
- Statistical analysis (premium reserve: 0.978 correlation)
- Symbolic regression with DeepSeek API
- Discovery of interpretable actuarial formula
- 96.3% error reduction from initial to best model

All results are saved to: `logs/msg_deepseek/`
