# MSG Dataset

This folder should contain the MSG dataset files for symbolic regression analysis.

## Required Files:

1. **train.csv** - Training dataset
2. **test_id.csv** - In-distribution test dataset
3. **test_ood.csv** - Out-of-distribution test dataset

## Data Format:

Each CSV file should have:
- **Header row**: Column names for all features and target variable
- **Data rows**: Numerical values for each observation
- **Structure**: Last column should be the target variable, all other columns are input features

### Example Format:

```csv
feature1,feature2,feature3,target
1.5,2.3,4.1,10.2
2.1,3.4,5.2,15.3
...
```

## Usage:

Once you place your CSV files in this directory, you can:

1. Run the Jupyter notebook (`llm_sr_analysis.ipynb`) with `problem_name = 'msg'`
2. Use the main script: `python main.py --problem_name msg --spec_path ./specs/specification_msg_numpy.txt --log_path ./logs/msg`
3. Analyze your data with DeepSeek API or local LLMs

## Note:

- Make sure all files follow the same column structure
- The specification file (`specs/specification_msg_numpy.txt`) may need to be adjusted based on:
  - Number of input features
  - Domain-specific constraints
  - Expected equation structure
