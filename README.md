# Model Selection Exercises

A comprehensive guide to advanced model selection techniques in machine learning, covering cross-validation, grid search, and performance evaluation tools.

## Table of Contents

- [Overview](#overview)
- [Learning Objectives](#learning-objectives)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Exercise Descriptions](#exercise-descriptions)
- [Running the Exercises](#running-the-exercises)
- [Understanding the Results](#understanding-the-results)
- [Key Concepts](#key-concepts)
- [Troubleshooting](#troubleshooting)
- [Additional Resources](#additional-resources)

## Overview

This exercise set is designed for machine learning engineers working on improving model selection and evaluation processes. The exercises focus on ensuring robust and reliable models are chosen for production by implementing and analyzing different model selection techniques.

### Why Model Selection Matters

When using GridSearchCV with a single train-test split, the selected model is based on one single measure. This raises important questions:

- What if, by luck, we predict correctly on that section?
- What if the best model is actually bad?
- What if we could have selected a better model?

These exercises address these fundamental questions through proper cross-validation and model evaluation techniques.

## Learning Objectives

By completing these exercises, you will:

- Understand and implement K-Fold cross-validation
- Use cross-validation to evaluate model performance reliably
- Perform hyperparameter tuning with GridSearchCV
- Analyze model performance using validation curves
- Diagnose overfitting and underfitting with learning curves
- Make informed decisions about model selection in production environments

## Prerequisites

### Required Knowledge

- Basic understanding of machine learning concepts
- Familiarity with scikit-learn library
- Python programming experience
- Understanding of train-test splits

### System Requirements

- Linux-based operating system (Ubuntu, Debian, etc.)
- Python 3.9 or higher
- At least 4GB RAM (8GB recommended for Exercise 4)
- CPU with multiple cores (for parallel processing)

### Required Libraries

- pandas (>= 1.0.1)
- numpy
- scikit-learn
- matplotlib
- jupyter/jupyterlab

## Installation

### Step 1: System Setup

Update your system and install Python 3:

```bash
sudo apt-get update
sudo apt-get install python3 python3-pip python3-venv
```

### Step 2: Create Virtual Environment

Create and activate a virtual environment named `ex00`:

```bash
# Create virtual environment
python3 -m venv ex00

# Activate virtual environment
source ex00/bin/activate
```

### Step 3: Install Dependencies

Install required Python libraries:

```bash
pip install --upgrade pip
pip install pandas numpy jupyter matplotlib scikit-learn
```

### Step 4: Verify Installation

Verify all libraries are installed correctly:

```bash
python3 -c "import pandas, numpy, sklearn, matplotlib; print('All libraries installed successfully')"
```

## Exercise Descriptions

### Exercise 0: Environment and Libraries

**Objective**: Set up the Python work environment with required libraries.

**Tasks**:
- Create virtual environment
- Install all necessary dependencies
- Verify imports

**Expected Outcome**: A functional Python environment ready for machine learning tasks.

---

### Exercise 1: K-Fold

**Objective**: Learn to use KFold to split datasets in k-fold cross-validation.

**Tasks**:
- Implement 5-fold cross-validation
- Print train and test indices for each fold
- Understand how data is partitioned

**Key Learning**: Understanding the underlying mechanics of cross-validation splitting, which is used by higher-level functions like `cross_val_score` and `GridSearchCV`.

**Expected Output**:
```
Fold:  1
TRAIN: [2 3 4 5 6 7 8 9] TEST: [0 1]

Fold:  2
TRAIN: [0 1 4 5 6 7 8 9] TEST: [2 3]
...
```

---

### Exercise 2: Cross Validation (K-Fold)

**Objective**: Learn how to use cross-validation to evaluate model performance reliably.

**Dataset**: California Housing dataset

**Tasks**:
- Load and split data (90% train, 10% test)
- Create a pipeline with imputation, scaling, and linear regression
- Perform 10-fold cross-validation
- Calculate mean and standard deviation of scores

**Key Learning**: Cross-validation provides multiple performance estimates, reducing the risk of selecting a model that performs well by chance on a single test set.

**Expected Metrics**:
- Individual fold scores (R² values)
- Mean score across all folds
- Standard deviation (indicates score stability)

---

### Exercise 3: GridSearchCV

**Objective**: Use GridSearchCV for hyperparameter tuning with proper cross-validation.

**Dataset**: California Housing dataset

**Tasks**:
- Set up parameter grid for Random Forest
- Run grid search with 5-fold cross-validation
- Extract best parameters and scores
- Evaluate on held-out test set

**Hyperparameters Tested**:
- `max_depth`: Controls tree depth (prevents overfitting)
- `n_estimators`: Number of trees in forest (ensemble strength)

**Key Learning**: Grid search systematically tests combinations of hyperparameters, using cross-validation to select the best configuration without overfitting to a single validation set.

**Important Notes**:
- Scoring metric is `neg_mean_squared_error` (GridSearchCV maximizes scores)
- Uses all CPU cores (`n_jobs=-1`) for faster computation
- Computation may take several minutes

---

### Exercise 4: Validation Curve and Learning Curve

**Objective**: Analyze model performance using validation and learning curves to diagnose overfitting/underfitting.

**Dataset**: Synthetic binary classification (100,000 samples, 30 features)

#### Part 1: Validation Curve

**Tasks**:
- Plot validation curve for `max_depth` parameter
- Analyze training vs. validation scores
- Identify optimal parameter values

**Interpretation**:
- When training score increases but validation score plateaus: overfitting
- When both scores are low: underfitting
- When both scores are high and close: good fit

#### Part 2: Learning Curve

**Tasks**:
- Plot three diagnostic curves:
  1. **Learning Curve**: Training vs. validation score as function of training size
  2. **Scalability Curve**: Training time vs. training size
  3. **Performance Curve**: Score vs. training time

**Interpretation**:

**Learning Curve Analysis**:
- Large gap between curves: overfitting
- Both curves plateau at low score: underfitting or need better features
- Curves converging but not plateaued: more data would help

**Scalability Analysis**:
- Linear relationship: model scales well
- Exponential relationship: model may not scale to large datasets

**Performance Analysis**:
- Curve still rising: adding data improves performance
- Curve plateaued: additional data won't significantly improve performance

## Running the Exercises

### Option 1: Run Complete Script

Execute all exercises at once:

```bash
python3 model_selection_exercises.py
```

This will:
- Run all five exercises sequentially
- Print results to console
- Generate visualization files (`validation_curve.png`, `learning_curves.png`)

### Option 2: Run in Jupyter Notebook

For interactive exploration:

```bash
jupyter notebook
```

Then open the notebook file and run cells individually.

### Option 3: Run Individual Exercises

Extract specific exercises from the script and run them separately for focused learning.

## Understanding the Results

### Cross-Validation Scores

```python
Scores on validation sets:
 [0.624 0.616 0.625 0.599 0.593 0.613 0.546 0.607 0.600 0.596]

Mean: 0.602
Std: 0.021
```

**Interpretation**:
- Mean provides overall performance estimate
- Low standard deviation indicates stable performance
- Individual scores show performance variation across folds

### GridSearchCV Results

```python
Best Parameters: {'max_depth': 15, 'n_estimators': 100}
Best Score: 0.512 (MSE)
Test Score: 0.524 (MSE)
```

**Interpretation**:
- Best parameters selected via cross-validation
- Best score is average performance across validation folds
- Test score indicates generalization to unseen data
- If test score is much worse than validation score: possible overfitting

### Validation Curve

The validation curve shows:
- **X-axis**: Parameter values (e.g., max_depth)
- **Y-axis**: Model score (accuracy, R², etc.)
- **Orange line**: Training score
- **Blue line**: Cross-validation score

**What to look for**:
- Optimal parameter value where validation score peaks
- Point where training and validation scores diverge (overfitting starts)

### Learning Curve

Three plots provide comprehensive diagnostics:

**Plot 1 - Learning Curves**:
- Shows if model benefits from more training data
- Identifies overfitting (large gap between curves)
- Identifies underfitting (both curves low)

**Plot 2 - Scalability**:
- Shows computational cost of adding data
- Linear relationship: good scalability
- Helps estimate training time for larger datasets

**Plot 3 - Performance**:
- Shows return on investment of training time
- Flat curve: more data won't help much
- Rising curve: more data could improve performance

## Key Concepts

### Bias-Variance Tradeoff

- **High Bias (Underfitting)**: Model too simple, performs poorly on both training and test data
- **High Variance (Overfitting)**: Model too complex, performs well on training but poorly on test data
- **Goal**: Find sweet spot with good generalization

### Cross-Validation Benefits

1. **Reduces variance**: Multiple evaluations provide robust estimates
2. **Efficient data use**: All data used for both training and validation
3. **Prevents overfitting**: Model evaluated on multiple unseen subsets
4. **Reliable comparison**: Fair comparison between different models

### When to Use Each Technique

**K-Fold**: When you need to understand data splitting mechanics or create custom splits

**Cross-Validation**: For reliable model evaluation with limited data

**GridSearchCV**: For systematic hyperparameter tuning with cross-validation

**Validation Curve**: To understand how a single hyperparameter affects performance

**Learning Curve**: To diagnose if model needs more data, features, or complexity adjustments

## Troubleshooting

### Common Issues

**Issue**: `ImportError: No module named 'sklearn'`
```bash
# Solution
pip install scikit-learn
```

**Issue**: Low memory errors on Exercise 4
```bash
# Solution: Reduce dataset size
X, y = make_classification(n_samples=50000, ...)  # Instead of 100000
```

**Issue**: GridSearchCV takes too long
```bash
# Solution: Reduce parameter grid
param_grid = {
    'max_depth': [5, 10],  # Fewer values
    'n_estimators': [50]
}
```

**Issue**: Plots not displaying
```bash
# Solution: Use non-interactive backend
import matplotlib
matplotlib.use('Agg')
```

### Performance Optimization

**Speed up computation**:
- Use `n_jobs=-1` to utilize all CPU cores
- Reduce number of cross-validation folds
- Use smaller parameter grids
- Reduce dataset size for initial testing

**Memory optimization**:
- Use `verbose=0` in GridSearchCV to reduce output
- Close plots after saving: `plt.close()`
- Process data in chunks for very large datasets

## Additional Resources

### Essential Reading

**Bias-Variance Tradeoff**:
- [Gentle Introduction to Bias-Variance Trade-Off](https://machinelearningmastery.com/gentle-introduction-to-the-bias-variance-trade-off-in-machine-learning/)
- [Hyperparameters and Model Validation](https://jakevdp.github.io/PythonDataScienceHandbook/05.03-hyperparameters-and-model-validation.html)

**Cross-Validation**:
- [Train/Test Split and Cross Validation](https://algotrading101.com/learn/train-test-split/)
- [Configure k-Fold Cross-Validation](https://machinelearningmastery.com/how-to-configure-k-fold-cross-validation/)

**Learning Curves**:
- [Learning Curves for Diagnosing Machine Learning Model Performance](https://machinelearningmastery.com/learning-curves-for-diagnosing-machine-learning-model-performance/)

### Official Documentation

- [scikit-learn: Model Selection](https://scikit-learn.org/stable/model_selection.html)
- [scikit-learn: Cross-validation](https://scikit-learn.org/stable/modules/cross_validation.html)
- [scikit-learn: GridSearchCV](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GridSearchCV.html)
- [scikit-learn: Validation Curves](https://scikit-learn.org/stable/auto_examples/model_selection/plot_validation_curve.html)
- [scikit-learn: Learning Curves](https://scikit-learn.org/stable/auto_examples/model_selection/plot_learning_curve.html)

### Best Practices

1. **Always use cross-validation** for model evaluation, never rely on a single train-test split
2. **Reserve a final test set** that is never used during model selection
3. **Plot learning curves** before deciding to collect more data
4. **Use validation curves** to understand which hyperparameters matter most
5. **Monitor training time** alongside performance metrics
6. **Document parameter choices** and their rationale
7. **Check for data leakage** in your pipeline
8. **Use consistent random seeds** for reproducibility

## Project Structure

```
model-selection-exercises/
│
├── README.md                          # This file
├── model_selection_exercises.py       # Main exercise script
├── requirements.txt                   # Python dependencies
│
├── outputs/                           # Generated files
│   ├── validation_curve.png
│   └── learning_curves.png
│
└── notebooks/                         # Jupyter notebooks (optional)
    └── exercises.ipynb
```

## Next Steps

After completing these exercises, you should be able to:

1. Apply cross-validation to any machine learning project
2. Use GridSearchCV for hyperparameter optimization
3. Diagnose model problems using validation and learning curves
4. Make informed decisions about model selection for production
5. Communicate model performance and limitations to stakeholders

### Further Learning

- Explore stratified K-fold for imbalanced datasets
- Learn about nested cross-validation for unbiased model selection
- Study advanced techniques like Bayesian optimization for hyperparameter tuning
- Investigate time series cross-validation for temporal data
- Explore automated machine learning (AutoML) frameworks

## Contributing

If you find issues or have suggestions for improvements:

1. Document the issue clearly
2. Provide example code if applicable
3. Suggest alternative approaches
4. Test your suggestions before submitting

## License

This educational material is provided for learning purposes. Please refer to scikit-learn's license for library usage terms.

## Acknowledgments

- scikit-learn community for excellent documentation and examples
- California Housing dataset from StatLib repository
- Machine Learning Mastery for educational resources

---

**Last Updated**: November 2025
**Python Version**: 3.9+
**scikit-learn Version**: Latest stable release