# Revision guide

Use the decision column to choose a method. Cover the final column and explain each failure mode to a partner.

| Decision | Method | Failure to investigate |
|---|---|---|
| Rank products | Contribution per constrained resource | Confusing sales with margin |
| Combine transactions | Join using a validated key | A repeated lookup row multiplies sales |
| Compare service | Rates under a common mix | Confounding and different denominators |
| Predict a number | Regression against a median baseline | Systematic residuals or extrapolation |
| Estimate probability | Logistic regression and calibration | Good ranking with poor probabilities |
| Allocate scarce calls | Threshold or top k, then value | Risk does not measure response |
| Find peers | Scaled KNN | Distance dominated by units |
| Explain rules | Shallow tree | Tiny leaves and unstable thresholds |
| Improve tabular predictions | Forest or boosting | Tuning on final evaluation rows |
| Design audiences | RFM, K-means, profiles | Imagining sharp segments in a continuum |
| Compress measurements | PCA | Losing a local neighbour |
| Order stock | Lagged backtest and cost quantile | Future leakage or censored sales |
| Read complaints | TF-IDF classifier | Missing negation and vocabulary gaps |
| Classify images | Network compared with a linear model | Unexpected camera position |
| Monitor performance | Error by cohort and time | Aggregate stability conceals harm |

## Formula sheet

| Quantity | Calculation | Interpretation |
|---|---|---|
| Break-even units | ceiling(fixed cost / positive unit margin) | Smallest feasible non-loss volume |
| Weighted rate | sum of weight × group rate | Requires weights summing to one |
| Standard score | (x − training mean) / training SD | Distance from average in SD units |
| Residual | actual − prediction | Positive indicates underprediction |
| MAE | mean of absolute residuals | Typical magnitude in target units |
| RMSE | square root of mean squared residuals | Gives larger misses extra influence |
| Logistic probability | 1 / (1 + exp(−z)) | Bounded transformation of the score |
| Precision | TP / (TP + FP) | Share of alerts that were correct |
| Recall | TP / (TP + FN) | Share of positives detected |
| Specificity | TN / (TN + FP) | Share of negatives correctly rejected |
| F1 | 2TP / (2TP + FP + FN) | Precision and recall combined |
| Gini impurity | 1 − sum of squared class shares | Zero for a pure leaf |
| Inventory quantile | shortage cost / (shortage + waste cost) | Assumes one-period demand and constant marginal costs |

A zero denominator makes a rate undefined. Report the underlying count and explain any convention used.

## Vocabulary for a model review

**Observation** is the unit represented by one row. A **feature** is a measured input. A **target** is the outcome to predict. A **parameter** is learned during fitting. A **hyperparameter** such as depth controls the fitting process.

A **baseline** is a simple reference decision. A **fold** is a subset held out in a rotation. A **pipeline** bundles transformations and estimation. **Leakage** lets future or withheld information influence training. **Generalisation** describes performance on new cases.

**Calibration** concerns agreement between scores and observed frequencies. **Drift** means a distribution or relationship changes. A **holdout** is deliberately set aside. In a campaign experiment, the control group establishes what would happen without the offer.

## Worked revision problem

A team contacts 30 guests. Of these, 18 would have cancelled. Another 12 cancellations go undetected. There are 100 guests.

Try to reconstruct the matrix before reading on. TP = 18, FP = 12, FN = 12, TN = 58. Both precision and recall are 60%, while accuracy is 76%. At ₹40 per call and ₹100 per missed cancellation, policy cost is ₹2,400 versus ₹3,000 for no calls under full prevention. If calls prevent only half of contacted cancellations, add ₹900 for the nine that still cancel. The policy now costs ₹3,300.

## Independent practical

Take the delivery data. At checkout predict whether a trip will take over 35 minutes. Reserve the last 150 rows, train on the first 300 and compare rules on the middle 150. Use a simple threshold and one fitted classifier. Reject one leaked variable. Freeze your policy, open the final period and report an error by zone. Hand in one reproducible file and a decision in 150 words.

Self-mark out of 25 for timing and leakage (5), valid split (4), baseline (4), model (4), error table (4) and operational response (4).
