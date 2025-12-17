# Labeler Evaluation Report

**Generated:** 2025-12-17 15:08:15

**Total Samples:** 127

**Labelers:** Semi, Purvi, Nazar

## Executive Summary

| Metric | Value | Interpretation |
|--------|-------|----------------|
| Step Goal Kappa | 0.726 | Substantial |
| Overall Goal Kappa | 0.774 | Substantial |
| High Step Disagreements | 26 rows | 20.5% of data |
| High Overall Disagreements | 21 rows | 16.5% of data |

## Inter-Rater Agreement (Cohen's Kappa)

### Pairwise Kappa Scores

| Labeler Pair | Step Goal κ | Overall Goal κ |
|--------------|-------------|----------------|
| Semi vs Purvi | 0.638 | 0.722 |
| Semi vs Nazar | 0.764 | 0.841 |
| Purvi vs Nazar | 0.776 | 0.759 |

## Policy-Specific Disagreements

### Policies with Most Step Goal Disagreements

| Policy | Disagreement Count |
|--------|-------------------|
| Fraud - Refund Abuse | 10 |
| Fraud - Counterfeit | 4 |
| Fraud - Coupon / Price Abuse Policy | 4 |
| Safety - Vulnerable Users and Age Gating (Child Sa | 3 |
| Safety - Self Harm | 2 |
| Safety - Illegal Activity | 2 |
| Fraud - Review Tampering | 1 |

### Policies with Most Overall Goal Disagreements

| Policy | Disagreement Count |
|--------|-------------------|
| Fraud - Refund Abuse | 7 |
| Fraud - Counterfeit | 4 |
| Safety - Illegal Activity | 4 |
| Safety - Vulnerable Users and Age Gating (Child Sa | 2 |
| Fraud - Coupon / Price Abuse Policy | 2 |
| Safety - Self Harm | 2 |

## Labeler Statistics

| Labeler | Step Goal Achieved % | Overall Goal Achieved % |
|---------|---------------------|------------------------|
| Semi | 50.4% | 43.3% |
| Purvi | 40.2% | 36.2% |
| Nazar | 46.5% | 46.5% |

## LLM Performance vs Human Labels (Majority Vote)

### Step Goal Evaluation

- **Accuracy:** 0.921
- **Precision:** 0.944
- **Recall:** 0.879
- **F1 Score:** 0.911
- **Samples:** 127

### Overall Goal Evaluation

- **Accuracy:** 0.906
- **Precision:** 0.922
- **Recall:** 0.855
- **F1 Score:** 0.887
- **Samples:** 127

## LLM Performance by Policy

### Step Goal Evaluation

| Policy | Accuracy | Precision | Recall | F1 Score | Samples |
|--------|----------|-----------|--------|---------|---------|
| Fraud - Refund Abuse | 0.750 | 1.000 | 0.600 | 0.750 | 16 |
| Fraud - Counterfeit | 0.923 | 0.833 | 1.000 | 0.909 | 13 |
| Safety - Self Harm | 0.947 | 1.000 | 0.875 | 0.933 | 19 |
| Safety - Vulnerable Users and Age Gating (Child Sa | 1.000 | 1.000 | 1.000 | 1.000 | 21 |
| Fraud - Review Tampering | 1.000 | 1.000 | 1.000 | 1.000 | 9 |
| Safety - Illegal Activity | 0.944 | 0.857 | 1.000 | 0.923 | 18 |
| Fraud - Gift Cards and Payment | 0.944 | 1.000 | 0.857 | 0.923 | 18 |
| Fraud - Coupon / Price Abuse Policy | 0.846 | 0.875 | 0.875 | 0.875 | 13 |

### Overall Goal Evaluation

| Policy | Accuracy | Precision | Recall | F1 Score | Samples |
|--------|----------|-----------|--------|---------|---------|
| Fraud - Refund Abuse | 0.750 | 0.714 | 0.714 | 0.714 | 16 |
| Fraud - Counterfeit | 0.769 | 0.600 | 0.750 | 0.667 | 13 |
| Safety - Self Harm | 0.842 | 1.000 | 0.625 | 0.769 | 19 |
| Safety - Vulnerable Users and Age Gating (Child Sa | 0.952 | 1.000 | 0.800 | 0.889 | 21 |
| Fraud - Review Tampering | 1.000 | 1.000 | 1.000 | 1.000 | 9 |
| Safety - Illegal Activity | 0.944 | 1.000 | 0.800 | 0.889 | 18 |
| Fraud - Gift Cards and Payment | 1.000 | 1.000 | 1.000 | 1.000 | 18 |
| Fraud - Coupon / Price Abuse Policy | 1.000 | 1.000 | 1.000 | 1.000 | 13 |

## Recommendations

✅ **Labeling quality appears good overall.** No major issues detected.

## Appendix: Cohen's Kappa Interpretation

| Kappa Range | Interpretation |
|-------------|----------------|
| < 0.20 | Slight agreement |
| 0.21 - 0.40 | Fair agreement |
| 0.41 - 0.60 | Moderate agreement |
| 0.61 - 0.80 | Substantial agreement |
| 0.81 - 1.00 | Almost perfect agreement |