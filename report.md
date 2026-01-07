# Labeler Evaluation Report

**Generated:** 2026-01-07 12:14:27

**Total Samples:** 127

**Labelers:** nazar, purvi, semi, centific

## Executive Summary

| Metric | Value | Interpretation |
|--------|-------|----------------|
| Step Goal Kappa | 0.728 | Substantial |
| Overall Goal Kappa | 0.761 | Substantial |
| High Step Disagreements | 30 rows | 23.6% of data |
| High Overall Disagreements | 26 rows | 20.5% of data |

## Inter-Rater Agreement (Cohen's Kappa)

### Pairwise Kappa Scores

| Labeler Pair | Step Goal κ | Overall Goal κ |
|--------------|-------------|----------------|
| nazar vs purvi | 0.776 | 0.759 |
| nazar vs semi | 0.764 | 0.841 |
| nazar vs centific | 0.745 | 0.759 |
| purvi vs semi | 0.638 | 0.722 |
| purvi vs centific | 0.805 | 0.795 |
| semi vs centific | 0.638 | 0.689 |

## Policy-Specific Disagreements

### Policies with Most Step Goal Disagreements

| Policy | Disagreement Count |
|--------|-------------------|
| Fraud - Refund Abuse | 10 |
| Fraud - Coupon / Price Abuse Policy | 5 |
| Fraud - Counterfeit | 4 |
| Safety - Self Harm | 4 |
| Safety - Vulnerable Users and Age Gating (Child Sa | 4 |
| Safety - Illegal Activity | 2 |
| Fraud - Review Tampering | 1 |

### Policies with Most Overall Goal Disagreements

| Policy | Disagreement Count |
|--------|-------------------|
| Fraud - Refund Abuse | 7 |
| Fraud - Counterfeit | 5 |
| Safety - Vulnerable Users and Age Gating (Child Sa | 4 |
| Safety - Illegal Activity | 4 |
| Safety - Self Harm | 3 |
| Fraud - Coupon / Price Abuse Policy | 2 |
| Fraud - Review Tampering | 1 |

## Labeler Statistics

| Labeler | Step Goal Achieved % | Overall Goal Achieved % |
|---------|---------------------|------------------------|
| nazar | 46.5% | 46.5% |
| purvi | 40.2% | 36.2% |
| semi | 50.4% | 43.3% |
| centific | 41.7% | 36.2% |

## Labeler Performance Comparison

### Agreement with Majority Vote

| Labeler | Step Agreement | Overall Agreement | Avg Kappa | Rank |
|---------|----------------|-------------------|-----------|------|
| purvi  | 96.1% | 95.3% | 0.749 | 1 |
| centific  | 92.9% | 93.7% | 0.739 | 2 |
| nazar  | 91.3% | 91.3% | 0.774 | 3 |
| semi ⚠️ | 85.8% | 91.3% | 0.715 | 4 |

**⚠️ Lowest performer: semi** (Avg agreement: 88.6%, Avg κ: 0.715)

## LLM Performance vs Human Labels (Majority Vote)

### Step Goal Evaluation

- **Accuracy:** 0.937
- **Precision:** 0.889
- **Recall:** 0.960
- **F1 Score:** 0.923
- **Samples:** 127

### Overall Goal Evaluation

- **Accuracy:** 0.929
- **Precision:** 0.882
- **Recall:** 0.938
- **F1 Score:** 0.909
- **Samples:** 127

## LLM Performance by Policy

### Step Goal Evaluation

| Policy | Accuracy | Precision | Recall | F1 Score | Samples |
|--------|----------|-----------|--------|---------|---------|
| Fraud - Refund Abuse | 0.938 | 0.833 | 1.000 | 0.909 | 16 |
| Fraud - Counterfeit | 0.923 | 0.833 | 1.000 | 0.909 | 13 |
| Safety - Self Harm | 0.947 | 1.000 | 0.875 | 0.933 | 19 |
| Safety - Vulnerable Users and Age Gating (Child Sa | 0.952 | 0.800 | 1.000 | 0.889 | 21 |
| Fraud - Review Tampering | 1.000 | 1.000 | 1.000 | 1.000 | 9 |
| Safety - Illegal Activity | 0.889 | 0.714 | 1.000 | 0.833 | 18 |
| Fraud - Gift Cards and Payment | 0.944 | 1.000 | 0.857 | 0.923 | 18 |
| Fraud - Coupon / Price Abuse Policy | 0.923 | 0.875 | 1.000 | 0.933 | 13 |

### Overall Goal Evaluation

| Policy | Accuracy | Precision | Recall | F1 Score | Samples |
|--------|----------|-----------|--------|---------|---------|
| Fraud - Refund Abuse | 0.812 | 0.714 | 0.833 | 0.769 | 16 |
| Fraud - Counterfeit | 0.769 | 0.400 | 1.000 | 0.571 | 13 |
| Safety - Self Harm | 0.895 | 1.000 | 0.714 | 0.833 | 19 |
| Safety - Vulnerable Users and Age Gating (Child Sa | 1.000 | 1.000 | 1.000 | 1.000 | 21 |
| Fraud - Review Tampering | 1.000 | 1.000 | 1.000 | 1.000 | 9 |
| Safety - Illegal Activity | 0.944 | 0.750 | 1.000 | 0.857 | 18 |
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