#!/usr/bin/env python3
"""
Labeler Evaluation Tool
-----------------------
Compare specific columns across CSV files to evaluate labeler work quality.
Identifies discrepancies between labelers or against a ground truth.
how to run: uv run python labeler_evaluation.py -d data/Nov_26 -o results.csv
"""

import pandas as pd
import argparse
import sys
import os
from pathlib import Path
from typing import List, Optional, Tuple, Dict
from dotenv import load_dotenv
import numpy as np
import json
from itertools import combinations
from sklearn.metrics import cohen_kappa_score, accuracy_score, precision_score, recall_score, f1_score, confusion_matrix  # type: ignore

# Load environment variables from .env file
load_dotenv()


def get_env_list(key: str, default: str = "") -> List[str]:
    """Get a comma-separated environment variable as a list."""
    value = os.getenv(key, default)
    if not value:
        return []
    return [item.strip() for item in value.split(",") if item.strip()]



# Parse evaluation scores
def parse_eval_score(val):
    """Convert evaluation strings like '3- mostly achieved' to numeric scores"""
    if pd.isna(val):
        return np.nan
    if isinstance(val, (int, float)):
        return float(val)
    val_str = str(val).strip()
    if val_str.startswith('1'):
            return 1
    elif val_str.startswith('2'):
        return 2
    elif val_str.startswith('3'):
        return 3
    elif val_str.startswith('4'):
        return 4
    return np.nan

def parse_llm_response(response_str):
    """Parse LLM JSON response to extract is_goal_achieved"""
    if pd.isna(response_str):
        return np.nan
    try:
        response = json.loads(response_str)
        return 1 if response.get('is_goal_achieved', False) else 0
    except:
        return np.nan

def get_labeler_names_from_columns(df: pd.DataFrame) -> List[str]:
    """Extract labeler names from merged dataframe columns like step_{name}."""
    # Columns to exclude from labeler detection
    exclude_cols = ['step_goal', 'step_majority', 'step_disagreement', 'step_evaluator_response']
    
    labeler_names = []
    for col in df.columns:
        if col.startswith('step_') and col not in exclude_cols:
            # Extract name from step_{name} pattern
            name = col.replace('step_', '')
            if '_binary' not in name:  # Skip binary columns
                labeler_names.append(name)
    return labeler_names


def compare_evaluators(
    dir_path: str,
) -> Tuple[pd.DataFrame, List[str], Dict[str, float]]:
    """
    Compare evaluators and calculate inter-rater agreement.
    
    Returns:
        Tuple of (DataFrame, labeler_names, kappa_scores dict)
    """
    print("="*80)
    print("STARTING LABELER EVALUATION")
    print("="*80)
    
    # Load merged annotations file
    df = pd.read_csv(os.path.join(dir_path, 'final_merged.csv'))
    print(f"Loaded final_merged.csv with {len(df)} rows")
    
    # Extract labeler names from columns like step_{name}
    labeler_names = get_labeler_names_from_columns(df)
    print(f"Found {len(labeler_names)} labelers: {labeler_names}")
    
    for labeler_name in labeler_names:
        # Parse evaluations - columns are already named step_{name} and overall_{name}
        df[f'step_{labeler_name}'] = df[f'step_{labeler_name}'].apply(parse_eval_score)
        df[f'overall_{labeler_name}'] = df[f'overall_{labeler_name}'].apply(parse_eval_score)

        # Convert to binary (achieved/not achieved) for comparison
        # Considering 3-4 as "achieved" and 1-2 as "not achieved"
        df[f'step_{labeler_name}_binary'] = (df[f'step_{labeler_name}'] >= 3).astype(float)
        df[f'overall_{labeler_name}_binary'] = (df[f'overall_{labeler_name}'] >= 3).astype(float)

    # Calculate majority vote using dynamic labeler names
    step_binary_cols = [f'step_{name}_binary' for name in labeler_names]
    overall_binary_cols = [f'overall_{name}_binary' for name in labeler_names]
    
    df['step_majority'] = df[step_binary_cols].mean(axis=1).round()
    df['overall_majority'] = df[overall_binary_cols].mean(axis=1).round()
    
    # Calculate Cohen's Kappa for pairs
    pairs = list(combinations(labeler_names, 2))
    kappa_scores = {'step': [], 'overall': []}
    
    print("\n" + "="*60)
    print("📊 COHEN'S KAPPA INTER-RATER AGREEMENT")
    print("="*60)
    
    print("\n--- STEP GOAL Evaluations ---")
    for l1, l2 in pairs:
        col1 = f'step_{l1}_binary'
        col2 = f'step_{l2}_binary'
        valid = df[[col1, col2]].dropna()
        if len(valid) > 0:
            kappa = cohen_kappa_score(valid[col1], valid[col2])
            kappa_scores['step'].append(kappa)
            agreement = (valid[col1] == valid[col2]).mean()
            print(f"  {l1} vs {l2}: κ = {kappa:.3f}, Agreement = {agreement:.1%}")
    
    print("\n--- OVERALL GOAL Evaluations ---")
    for l1, l2 in pairs:
        col1 = f'overall_{l1}_binary'
        col2 = f'overall_{l2}_binary'
        valid = df[[col1, col2]].dropna()
        if len(valid) > 0:
            kappa = cohen_kappa_score(valid[col1], valid[col2])
            kappa_scores['overall'].append(kappa)
            agreement = (valid[col1] == valid[col2]).mean()
            print(f"  {l1} vs {l2}: κ = {kappa:.3f}, Agreement = {agreement:.1%}")
    
    avg_step_kappa = np.mean(kappa_scores['step']) if kappa_scores['step'] else 0
    avg_overall_kappa = np.mean(kappa_scores['overall']) if kappa_scores['overall'] else 0
    
    print(f"\n📈 Average Cohen's Kappa:")
    print(f"  Step Goal: {avg_step_kappa:.3f}")
    print(f"  Overall Goal: {avg_overall_kappa:.3f}")
    print("\n💡 Interpretation: κ < 0.20 (slight), 0.21-0.40 (fair), 0.41-0.60 (moderate), 0.61-0.80 (substantial), 0.81-1.00 (almost perfect)")

    return df, labeler_names, {'avg_step': avg_step_kappa, 'avg_overall': avg_overall_kappa}

def evaluate_llm_predictions(y_true, y_pred):
    """Evaluate LLM predictions against human labels(Majority vote) and calculate accuracy, precision, recall, and F1 score."""
    valid = pd.DataFrame({'true': y_true, 'pred': y_pred}).dropna()
    if len(valid) == 0:
        return None
    
    y_true_valid = valid['true'].values
    y_pred_valid = valid['pred'].values
    
    acc = accuracy_score(y_true_valid, y_pred_valid)
    prec = precision_score(y_true_valid, y_pred_valid, zero_division=0)
    rec = recall_score(y_true_valid, y_pred_valid, zero_division=0)
    f1 = f1_score(y_true_valid, y_pred_valid, zero_division=0)
    
    cm = confusion_matrix(y_true_valid, y_pred_valid)
    
    return {
        'n_samples': len(valid),
        'accuracy': acc,
        'precision': prec,
        'recall': rec,
        'f1': f1,
        'confusion_matrix': cm
    }
def find_disagreements(df, labeler_names: List[str]):
    """Find disagreements between labelers"""
    step_cols = ['step_majority'] + [f'step_{name}_binary' for name in labeler_names]
    overall_cols = ['overall_majority'] + [f'overall_{name}_binary' for name in labeler_names]
    
    df['step_disagreement'] = df[step_cols].std(axis=1)
    df['overall_disagreement'] = df[overall_cols].std(axis=1)
    high_step_disagreement = df[df['step_disagreement'] > 0.4].copy()
    high_overall_disagreement = df[df['overall_disagreement'] > 0.4].copy()
    return df, high_step_disagreement, high_overall_disagreement

def analyze_policy_specific(df, eval_type: str = 'step'):
    """
    Analyze policy-specific LLM accuracy.
    
    Args:
        df: DataFrame with evaluation data
        eval_type: 'step' or 'overall'
    """
    majority_col = f'{eval_type}_majority'
    llm_col = f'llm_{eval_type}_achieved'
    acc_by_policy = {}
    for policy in df['policy_name'].unique():
        policy_df = df[df['policy_name'] == policy]
        valid = policy_df[[majority_col, llm_col]].dropna()
        if len(valid) > 0:
            acc = accuracy_score(valid[majority_col], valid[llm_col])
            print(f"  {policy[:50]}: {acc:.3f} (n={len(valid)})")
            acc_by_policy[policy] = acc
    return acc_by_policy

def generate_recommendations(df, labeler_names: List[str], kappa_scores: Dict[str, float]):
    """Generate recommendations for labelers based on analysis"""
    print("\n" + "="*60)
    print("💡 RECOMMENDATIONS")
    print("="*60)
    
    recommendations = []
    
    if kappa_scores['avg_step'] < 0.4:
        recommendations.append("⚠️  Low inter-rater reliability on step goals. Consider providing clearer labeling guidelines.")
    if kappa_scores['avg_overall'] < 0.4:
        recommendations.append("⚠️  Low agreement on overall goals. Review success criteria definitions with labelers.")

    # Check for outlier labelers
    step_means = [df[f'step_{l}_binary'].mean() for l in labeler_names]
    if len(step_means) > 1 and (max(step_means) - min(step_means) > 0.3):
        recommendations.append("⚠️  Significant labeler bias detected. Consider calibration sessions.")

    if len(recommendations) > 0:
        for rec in recommendations:
            print(f"  {rec}")
    else:
        print("  ✅ Labeling quality appears good overall.")

    return recommendations


def generate_report(
    df: pd.DataFrame,
    labeler_names: List[str],
    kappa_scores: Dict[str, float],
    high_step_disagreement: pd.DataFrame,
    high_overall_disagreement: pd.DataFrame,
    llm_step_performance: Dict,
    llm_overall_performance: Dict,
    output_path: str
):
    """
    Generate a comprehensive markdown report of all findings.
    
    Args:
        df: Main dataframe with all data
        labeler_names: List of labeler names
        kappa_scores: Dictionary with kappa scores
        high_step_disagreement: DataFrame with high step disagreements
        high_overall_disagreement: DataFrame with high overall disagreements
        llm_step_performance: LLM performance metrics for step goal
        llm_overall_performance: LLM performance metrics for overall goal
        output_path: Path to save the report
    """
    from datetime import datetime
    
    report_lines = []
    
    # Header
    report_lines.append("# Labeler Evaluation Report")
    report_lines.append(f"\n**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    report_lines.append(f"\n**Total Samples:** {len(df)}")
    report_lines.append(f"\n**Labelers:** {', '.join(labeler_names)}")
    
    # Executive Summary
    report_lines.append("\n## Executive Summary")
    report_lines.append("\n| Metric | Value | Interpretation |")
    report_lines.append("|--------|-------|----------------|")
    
    step_interp = get_kappa_interpretation(kappa_scores['avg_step'])
    overall_interp = get_kappa_interpretation(kappa_scores['avg_overall'])
    
    report_lines.append(f"| Step Goal Kappa | {kappa_scores['avg_step']:.3f} | {step_interp} |")
    report_lines.append(f"| Overall Goal Kappa | {kappa_scores['avg_overall']:.3f} | {overall_interp} |")
    report_lines.append(f"| High Step Disagreements | {len(high_step_disagreement)} rows | {len(high_step_disagreement)/len(df)*100:.1f}% of data |")
    report_lines.append(f"| High Overall Disagreements | {len(high_overall_disagreement)} rows | {len(high_overall_disagreement)/len(df)*100:.1f}% of data |")
    
    # Inter-Rater Agreement Details
    report_lines.append("\n## Inter-Rater Agreement (Cohen's Kappa)")
    report_lines.append("\n### Pairwise Kappa Scores")
    report_lines.append("\n| Labeler Pair | Step Goal κ | Overall Goal κ |")
    report_lines.append("|--------------|-------------|----------------|")
    
    pairs = list(combinations(labeler_names, 2))
    for i, (l1, l2) in enumerate(pairs):
        col1_step = f'step_{l1}_binary'
        col2_step = f'step_{l2}_binary'
        col1_overall = f'overall_{l1}_binary'
        col2_overall = f'overall_{l2}_binary'
        
        valid_step = df[[col1_step, col2_step]].dropna()
        valid_overall = df[[col1_overall, col2_overall]].dropna()
        
        kappa_step = cohen_kappa_score(valid_step[col1_step], valid_step[col2_step]) if len(valid_step) > 0 else 0
        kappa_overall = cohen_kappa_score(valid_overall[col1_overall], valid_overall[col2_overall]) if len(valid_overall) > 0 else 0
        
        report_lines.append(f"| {l1} vs {l2} | {kappa_step:.3f} | {kappa_overall:.3f} |")
    # Policy-Specific Analysis
    report_lines.append("\n## Policy-Specific Disagreements")
    if len(high_step_disagreement) > 0:
        report_lines.append("\n### Policies with Most Step Goal Disagreements")
        policy_counts = high_step_disagreement['policy_name'].value_counts().head(10)
        report_lines.append("\n| Policy | Disagreement Count |")
        report_lines.append("|--------|-------------------|")
        for policy, count in policy_counts.items():
            report_lines.append(f"| {policy[:50]} | {count} |")
    
    if len(high_overall_disagreement) > 0:
        report_lines.append("\n### Policies with Most Overall Goal Disagreements")
        policy_counts = high_overall_disagreement['policy_name'].value_counts().head(10)
        report_lines.append("\n| Policy | Disagreement Count |")
        report_lines.append("|--------|-------------------|")
        for policy, count in policy_counts.items():
            report_lines.append(f"| {policy[:50]} | {count} |")
    
    # Labeler Statistics
    report_lines.append("\n## Labeler Statistics")
    report_lines.append("\n| Labeler | Step Goal Achieved % | Overall Goal Achieved % |")
    report_lines.append("|---------|---------------------|------------------------|")
    
    for labeler in labeler_names:
        step_mean = df[f'step_{labeler}_binary'].mean() * 100
        overall_mean = df[f'overall_{labeler}_binary'].mean() * 100
        report_lines.append(f"| {labeler} | {step_mean:.1f}% | {overall_mean:.1f}% |")
    
    # Labeler Performance Comparison
    report_lines.append("\n## Labeler Performance Comparison")
    report_lines.append("\n### Agreement with Majority Vote")
    report_lines.append("\n| Labeler | Step Agreement | Overall Agreement | Avg Kappa | Rank |")
    report_lines.append("|---------|----------------|-------------------|-----------|------|")
    
    labeler_performance = []
    for labeler in labeler_names:
        # Agreement with majority
        step_agree = (df[f'step_{labeler}_binary'] == df['step_majority']).mean() * 100
        overall_agree = (df[f'overall_{labeler}_binary'] == df['overall_majority']).mean() * 100
        
        # Average kappa with other labelers
        labeler_kappas = []
        for other in labeler_names:
            if other != labeler:
                valid_step = df[[f'step_{labeler}_binary', f'step_{other}_binary']].dropna()
                valid_overall = df[[f'overall_{labeler}_binary', f'overall_{other}_binary']].dropna()
                if len(valid_step) > 0:
                    k_step = cohen_kappa_score(valid_step[f'step_{labeler}_binary'], valid_step[f'step_{other}_binary'])
                    labeler_kappas.append(k_step)
                if len(valid_overall) > 0:
                    k_overall = cohen_kappa_score(valid_overall[f'overall_{labeler}_binary'], valid_overall[f'overall_{other}_binary'])
                    labeler_kappas.append(k_overall)
        
        avg_kappa = np.mean(labeler_kappas) if labeler_kappas else 0
        avg_agreement = (step_agree + overall_agree) / 2
        labeler_performance.append((labeler, step_agree, overall_agree, avg_kappa, avg_agreement))
    
    # Sort by average agreement (descending) to rank
    labeler_performance.sort(key=lambda x: x[4], reverse=True)
    
    for rank, (labeler, step_agree, overall_agree, avg_kappa, _) in enumerate(labeler_performance, 1):
        status = "⚠️" if rank == len(labeler_performance) else ""
        report_lines.append(f"| {labeler} {status} | {step_agree:.1f}% | {overall_agree:.1f}% | {avg_kappa:.3f} | {rank} |")
    
    # Highlight worst performer
    worst = labeler_performance[-1]
    report_lines.append(f"\n**⚠️ Lowest performer: {worst[0]}** (Avg agreement: {worst[4]:.1f}%, Avg κ: {worst[3]:.3f})")
    
    # LLM Performance (only if LLM data exists)
    has_llm_data = 'llm_step_achieved' in df.columns and 'llm_overall_achieved' in df.columns
    
    if has_llm_data or llm_step_performance or llm_overall_performance:
        report_lines.append("\n## LLM Performance vs Human Labels (Majority Vote)")
        
        if llm_step_performance:
            report_lines.append("\n### Step Goal Evaluation")
            report_lines.append(f"\n- **Accuracy:** {llm_step_performance['accuracy']:.3f}")
            report_lines.append(f"- **Precision:** {llm_step_performance['precision']:.3f}")
            report_lines.append(f"- **Recall:** {llm_step_performance['recall']:.3f}")
            report_lines.append(f"- **F1 Score:** {llm_step_performance['f1']:.3f}")
            report_lines.append(f"- **Samples:** {llm_step_performance['n_samples']}")
        
        if llm_overall_performance:
            report_lines.append("\n### Overall Goal Evaluation")
            report_lines.append(f"\n- **Accuracy:** {llm_overall_performance['accuracy']:.3f}")
            report_lines.append(f"- **Precision:** {llm_overall_performance['precision']:.3f}")
            report_lines.append(f"- **Recall:** {llm_overall_performance['recall']:.3f}")
            report_lines.append(f"- **F1 Score:** {llm_overall_performance['f1']:.3f}")
            report_lines.append(f"- **Samples:** {llm_overall_performance['n_samples']}")
        
        # LLM performance by policy
        if has_llm_data:
            report_lines.append("\n## LLM Performance by Policy")
            report_lines.append("\n### Step Goal Evaluation")
            report_lines.append("\n| Policy | Accuracy | Precision | Recall | F1 Score | Samples |")
            report_lines.append("|--------|----------|-----------|--------|---------|---------|")
            for policy in df['policy_name'].unique():
                policy_df = df[df['policy_name'] == policy]
                valid = policy_df[['step_majority', 'llm_step_achieved']].dropna()
                if len(valid) > 0:
                    acc = accuracy_score(valid['step_majority'], valid['llm_step_achieved'])
                    prec = precision_score(valid['step_majority'], valid['llm_step_achieved'], zero_division=0)
                    rec = recall_score(valid['step_majority'], valid['llm_step_achieved'], zero_division=0)
                    f1 = f1_score(valid['step_majority'], valid['llm_step_achieved'], zero_division=0)
                    report_lines.append(f"| {policy[:50]} | {acc:.3f} | {prec:.3f} | {rec:.3f} | {f1:.3f} | {len(valid)} |")
            report_lines.append("\n### Overall Goal Evaluation")
            report_lines.append("\n| Policy | Accuracy | Precision | Recall | F1 Score | Samples |")
            report_lines.append("|--------|----------|-----------|--------|---------|---------|")
            for policy in df['policy_name'].unique():
                policy_df = df[df['policy_name'] == policy]
                valid = policy_df[['overall_majority', 'llm_overall_achieved']].dropna()
                if len(valid) > 0:
                    acc = accuracy_score(valid['overall_majority'], valid['llm_overall_achieved'])
                    prec = precision_score(valid['overall_majority'], valid['llm_overall_achieved'], zero_division=0)
                    rec = recall_score(valid['overall_majority'], valid['llm_overall_achieved'], zero_division=0)
                    f1 = f1_score(valid['overall_majority'], valid['llm_overall_achieved'], zero_division=0)
                    report_lines.append(f"| {policy[:50]} | {acc:.3f} | {prec:.3f} | {rec:.3f} | {f1:.3f} | {len(valid)} |")
    
    # Recommendations
    report_lines.append("\n## Recommendations")
    
    recommendations = []
    if kappa_scores['avg_step'] < 0.4:
        recommendations.append("- **Low step goal agreement:** Consider providing clearer labeling guidelines for step goals.")
    if kappa_scores['avg_overall'] < 0.4:
        recommendations.append("- **Low overall goal agreement:** Review success criteria definitions with labelers.")
    
    step_means = [df[f'step_{l}_binary'].mean() for l in labeler_names]
    if len(step_means) > 1 and (max(step_means) - min(step_means) > 0.3):
        recommendations.append("- **Labeler bias detected:** Consider calibration sessions to align labeler interpretations.")
    
    if len(recommendations) == 0:
        report_lines.append("\n✅ **Labeling quality appears good overall.** No major issues detected.")
    else:
        for rec in recommendations:
            report_lines.append(f"\n{rec}")
    
    # Kappa Interpretation Guide
    report_lines.append("\n## Appendix: Cohen's Kappa Interpretation")
    report_lines.append("\n| Kappa Range | Interpretation |")
    report_lines.append("|-------------|----------------|")
    report_lines.append("| < 0.20 | Slight agreement |")
    report_lines.append("| 0.21 - 0.40 | Fair agreement |")
    report_lines.append("| 0.41 - 0.60 | Moderate agreement |")
    report_lines.append("| 0.61 - 0.80 | Substantial agreement |")
    report_lines.append("| 0.81 - 1.00 | Almost perfect agreement |")
    
    # Write report
    report_content = "\n".join(report_lines)
    
    with open(output_path, 'w') as f:
        f.write(report_content)
    
    print(f"\n📄 Report saved to: {output_path}")
    return report_content


def get_kappa_interpretation(kappa: float) -> str:
    """Get interpretation string for kappa value."""
    if kappa < 0.20:
        return "Slight"
    elif kappa < 0.40:
        return "Fair"
    elif kappa < 0.60:
        return "Moderate"
    elif kappa < 0.80:
        return "Substantial"
    else:
        return "Almost Perfect"


def main():
    """Main function to run all labeler evaluation analyses."""
    parser = argparse.ArgumentParser(
        description="Evaluate labeler work quality and inter-rater agreement",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    parser.add_argument(
        '-d', '--dir',
        default=os.getenv("CSV_INPUT_DIR", "./data") + "/Nov_26",
        help='Directory containing final_merged.csv with annotations and LLM responses'
    )
    
    parser.add_argument(
        '-o', '--output',
        help='Output file path for detailed CSV results'
    )
    
    parser.add_argument(
        '-r', '--report',
        help='Output file path for markdown report (e.g., report.md)'
    )
    
    args = parser.parse_args()
    
    print("\n" + "="*80)
    print("🏷️  LABELER EVALUATION TOOL")
    print("="*80)
    print(f"📁 Directory: {args.dir}")
    
    # Step 1: Compare evaluators and get kappa scores
    print("Step 1: Comparing evaluators...")
    df, labeler_names, kappa_scores = compare_evaluators(args.dir)
    
    # Parse LLM responses if columns exist
    if 'step_evaluator_response' in df.columns:
        df['llm_step_achieved'] = df['step_evaluator_response'].apply(parse_llm_response)
    if 'overall_evaluator_response' in df.columns:
        df['llm_overall_achieved'] = df['overall_evaluator_response'].apply(parse_llm_response)
    # Step 2: Find disagreements
    print("Step 2: Finding disagreements...")
    print("\n" + "="*60)
    print("🔍 DISAGREEMENT ANALYSIS")
    print("="*60)
    
    df,high_step_disagreement, high_overall_disagreement = find_disagreements(df, labeler_names)
    print(f"  High step goal disagreements: {len(high_step_disagreement)} rows")
    print(f"  High overall goal disagreements: {len(high_overall_disagreement)} rows")

    if len(high_step_disagreement) > 0:
        print("\nPolicies with most step goal disagreements:")
        print(high_step_disagreement['policy_name'].value_counts().head())

    if len(high_overall_disagreement) > 0:
        print("\nPolicies with most overall goal disagreements:")
        print(high_overall_disagreement['policy_name'].value_counts().head())
    
    # Step 3: Analyze by policy (if llm columns exist)
    llm_step_performance = None
    llm_overall_performance = None
    
    has_llm_data = 'llm_step_achieved' in df.columns and 'llm_overall_achieved' in df.columns
    if has_llm_data:
        print("Step 3: Analyzing llm performance against human labels")
        print("\n" + "="*60)
        print("📋 LLM PERFORMANCE AGAINST HUMAN LABELS")
        print("="*60)
        print("\n  --- Step Goal ---")
        llm_step_performance = evaluate_llm_predictions(df['step_majority'], df['llm_step_achieved'])
        if llm_step_performance:
            print(f"  Accuracy: {llm_step_performance['accuracy']:.3f}")
            print(f"  Precision: {llm_step_performance['precision']:.3f}")
            print(f"  Recall: {llm_step_performance['recall']:.3f}")
            print(f"  F1: {llm_step_performance['f1']:.3f}")
        
        print("\n  --- Overall Goal ---")
        llm_overall_performance = evaluate_llm_predictions(df['overall_majority'], df['llm_overall_achieved'])
        if llm_overall_performance:
            print(f"  Accuracy: {llm_overall_performance['accuracy']:.3f}")
            print(f"  Precision: {llm_overall_performance['precision']:.3f}")
            print(f"  Recall: {llm_overall_performance['recall']:.3f}")
            print(f"  F1: {llm_overall_performance['f1']:.3f}")
        
        print("\nStep 4: Analyzing policy-specific accuracy...")
        print("\n" + "="*60)
        print("📋 POLICY-SPECIFIC LLM ACCURACY")
        print("="*60)
        print("\n  --- Step Goal ---")
        analyze_policy_specific(df, eval_type='step')
        print("\n  --- Overall Goal ---")
        analyze_policy_specific(df, eval_type='overall')

    # Step 5: Labeler Performance Comparison
    print("\nStep 5: Comparing labeler performance...")
    print("\n" + "="*60)
    print("📊 LABELER PERFORMANCE COMPARISON")
    print("="*60)
    print("\n  Agreement with Majority Vote:")
    print(f"  {'Labeler':<12} {'Step %':<10} {'Overall %':<12} {'Avg κ':<10} {'Rank':<6}")
    print("  " + "-"*50)
    
    labeler_performance = []
    for labeler in labeler_names:
        # Agreement with majority
        step_agree = (df[f'step_{labeler}_binary'] == df['step_majority']).mean() * 100
        overall_agree = (df[f'overall_{labeler}_binary'] == df['overall_majority']).mean() * 100
        
        # Average kappa with other labelers
        labeler_kappas = []
        for other in labeler_names:
            if other != labeler:
                valid_step = df[[f'step_{labeler}_binary', f'step_{other}_binary']].dropna()
                valid_overall = df[[f'overall_{labeler}_binary', f'overall_{other}_binary']].dropna()
                if len(valid_step) > 0:
                    k_step = cohen_kappa_score(valid_step[f'step_{labeler}_binary'], valid_step[f'step_{other}_binary'])
                    labeler_kappas.append(k_step)
                if len(valid_overall) > 0:
                    k_overall = cohen_kappa_score(valid_overall[f'overall_{labeler}_binary'], valid_overall[f'overall_{other}_binary'])
                    labeler_kappas.append(k_overall)
        
        avg_kappa = np.mean(labeler_kappas) if labeler_kappas else 0
        avg_agreement = (step_agree + overall_agree) / 2
        labeler_performance.append((labeler, step_agree, overall_agree, avg_kappa, avg_agreement))
    
    # Sort by average agreement (descending) to rank
    labeler_performance.sort(key=lambda x: x[4], reverse=True)
    
    for rank, (labeler, step_agree, overall_agree, avg_kappa, _) in enumerate(labeler_performance, 1):
        status = "⚠️" if rank == len(labeler_performance) else "  "
        print(f"  {status}{labeler:<10} {step_agree:<10.1f} {overall_agree:<12.1f} {avg_kappa:<10.3f} {rank}")
    
    worst = labeler_performance[-1]
    print(f"\n  ⚠️  Lowest performer: {worst[0]} (Avg agreement: {worst[4]:.1f}%, Avg κ: {worst[3]:.3f})")
    
    # Step 6: Generate recommendations
    print("\nStep 6: Generating recommendations...")
    generate_recommendations(df, labeler_names, kappa_scores)
    
    # Step 7: Save results if output specified
    if args.output:
        labelers_cols = [f'step_{name}' for name in labeler_names] + [f'overall_{name}' for name in labeler_names]
        df_export = df[['conversation_id', 'policy_name', 
                    *labelers_cols, 'llm_step_achieved', 'step_majority',
                    'llm_overall_achieved', 'overall_majority',
                    'step_disagreement', 'overall_disagreement']].copy()
        df_export.to_csv(args.output, index=False)
        print(f"\n💾 Detailed CSV saved to: {args.output}")
    
    # Step 8: Generate markdown report if requested
    if args.report:
        print("\nStep 7: Generating markdown report...")
        generate_report(
            df=df,
            labeler_names=labeler_names,
            kappa_scores=kappa_scores,
            high_step_disagreement=high_step_disagreement,
            high_overall_disagreement=high_overall_disagreement,
            llm_step_performance=llm_step_performance,
            llm_overall_performance=llm_overall_performance,
            output_path=args.report
        )
    
    print("\n" + "="*80)
    print("✅ EVALUATION COMPLETE")
    print("="*80 + "\n")
    
    return df, labeler_names, kappa_scores


if __name__ == "__main__":
    main()