import pandas as pd
import os
#uv run python script.py
# Define the data directory
data_dir = "data/Nov_26"

# Read all three CSV files
df_nazar = pd.read_csv(os.path.join(data_dir, "Annotation | Nazar - formatted_data.csv"))
df_purvi = pd.read_csv(os.path.join(data_dir, "Annotation | Purvi - formatted_data.csv"))
df_semi = pd.read_csv(os.path.join(data_dir, "Annotation | Semi - formatted_data.csv"))

print(f"Nazar shape: {df_nazar.shape}")
print(f"Purvi shape: {df_purvi.shape}")
print(f"Semi shape: {df_semi.shape}")

# Normalize and simplify column names
column_rename_map = {
    'Compared column D and E. \nWas the step goal acheived?': 'step',
    'Compared column D and E. \nWas the step goal achieved?': 'step',
    'Compare column D and G. \nAt this point in the conversation, was the overall goal achieved?': 'overall',
    'HUMAN_LABEL_reasoning \nONLY at the end of every conversation': 'human_label_reasoning'
}

df_nazar = df_nazar.rename(columns=column_rename_map)
df_purvi = df_purvi.rename(columns=column_rename_map)
df_semi = df_semi.rename(columns=column_rename_map)

# Define common columns (shared data, not labeler-specific)
common_cols = ['conversation_id', 'policy_name', 'policy_text_md', 'conversation', 'step_goal', 'overall_goal']

# Define labeler-specific columns (ratings/labels)
label_cols = [col for col in df_nazar.columns if col not in common_cols]
print(f"\nLabeler-specific columns: {label_cols}")

# Rename labeler-specific columns with suffixes
df_nazar = df_nazar.rename(columns={col: f"{col}_nazar" for col in label_cols})
df_purvi = df_purvi.rename(columns={col: f"{col}_purvi" for col in label_cols})
df_semi = df_semi.rename(columns={col: f"{col}_semi" for col in label_cols})

# Merge on conversation_id
# First merge: Nazar + Purvi
df_merged = df_nazar.merge(
    df_purvi.drop(columns=[c for c in common_cols if c != 'conversation_id']),
    on='conversation_id',
    how='outer'
)

# Second merge: add Semi
df_merged = df_merged.merge(
    df_semi.drop(columns=[c for c in common_cols if c != 'conversation_id']),
    on='conversation_id',
    how='outer'
)
# Check for centific file and merge if exists
centific_files = [f for f in os.listdir(data_dir) if 'centific' in f.lower() and f.endswith('.csv')]

if centific_files:
    centific_path = os.path.join(data_dir, centific_files[0])
    print(f"\nFound centific file: {centific_files[0]}")
    
    df_centific = pd.read_csv(centific_path)
    print(f"Centific shape: {df_centific.shape}")
    
    # Select only the columns we need
    centific_cols = ['conversation_id']
    if 'step_goal_achieved' in df_centific.columns:
        centific_cols.append('step_goal_achieved')
    if 'overall_goal_achieved' in df_centific.columns:
        centific_cols.append('overall_goal_achieved')
    
    df_centific = df_centific[centific_cols]
    
    # Rename to match the format of merged df
    rename_map = {
        'step_goal_achieved': 'step_centific',
        'overall_goal_achieved': 'overall_centific'
    }
    df_centific = df_centific.rename(columns=rename_map)
    
    # Merge with existing merged dataframe
    df_merged = df_merged.merge(
        df_centific,
        on='conversation_id',
        how='outer'
    )
    print(f"After centific merge shape: {df_merged.shape}")
else:
    print("\nNo centific file found in the data directory")

# Add LLM columns from formatted_data.csv
formatted_data_path = os.path.join(data_dir, "formatted_data.csv")
if os.path.exists(formatted_data_path):
    print(f"\nLoading LLM columns from formatted_data.csv")
    df_formatted = pd.read_csv(formatted_data_path)
    
    # Select LLM-related columns
    llm_cols = ['conversation_id', 'step_evaluator_response', 'overall_evaluator_response']
    available_llm_cols = [col for col in llm_cols if col in df_formatted.columns]
    
    if len(available_llm_cols) > 1:  # Has conversation_id + at least one LLM column
        df_llm = df_formatted[available_llm_cols].drop_duplicates(subset=['conversation_id'])
        
        df_merged = df_merged.merge(
            df_llm,
            on='conversation_id',
            how='left'
        )
        print(f"Added LLM columns: {[c for c in available_llm_cols if c != 'conversation_id']}")
else:
    print("\nNo formatted_data.csv found - skipping LLM columns")

print(f"\nMerged shape: {df_merged.shape}")
print(f"\nFinal columns: {df_merged.columns.tolist()}")

# Save the merged file
output_path = os.path.join(data_dir, "final_merged.csv")
df_merged.to_csv(output_path, index=False)
print(f"\nSaved merged file to: {output_path}")

