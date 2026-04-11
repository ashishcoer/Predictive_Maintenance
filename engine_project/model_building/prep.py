# prep.py — Data preparation: load from HF, clean, engineer features, split, upload.

# for data manipulation
import pandas as pd
# for environment variable access
import os
# for stratified train-test splitting
from sklearn.model_selection import train_test_split
# for statistical validation of splits
from scipy.stats import ttest_ind
# for Hugging Face Hub authentication and file uploads
from huggingface_hub import HfApi

# Define constants for the dataset path on Hugging Face Hub.
# The API token is used for authentication to access and upload files.
api = HfApi(token=os.getenv('HF_TOKEN'))
DATASET_PATH = 'hf://datasets/Garg06/Predictive-Maintenance/engine_data.csv'

# Load the dataset from the specified Hugging Face path into a Pandas DataFrame.
df = pd.read_csv(DATASET_PATH)
df.columns = df.columns.str.strip()
print(f'Loaded: {df.shape}')

# Clean — drop any unnamed/index columns that may have been saved accidentally
cols_to_drop = [c for c in df.columns if 'unnamed' in c.lower()]
if cols_to_drop:
    df.drop(columns=cols_to_drop, inplace=True)
    print(f'Dropped columns: {cols_to_drop}')

# Remove duplicate rows if any exist
df.drop_duplicates(inplace=True)

# Validate data quality — assert no missing values
assert df.isnull().sum().sum() == 0, 'Unexpected missing values!'
print('Data quality checks passed.')

# Feature engineering — domain-informed composite features
eps = 1e-6  # small constant to avoid division by zero
df['pressure_ratio_fuel_coolant'] = df['Fuel pressure'] / (df['Coolant pressure'] + eps)    # Relative balance between fuel system pressure vs cooling system pressure
df['temp_delta_oil_coolant']      = df['lub oil temp'] - df['Coolant temp']                 # Temperature gap between lubrication and cooling systems
df['lub_pressure_per_rpm']        = (df['Lub oil pressure'] / (df['Engine rpm'] + eps)) * 1000  # Oil pressure relative to engine speed
df['coolant_pressure_per_rpm']    = (df['Coolant pressure'] / (df['Engine rpm'] + eps)) * 1000  # Measures cooling system performance relative to engine load
df['thermal_stress_index']        = (df['lub oil temp'] + df['Coolant temp']) / 2           # Overall average thermal load
df['pressure_diff_fuel_lub']      = df['Fuel pressure'] - df['Lub oil pressure']            # Gap between fuel system and lubrication system pressures
print(f'Engineered 6 new features. Shape: {df.shape}')

# Define the target variable
target_col = 'Engine Condition'
feature_cols = [c for c in df.columns if c != target_col]

# Perform a stratified split — try 90-10 first, fallback to 80-20.
# Each split is validated using independent t-tests across all features
# to ensure train and test distributions are statistically similar.
for ts in [0.10, 0.20]:
    train, test = train_test_split(df, test_size=ts, random_state=42, stratify=df[target_col])
    ok = all(ttest_ind(train[c], test[c], equal_var=False).pvalue > 0.05 for c in feature_cols)
    tag = f'{int((1-ts)*100)}-{int(ts*100)}'
    if ok:
        print(f'{tag} split passed t-tests.')
        break
    print(f'{tag} split had issues. Trying next...')

# Save the training and testing sets to CSV files
train.to_csv('train.csv', index=False)
test.to_csv('test.csv', index=False)

# Upload the generated CSV files (train/test splits) to the Hugging Face dataset repository
for f in ['train.csv', 'test.csv']:
    api.upload_file(path_or_fileobj=f, path_in_repo=f,
                    repo_id='Garg06/Predictive-Maintenance', repo_type='dataset')

print(f'Train: {len(train):,} | Test: {len(test):,} — uploaded to Hugging Face.')
