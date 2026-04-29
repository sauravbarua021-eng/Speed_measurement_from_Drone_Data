import pandas as pd
import math

# ---- STEP 1: Load CSV safely ----
file_path = "0.raw_data.csv"
df = pd.read_csv(file_path, low_memory=False)

# Clean column names
df.columns = df.columns.str.strip().str.replace('"', '')

# ---- STEP 2: Identify columns ----
base_cols = df.columns[:8]
traj_cols = df.columns[8:]

block_size = 6
trajectory_data = []

# ---- STEP 3: Convert wide → long ----
for idx, row in df.iterrows():
    base_info = row[base_cols].to_dict()
    
    for i in range(0, len(traj_cols), block_size):
        block = traj_cols[i:i+block_size]
        
        if len(block) < block_size:
            continue
        
        values = row[block].values
        
        if pd.isnull(values).all():
            continue
        
        record = base_info.copy()
        record.update({
            "x [m]": values[0],
            "y [m]": values[1],
            "Speed [km/h]": values[2],
            "Tan. Acc. [m/s2]": values[3],
            "Lat. Acc. [m/s2]": values[4],
            "Time [s]": values[5]
        })
        
        trajectory_data.append(record)

# ---- STEP 4: Create dataframe ----
df_long = pd.DataFrame(trajectory_data)

# ---- STEP 5: Sort ----
df_long = df_long.sort_values(by=["Track ID", "Time [s]"])

# ---- STEP 6: Split into multiple sheets ----
output_file = "2.cross_test2_pivoted.xlsx"

max_rows = 1_000_000   # keep buffer below Excel limit
num_sheets = math.ceil(len(df_long) / max_rows)

with pd.ExcelWriter(output_file, engine='openpyxl') as writer:
    for i in range(num_sheets):
        start = i * max_rows
        end = (i + 1) * max_rows
        
        df_chunk = df_long.iloc[start:end]
        
        sheet_name = f"Sheet_{i+1}"
        df_chunk.to_excel(writer, sheet_name=sheet_name, index=False)

print(f"✅ Done! Saved into {num_sheets} sheets in {output_file}")