import pandas as pd
import os
import glob

def inspect_csv_files(data_dir="./data"):
    """Inspect all CSV files in the data directory"""
    csv_files = glob.glob(os.path.join(data_dir, "*.csv"))
    
    print(f"Found {len(csv_files)} CSV files:")
    
    for file_path in csv_files:
        print(f"\n--- {os.path.basename(file_path)} ---")
        try:
            # Try different encodings
            df = pd.read_csv(file_path, encoding='utf-8', nrows=5)
        except UnicodeDecodeError:
            try:
                df = pd.read_csv(file_path, encoding='latin-1', nrows=5)
            except:
                df = pd.read_csv(file_path, encoding='cp1252', nrows=5)
        
        print(f"Rows: {len(df)}")
        print(f"Columns: {list(df.columns)}")
        
        # Show first row as example
        if len(df) > 0:
            print("Sample row:")
            for col in df.columns:
                print(f"  {col}: {str(df.iloc[0][col])[:100]}...")

if __name__ == "__main__":
    inspect_csv_files()
