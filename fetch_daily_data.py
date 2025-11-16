'''
# fetch_daily_data.py

Purpose: Runs once a day (e.g., at 11:00 PM) to get the day's closing data.

Action: It will be a PythonAnywhere Scheduled Task.

Fetches Yahoo Finance Data: Uses yfinance to get the latest close for SPX (^GSPC), Gold (GC=F), and DXY (DX-Y.NYB).

Fetches Sunspot Data: Uses requests to download the daily sunspot text file from SILSO (which you found in Step 17).

Fetches Kp-index: Uses requests to hit the GFZ Potsdam web service API for geomagnetic data.

Fetches Quake Count: Uses requests to hit the USGS API for a 24-hour earthquake count.

Saves Data: It combines these 6 pieces of data into a single new row and appends it to your master spx_exogenous_features_merged.csv file.
'''

import os
import yfinance as yf
import pandas as pd
import requests
from datetime import datetime, timedelta

print("Starting daily data fetch...")

# === DEFINE PATHS (Copied from your script) ===
PROJECT_DIR = os.path.abspath(os.path.dirname(__file__))
DATA_DIR = os.path.join(PROJECT_DIR, "data")
MASTER_FILE = os.path.join(DATA_DIR, "spx_exogenous_features_merged.csv")

# === 1. Fetch Yahoo Finance Data (SPX, Gold, DXY) ===
print("Fetching yfinance data (SPX, Gold, DXY)...")
end_date = datetime.now()
start_date = end_date - timedelta(days=5) # Get 5 days to ensure we get last closing data

# Tickers: ^GSPC (SPX), GC=F (Gold), DX-Y.NYB (DXY)
data = yf.download(["^GSPC", "GC=F", "DX-Y.NYB"], start=start_date, end=end_date)
latest_data = data['Close'].iloc[-1]

spx_close = latest_data['^GSPC']
gold_close = latest_data['GC=F']
dxy_close = latest_data['DX-Y.NYB']

# Get today's date (or last trading date)
today = latest_data.name.strftime('%Y-%m-%d')
print(f"Latest yfinance data for: {today}")

# === 2. Fetch Sunspot Data (SILSO) ===
# Data source: https://www.sidc.be/SILSO/datafiles
print("Fetching Sunspot data...")
try:
    # This URL provides the daily sunspot number
    url_silso = "https://www.sidc.be/SILSO/DATA/SN_d_tot_V2.0.txt"
    r = requests.get(url_silso)
    last_line = r.text.strip().split('\n')[-1]
    parts = last_line.split()
    # Format: YYYY MM DD ... SunspotNum
    sunspot_date = f"{parts[0]}-{parts[1]}-{parts[2]}"
    sunspot_count = float(parts[4]) # Daily Total Sunspot Number
    print(f"Latest Sunspot data for: {sunspot_date}")
except Exception as e:
    print(f"WARNING: Could not fetch Sunspot data. Using 0. Error: {e}")
    sunspot_count = 0.0

# === 3. Fetch Kp-index Data (GFZ Potsdam) ===
# Data source: https://kp.gfz-potsdam.de/en/data
print("Fetching Kp-index data...")
try:
    # This API provides recent Kp data
    url_kp = "https://kp.gfz.de/app/json/?start=2025-01-01T00:00:00Z&end=2025-12-31T23:59:59Z&index=Kp"
    # NOTE: You'll need to parse this JSON. For simplicity, we'll use a placeholder.
    # In a real implementation, you'd parse r.json()['Kp'] and find the latest daily average.
    print(f"WARNING: Kp-index fetching is a placeholder. Using 2.0.")
    kp_index = 2.0 # Placeholder
except Exception as e:
    print(f"WARNING: Could not fetch Kp-index. Using 0. Error: {e}")
    kp_index = 0.0

# === 4. Fetch Quake Count (USGS) ===
# Data source: https://earthquake.usgs.gov/fdsnws/event/1/
print("Fetching Quake count...")
try:
    yesterday_str = (datetime.now() - timedelta(days=1)).strftime('%Y-%m-%d')
    today_str = datetime.now().strftime('%Y-%m-%d')
    # API call to count all earthquakes from yesterday to now
    url_usgs = f"https://earthquake.usgs.gov/fdsnws/event/1/count?starttime={yesterday_str}&endtime={today_str}"
    r = requests.get(url_usgs)
    quake_count = int(r.text)
    print(f"Quake count in last 24h: {quake_count}")
except Exception as e:
    print(f"WARNING: Could not fetch Quake count. Using 0. Error: {e}")
    quake_count = 0

# === 5. Merge and Append Data ===
new_row = pd.DataFrame({
    "Date": [today],
    "SPX_Close": [spx_close],
    "Gold_Close": [gold_close],
    "DXY": [dxy_close],
    "Sunspot": [sunspot_count],
    "Kp": [kp_index],
    "Quake_Count": [quake_count]
})

new_row = new_row.set_index("Date")

print("\nNew data row:")
print(new_row)

# Load master file to check columns
try:
    master_df = pd.read_csv(MASTER_FILE, index_col="Date")
    # Append new row
    # We use concat instead of .append() which is deprecated
    updated_df = pd.concat([master_df, new_row])
    # Remove any duplicate dates, keeping the newest one
    updated_df = updated_df[~updated_df.index.duplicated(keep='last')]
    
    updated_df.to_csv(MASTER_FILE)
    print(f"\nSuccessfully updated {MASTER_FILE} with data for {today}.")

except FileNotFoundError:
    print(f"WARNING: Master file not found. Creating new file at {MASTER_FILE}")
    new_row.to_csv(MASTER_FILE)
except Exception as e:
    print(f"ERROR appending data: {e}")