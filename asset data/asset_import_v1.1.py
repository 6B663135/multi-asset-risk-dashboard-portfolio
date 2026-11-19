import yfinance as yf
import pandas as pd
from pathlib import Path

# List of assets, each line corresponding to a category
# This list is an update on V1 to diversify further, given the AI stock re-evaluation
'''
Line 1: Semiconductors, Line 2: General Software
Line 3: AI-Centric Software, Line 4: Data Centers
Line 5: Energy & Utilities, Line 6: Aerospace & Defense
Line 7: Medical & Biotech
'''
assets = ["NVDA","AVGO","MU","AMD",
          "MSFT","CRWD","TEL","CDNS",
          "CRM","NET","NOW",
          "EQIX","VRT","ETN",
          "NEE","SO","SRE","FSLR",
          "LMT","GD","BA",
          "MRNA","CVS","LLY","NVO"]

# Historical data taken from January 1, 2020 to September 30, 2026
# Januaary 1 omitted as it is a holiday, so the start date is January 2, 2020
start_date = "2020-01-02"
end_date = "2026-09-30"

# Importing daily data
df = yf.download(assets, start=start_date, end=end_date, auto_adjust=True,progress=False)
# daily = df.xs("Close", axis=1, level=0)

prices = df["Close"]

# Re-arranging as per the list 'assets'
prices = prices.reindex(columns=assets)

# Keeping assets that have data from the start date
start_ts = pd.Timestamp(start_date)

valid = [ ticker for ticker in assets if ticker in prices.columns
         and prices[ticker].first_valid_index() is not None 
         and prices[ticker].first_valid_index() <= start_ts ]

omitted = [ ticker for ticker in assets if ticker not in valid ]

# Acquire prices and returns for the valid assets
daily_prices = prices[valid].copy()
returns = daily_prices.pct_change()

daily_prices.columns = [ ticker + "_Price" for ticker in daily_prices.columns ]
returns.columns = [ ticker + "_Return" for ticker in returns.columns ]

daily = pd.concat([daily_prices, returns], axis=1)

# Testing the code
print("Omitted:", omitted)

# Exporting to .CSV and .XLSX formats
output_dir = Path(__file__).resolve().parent

daily.to_csv(output_dir / "asset_prices_returns_v1.1.csv")
daily.to_excel(output_dir / "asset_prices_returns_v1.1.xlsx")
