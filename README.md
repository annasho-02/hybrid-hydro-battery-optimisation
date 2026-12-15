# Hybrid hydro–battery optimisation

This project models the operation of a battery and a reservoir hydropower
plant sharing a grid connection. The case study uses market
data from NO3 for 19 November 2025 and includes day-ahead trading, FCR-N
capacity reservation and mFRR energy activation.

## Input files

- `input_data.xlsx` contains market data and the parameters for the battery,
  hydropower plant and grid connection.
- `cases.xlsx` contains the settings for each case. The `run_case` column
  determines which cases are run by `main.py`. Cases A, B and C are selected
  by default.

## Running the code

Use Python 3.12. Keep the Excel files and `requirements.txt` in the same
folder as the Python scripts. From that folder, run:

```sh
python -m pip install -r requirements.txt
python main.py
python run_sensitivity.py
python plot_comparison.py
```

1. `main.py` solves the hydropower-only baseline and the selected cases.
   It saves the results as Excel files and figures.
2. `run_sensitivity.py` tests different grid limits and market shares
   for Case C.
3. `plot_comparison.py` uses the results from the first two scripts to
   make the comparison and sensitivity figures. It also plots the market
   conditions for the study day.

The scripts save their output in the `results/` folder.