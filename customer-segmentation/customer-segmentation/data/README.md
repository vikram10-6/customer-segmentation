# Data folder

**The dataset is intentionally not included in this repository** (`.gitignore` excludes everything in `data/` except this file).

## Why
* The brief does not state where the data come from or under which licence it may be redistributed.
* It contains one row per credit-card customer with account-level financial behaviour. The `customer_id` values are random-looking strings (no names or contact details are present),
  but customer-level financial data should still be treated as confidential until the owner confirms that it may be published.
* (Unverified observation: the variable set resembles a widely circulated public credit-card dataset, but nothing in the brief confirms that this file is that dataset or what its licence is.)

## What to do
1. Obtain `Project1_dataset.csv` from the course materials (it has 8,500 rows and 18 columns, see `../DATA_DICTIONARY.md`).
2. Save it as **`data/customers.csv`** (an optional copy of the Excel version can be saved as `data/customers.xlsx`; the notebook then verifies that both files are identical).
3. Only if the lecturer / data owner confirms that redistribution is allowed, remove the `data/*` rule from `.gitignore`.

`outputs/customer_segments.csv` (customer id + assigned segment) is also excluded from Git for the same reason; the other output tables are aggregates and are safe to publish.
