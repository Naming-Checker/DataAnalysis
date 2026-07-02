## API Example

```python
from namecheck import NamingChecker

nc = NamingChecker.load("configs/default.yaml")        # load the models

hits = nc.search("Arkline", mktu=[9, 42], top_n=200)   # -> list[Match]
res  = nc.compare("PROBI", "PROBIMAX")                 # -> CompareResult(score_pct, breakdown)
```

## Model Pipeline

```Shell
# 0. Set up the environment
# (On Windows, use PYTHONUTF8=1 or run Python with -X utf8)
py -3.10 -m venv .venv && .venv\Scripts\pip install -r requirements.txt

# 1. Convert the dump to Parquet
# (Streaming mode, no PostgreSQL required; ~20 min for a 26.7 GB dump)
python -X utf8 scripts/parse_dump.py --dump <DUMP_PATH>

# 2. Generate stopword candidates
# (Review and edit resources/stopwords_goods.txt manually)
python -X utf8 scripts/build_stopwords.py

# 3. Build the alias table
python -X utf8 scripts/build_aliases.py

# 4. Build the search index (time-heavy)
python -X utf8 scripts/build_index.py --device cuda
```
