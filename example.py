from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[0] / "src"))

from namecheck import NamingChecker

nc = NamingChecker.load("configs/default.yaml")
hits = nc.search("Arkline", mktu=[9, 42], top_n=200)
res = nc.compare("PROBI", "PROBIMAX")

print(hits)
print(res)
