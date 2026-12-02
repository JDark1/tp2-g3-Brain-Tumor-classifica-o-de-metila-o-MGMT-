import sys; sys.path.insert(0, "src")
import numpy as np
from sklearn.metrics import roc_auc_score
from tp2.stats import safe_auc, delong_ci, delong_test, paired_bootstrap, holm
rng = np.random.default_rng(1); y = rng.integers(0, 2, 150); a = y * .8 + rng.normal(0, 1, 150); b = a + rng.normal(0, .8, 150)
assert abs(safe_auc(y, a) - roc_auc_score(y, a)) < 1e-12
assert abs(delong_ci(y, a)[0] - roc_auc_score(y, a)) < 1e-12
_, _, _, p = delong_test(y, a, b); _, _, _, pb = paired_bootstrap(y, a, b, 2000)
assert abs(p - pb) < 0.15, (p, pb)          # DeLong e bootstrap pareado concordam em ordem de grandeza
assert np.allclose(holm([.01, .04, .03]), [.03, .06, .06])
print("test_stats OK")
