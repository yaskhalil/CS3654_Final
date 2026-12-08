# python3 -m backend.metrics.elastic_net_plot
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Top 10 features by size of effect
coefs = pd.read_csv("reports/elastic_net_coefs.csv", index_col=0)["coef"]
top = coefs[coefs.abs().nlargest(10).index].sort_values()

sns.barplot(x=top.values, y=top.index, color="gray")
plt.title("Elastic Net: what adds or removes delay minutes")
plt.xlabel("Coefficient (minutes per 1 std of feature)")
plt.ylabel("")
plt.tight_layout()
plt.savefig("backend/metrics/figures/elastic_net_coefs.png")
plt.show()