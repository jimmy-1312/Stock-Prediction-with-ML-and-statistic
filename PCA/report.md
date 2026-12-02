# PCA-Based Grouping of Stock Returns

## 1. Principal component calculation
The analysis uses 1894 daily observations for 466 stocks, dated 2017-03-30 to 2024-10-08. The return for stock $j$ is $r_{tj}=P_{j,t+1}/P_{j,t}-1$. To compare stocks with different volatilities, each return is standardized using its sample mean $\bar r_j$ and standard deviation $s_j$:

$$z_{tj}=\frac{r_{tj}-\bar r_j}{s_j}.$$

Let $Z$ be the matrix of standardized returns, with $n$ observations and $p$ stocks. Its sample correlation matrix $S$ and eigendecomposition are

$$S=\frac{Z^\mathsf{T}Z}{n-1}=V\Lambda V^\mathsf{T},\qquad Sv_k=\lambda_kv_k,\quad\lambda_1\geq\cdots\geq\lambda_p.$$

The score for component $k$ on day $t$ is $u_{tk}=z_t^\mathsf{T}v_k$, and its share of total variance is $\lambda_k/\sum_{\ell=1}^{p}\lambda_\ell$. The first ten components explain **56.63%** of the standardized variance.

![Variance explained by the first ten principal components](graph_result/pca_variance.png)

## 2. Why PC1 is removed
PC1 explains **38.44%** of the standardized variance and shows an absolute correlation of **0.954** with the S&P 500 return. Because the correlation matrix gives equal weight to all 466 stocks, PC1 is not dominated by a few mega-cap companies; instead, it captures the overall market condition (systematic market-wide movement) shared across all stocks. Removing PC1 filters out this broad market effect, allowing the clustering algorithm to focus purely on sector-specific differences and group stocks by distinct market sectors.


![Absolute correlation of principal-component scores with the S&P 500](graph_result/pc_market_correlation.png)

## 3. Clustering method
Each stock is represented by its PC2–PC10 eigenvector entries, weighted by the square root of the corresponding eigenvalue and normalized to unit length:

$$a_{jk}=\sqrt{\lambda_k}v_{jk},\qquad x_{jk}=\frac{a_{jk}}{\sqrt{\sum_{\ell=2}^{10}a_{j\ell}^{2}}},\quad k=2,\ldots,10.$$

The weighting gives more influence to higher-variance components; normalization emphasizes the direction of each stock's nine-dimensional loading vector. K-means groups similar vectors by minimizing the within-cluster sum of squares:

$$\mathrm{WSS}=\sum_{g=1}^{K}\sum_{j\in C_g}\|x_j-\mu_g\|_2^2,$$

where $C_g$ is cluster $g$ and $\mu_g$ is its centroid. The analysis compares K = 5–15 using WSS and mean silhouette, which measures how close each stock is to its own cluster relative to the nearest other cluster. The highest diagnostic silhouette was **0.280** at K = 14. K = 11 was selected for the project; the final fit had a mean silhouette of **0.271**.

![WSS and silhouette diagnostics](graph_result/cluster_diagnostics.png)

The resulting groups are available in [stock_groups.json](output/stock_groups.json). They describe historical similarity, not guaranteed future correlation or investment performance.

**Timing caution:** The return dated 2024-10-08 uses the following day's close. If the backtest starts on that date, using the full sample to form the groups introduces look-ahead bias.

## 4. Group analysis

The following descriptions are informal interpretations based on the companies in each group, not formal sector classifications. The clusters were formed from return patterns, so they can contain stocks from several industries.

| Group | Stocks | Main theme | Examples |
|---:|---:|---|---|
| 1 | 30 | Energy and commodity-related businesses, including oil producers and oilfield services | XOM, CVX, COP, HAL, SLB |
| 2 | 71 | Technology and growth-oriented businesses, particularly software; also includes companies from other industries | MSFT, ADBE, CRM, NOW, VEEV |
| 3 | 45 | Financial businesses, particularly banks, insurers and asset managers | JPM, WFC, BAC, PRU, MS |
| 4 | 44 | Industrials, machinery and infrastructure-related businesses | CAT, DE, ETN, HON, UNP |
| 5 | 35 | Healthcare, including pharmaceuticals, medical devices and health insurers | ABBV, MRK, JNJ, MDT, UNH |
| 6 | 44 | Semiconductors and technology hardware | NVDA, AMD, INTC, AMAT, QCOM |
| 7 | 33 | Consumer staples and other relatively defensive businesses, including food, household products and telecommunications | PG, KO, GIS, WMT, VZ |
| 8 | 30 | Housing-related businesses, retail and transportation; a mixed group rather than a single sector | HD, LOW, DHI, LEN, UPS |
| 9 | 37 | Insurance and insurance brokerage, alongside business services and other industries | CB, PGR, AJG, AON, BRO |
| 10 | 50 | Utilities and real estate, including property and infrastructure REITs | DUK, NEE, SO, O, PLD |
| 11 | 47 | Travel, leisure and other consumer-facing businesses | UAL, DAL, CCL, MAR, BKNG |

These themes suggest that the method has captured some common industry-related return patterns, although industry alone does not explain every membership. For example, Group 3 has the highest mean within-group raw return correlation (0.641), while Group 8 has the lowest mean silhouette (0.118), suggesting less distinct separation in the PCA-based clustering space. These figures are descriptive of the sample, not guarantees about individual stocks or future performance. Further group statistics are available in [group_summary.csv](text_result/group_summary.csv).
