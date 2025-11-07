# Lab 3: Clustering Analysis Using K-Means and K-Medoids

##  Overview

This lab explores clustering techniques using the Wine Dataset from scikit-learn. The project implements and compares two popular clustering algorithms: **K-Means** and **K-Medoids**, evaluating their performance using multiple metrics and visualizations.

##  Purpose

The primary objectives of this lab are to:

1. **Understand clustering fundamentals** - Learn how unsupervised learning algorithms group similar data points
2. **Compare clustering algorithms** - Analyze the differences between K-Means and K-Medoids
3. **Evaluate cluster quality** - Use metrics like Silhouette Score and Adjusted Rand Index (ARI)
4. **Visualize results** - Create meaningful visualizations to interpret clustering outcomes
5. **Apply practical skills** - Work with real-world datasets and implement complete ML pipelines

##  Dataset

**Wine Dataset** (from sklearn.datasets)
- **Samples**: 178 wine samples
- **Features**: 13 chemical properties (alcohol, malic acid, ash, etc.)
- **Classes**: 3 different wine cultivars
- **Source**: UCI Machine Learning Repository

The dataset contains chemical analysis results for wines grown in the same region of Italy but derived from three different cultivars.

##  Methodology

### Step 1: Data Preparation
- Loaded the Wine dataset from scikit-learn
- Performed exploratory data analysis (EDA)
- Applied z-score normalization (StandardScaler) for feature scaling
- Ensured all features contribute equally to distance calculations

### Step 2: K-Means Clustering
- Implemented K-Means with k=3 clusters
- Used random state for reproducibility
- Calculated cluster centroids (geometric mean of points)
- Evaluated using Silhouette Score and ARI

### Step 3: K-Medoids Clustering
- Implemented K-Medoids (PAM algorithm) with k=3 clusters
- Selected actual data points as medoids
- More robust to outliers compared to K-Means
- Evaluated using the same metrics for fair comparison

### Step 4: Visualization & Analysis
- Applied PCA (Principal Component Analysis) for 2D visualization
- Created side-by-side comparison plots
- Marked centroids/medoids for visual clarity
- Performed comparative analysis of both algorithms

##  Key Results

### Performance Metrics

| Metric | K-Means | K-Medoids | Winner |
|--------|---------|-----------|---------|
| Silhouette Score | 0.2849 | 0.2676 | K-Means |
| Adjusted Rand Index | 0.8975 | 0.7411 | K-Means |

### Key Insights

1. **K-Means outperformed K-Medoids** on the Wine dataset:
   - Significantly higher ARI (0.8975 vs 0.7411) indicating much better agreement with true class labels
   - Higher Silhouette Score (0.2849 vs 0.2676) suggesting more compact and well-separated clusters
   - Both algorithms converged successfully with 3 clusters

2. **K-Means showed superior performance** for this particular dataset:
   - Better cluster definition with 89.75% agreement with actual wine classes
   - More balanced cluster distribution (36.5%, 28.7%, 34.8%)
   - Achieved convergence in just 7 iterations

3. **Cluster characteristics**:
   - K-Means: Created well-balanced clusters with 65, 51, and 62 samples
   - K-Medoids: Produced less balanced clusters with 49, 55, and 74 samples
   - K-Means centroids better captured the geometric structure of wine cultivars
   - K-Medoids medoids (actual data points) showed more variability

4. **Visual patterns**:
   - PCA visualization explains 55.41% of variance in 2D
   - K-Means clusters show better separation and less overlap
   - K-Medoids clusters appear more scattered, suggesting sensitivity to medoid selection
   - Clear advantage for K-Means in this well-structured, continuous feature dataset



### When to Use Each Algorithm

**Use K-Means when:**
- Dataset is large (n > 10,000 samples)
- Computational speed is critical
- Clusters are roughly spherical
- Data is clean with minimal outliers
- Working with continuous numerical features

**Use K-Medoids when:**
- Dataset contains outliers or noise
- Need interpretable cluster centers
- Working with non-Euclidean distances
- Clusters have arbitrary shapes
- Dataset is small to medium-sized (n < 10,000)

##   Challenges & Solutions

### Challenge 1: NumPy Version Compatibility
**Problem**: `sklearn_extra` library compiled with NumPy 1.x failed to import in environments with NumPy 2.x
**Solution**: Added automatic downgrade to `numpy<2` at the beginning of the notebook to ensure compatibility

### Challenge 2: High-Dimensional Visualization
**Problem**: The Wine dataset has 13 features, making it difficult to visualize clusters in original space
**Solution**: Applied PCA to reduce dimensionality to 2D while preserving 55.41% of variance - sufficient to show cluster separation

### Challenge 3: Feature Scaling
**Problem**: Features have vastly different scales (e.g., alcohol % ranges 11-15, proline ranges 278-1680)
**Solution**: Implemented StandardScaler (z-score normalization) before clustering to ensure all features contribute equally

### Challenge 4: Algorithm Performance Interpretation
**Problem**: Determining which algorithm is definitively "better" for this dataset
**Solution**: Used multiple evaluation metrics (Silhouette Score at 0.2849 vs 0.2676, ARI at 0.8975 vs 0.7411) and visual analysis - K-Means clearly superior

### Challenge 5: PCA Variance Explanation
**Problem**: Only 55.41% variance explained by first 2 principal components
**Decision**: Accepted this limitation for visualization purposes, as the goal was comparative analysis rather than perfect reconstruction. The patterns were still clear enough to distinguish cluster quality.

##  Technologies Used

- **Python 3.8+**
- **Libraries**:
  - `scikit-learn` - Machine learning algorithms and utilities
  - `scikit-learn-extra` - K-Medoids implementation
  - `numpy` - Numerical computations
  - `pandas` - Data manipulation
  - `matplotlib` - Visualization
  - `seaborn` - Statistical visualizations



##  Conclusions

The Wine dataset clustering analysis revealed compelling insights:

1. **K-Means is the clear winner** for this dataset:
   - 89.75% agreement with true wine cultivar labels (ARI)
   - Better cluster compactness (Silhouette Score: 0.2849)
   - More balanced cluster distribution
   - Faster convergence (7 iterations)

2. **Dataset characteristics favor K-Means**:
   - Wine chemical properties form relatively spherical, well-separated groups
   - Clean, continuous numerical features with minimal outliers
   - Strong natural structure aligns with K-Means assumptions

3. **K-Medoids underperformed** on this dataset:
   - Only 74.11% ARI - significantly lower agreement with true labels
   - Lower silhouette score indicating less compact clusters
   - The robust-to-outliers advantage wasn't needed for this clean dataset

4. **Key Takeaway**: Algorithm choice matters! While K-Medoids is often praised for robustness, K-Means excels when data meets its assumptions (continuous features, spherical clusters, clean data).

5. **Practical Recommendation**: 
   - For similar chemical/biological datasets with clean measurements: **Use K-Means**
   - For noisy real-world datasets with outliers: Consider K-Medoids
   - Always compare both if computational resources allow

**Final Verdict for Wine Dataset**: K-Means achieved 20% better performance (ARI: 0.8975 vs 0.7411), making it the unambiguous choice for this clustering task.


---