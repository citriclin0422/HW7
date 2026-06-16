import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, LassoCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import SelectKBest, f_regression, mutual_info_regression, RFE, SequentialFeatureSelector
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from scipy.stats import spearmanr


def build_permutation_fitness(X_train, y_train, random_state=42, max_samples=6000):
    """Create a cached fitness function for ranking-search algorithms."""
    rng = np.random.default_rng(random_state)
    if X_train.shape[0] > max_samples:
        sample_indices = rng.choice(X_train.shape[0], size=max_samples, replace=False)
        X_search = X_train[sample_indices]
        y_search = np.asarray(y_train)[sample_indices]
    else:
        X_search = X_train
        y_search = np.asarray(y_train)

    X_fit, X_valid, y_fit, y_valid = train_test_split(
        X_search, y_search, test_size=0.25, random_state=random_state
    )
    cache = {}

    def fitness(permutation):
        key = tuple(int(index) for index in permutation)
        if key not in cache:
            prefix_scores = []
            for k in range(1, len(key)):
                model = LinearRegression()
                selected = key[:k]
                model.fit(X_fit[:, selected], y_fit)
                prefix_scores.append(r2_score(y_valid, model.predict(X_valid[:, selected])))
            # Earlier subsets receive slightly more weight because all full-feature
            # permutations converge to the same model.
            weights = np.linspace(1.5, 0.5, len(prefix_scores))
            cache[key] = float(np.average(prefix_scores, weights=weights))
        return cache[key]

    return fitness


def hill_climbing_ranking(initial_rankings, fitness):
    """Improve feature-ranking permutations through best-swap local search."""
    current = max(
        (np.array(ranking, dtype=int) for ranking in initial_rankings),
        key=fitness
    )
    current_score = fitness(current)

    while True:
        best_candidate = current
        best_score = current_score
        for i in range(len(current) - 1):
            for j in range(i + 1, len(current)):
                candidate = current.copy()
                candidate[i], candidate[j] = candidate[j], candidate[i]
                candidate_score = fitness(candidate)
                if candidate_score > best_score + 1e-8:
                    best_candidate = candidate
                    best_score = candidate_score
        if best_score <= current_score + 1e-8:
            break
        current = best_candidate
        current_score = best_score

    return current


def genetic_algorithm_ranking(initial_rankings, fitness, random_state=42):
    """Search feature-ranking permutations using a compact genetic algorithm."""
    rng = np.random.default_rng(random_state)
    num_features = len(initial_rankings[0])
    population_size = 36
    generations = 45
    elite_count = 4
    mutation_rate = 0.25

    population = [np.array(ranking, dtype=int) for ranking in initial_rankings]
    while len(population) < population_size:
        population.append(rng.permutation(num_features))

    def tournament_select(scored_population, tournament_size=3):
        contenders = rng.choice(len(scored_population), size=tournament_size, replace=False)
        winner = max(contenders, key=lambda idx: scored_population[idx][0])
        return scored_population[winner][1]

    def ordered_crossover(parent_a, parent_b):
        start, end = sorted(rng.choice(num_features, size=2, replace=False))
        child = np.full(num_features, -1, dtype=int)
        child[start:end + 1] = parent_a[start:end + 1]
        remaining = [gene for gene in parent_b if gene not in child]
        empty_positions = np.where(child == -1)[0]
        child[empty_positions] = remaining
        return child

    for _ in range(generations):
        scored = sorted(
            ((fitness(individual), individual) for individual in population),
            key=lambda item: item[0],
            reverse=True
        )
        next_population = [individual.copy() for _, individual in scored[:elite_count]]
        while len(next_population) < population_size:
            parent_a = tournament_select(scored)
            parent_b = tournament_select(scored)
            child = ordered_crossover(parent_a, parent_b)
            if rng.random() < mutation_rate:
                i, j = rng.choice(num_features, size=2, replace=False)
                child[i], child[j] = child[j], child[i]
            next_population.append(child)
        population = next_population

    return max(population, key=fitness)


def main():
    dataset_file = os.path.join("data", "california_housing.csv")
    output_dir = "california_housing_results"
    os.makedirs(output_dir, exist_ok=True)

    if not os.path.exists(dataset_file):
        print(f"Error: '{dataset_file}' not found in the current directory.")
        sys.exit(1)

    print(f"Loading dataset '{dataset_file}'...")
    df = pd.read_csv(dataset_file)
    print(f"Dataset loaded successfully. Shape: {df.shape[0]} rows, {df.shape[1]} columns.")

    # 1. Detect target and features
    # Standard targets check, else default to the last column
    if "median_house_value" in df.columns:
        target_col = "median_house_value"
    elif "medv" in df.columns:
        target_col = "medv"
    elif "Profit" in df.columns:
        target_col = "Profit"
    else:
        target_col = df.columns[-1]
    
    print(f"Target column detected: '{target_col}'")
    
    X = df.drop(columns=[target_col])
    y = df[target_col]

    # 2. Identify column types
    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()
    
    print(f"Numerical features: {numeric_cols}")
    print(f"Categorical features: {categorical_cols}")

    # 3. Preprocessing Pipeline
    transformers = []
    if numeric_cols:
        numeric_pipeline = Pipeline(steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ])
        transformers.append(("num", numeric_pipeline, numeric_cols))
    if categorical_cols:
        categorical_pipeline = Pipeline(steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False))
        ])
        transformers.append(("cat", categorical_pipeline, categorical_cols))

    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")

    # 4. Train-Test Split (80/20)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Transform features
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)
    
    # Extract feature names after preprocessing
    feature_names = []
    if numeric_cols:
        feature_names.extend(numeric_cols)
    if categorical_cols:
        cat_encoder = preprocessor.named_transformers_["cat"].named_steps["encoder"]
        cat_names = cat_encoder.get_feature_names_out(categorical_cols).tolist()
        feature_names.extend(cat_names)
        
    feature_names = np.array(feature_names)
    num_features = X_train_processed.shape[1]
    print(f"Total processed features: {num_features}")
    print(f"Processed feature list: {list(feature_names)}")

    # 5. Compute Rankings
    print("\nComputing feature rankings for 11 algorithms...")
    
    # 1. Pearson
    pearson_scores = [abs(np.corrcoef(X_train_processed[:, i], y_train)[0, 1]) for i in range(num_features)]
    pearson_rank_order = np.argsort(pearson_scores)[::-1]

    # 2. Spearman
    spearman_scores = [abs(spearmanr(X_train_processed[:, i], y_train)[0]) for i in range(num_features)]
    spearman_rank_order = np.argsort(spearman_scores)[::-1]

    # 3. F-test
    f_selector = SelectKBest(score_func=f_regression, k='all')
    f_selector.fit(X_train_processed, y_train)
    f_rank_order = np.argsort(f_selector.scores_)[::-1]

    # 4. Mutual Info
    mi_scores = mutual_info_regression(X_train_processed, y_train, random_state=42)
    mi_rank_order = np.argsort(mi_scores)[::-1]

    # 5. RFE (with LinearRegression)
    rfe = RFE(estimator=LinearRegression(), n_features_to_select=1)
    rfe.fit(X_train_processed, y_train)
    rfe_rank_order = np.argsort(rfe.ranking_)

    # 6. SFS (Forward)
    sfs_forward_features = []
    for k in range(1, num_features + 1):
        if k == num_features:
            sfs_forward_features.append(np.arange(num_features))
        else:
            sfs = SequentialFeatureSelector(LinearRegression(), n_features_to_select=k, direction="forward", cv=3)
            sfs.fit(X_train_processed, y_train)
            sfs_forward_features.append(np.where(sfs.get_support())[0])

    sfs_f_rank_order = []
    for k in range(num_features):
        for idx in sfs_forward_features[k]:
            if idx not in sfs_f_rank_order:
                sfs_f_rank_order.append(idx)
                break
    for i in range(num_features):
        if i not in sfs_f_rank_order:
            sfs_f_rank_order.append(i)

    # 7. SBS (Backward)
    sfs_backward_features = []
    for k in range(1, num_features + 1):
        if k == num_features:
            sfs_backward_features.append(np.arange(num_features))
        else:
            sfs = SequentialFeatureSelector(LinearRegression(), n_features_to_select=k, direction="backward", cv=3)
            sfs.fit(X_train_processed, y_train)
            sfs_backward_features.append(np.where(sfs.get_support())[0])

    sfs_b_rank_order = []
    sfs_b_rank_order.append(sfs_backward_features[0][0])
    for k in range(1, num_features):
        for idx in sfs_backward_features[k]:
            if idx not in sfs_b_rank_order:
                sfs_b_rank_order.append(idx)
                break
    for i in range(num_features):
        if i not in sfs_b_rank_order:
            sfs_b_rank_order.append(i)

    # 8. Lasso (L1)
    lasso = LassoCV(cv=3, random_state=42)
    lasso.fit(X_train_processed, y_train)
    lasso_rank_order = np.argsort(abs(lasso.coef_))[::-1]

    # 9. Random Forest
    rf = RandomForestRegressor(n_estimators=100, random_state=42)
    rf.fit(X_train_processed, y_train)
    rf_rank_order = np.argsort(rf.feature_importances_)[::-1]

    # 10-11. Metaheuristic ranking searches
    seed_rankings = [
        pearson_rank_order, spearman_rank_order, f_rank_order, mi_rank_order,
        rfe_rank_order, sfs_f_rank_order, sfs_b_rank_order, lasso_rank_order,
        rf_rank_order
    ]
    permutation_fitness = build_permutation_fitness(X_train_processed, y_train)
    hill_climbing_rank_order = hill_climbing_ranking(seed_rankings, permutation_fitness)
    ga_rank_order = genetic_algorithm_ranking(seed_rankings, permutation_fitness)

    # 6. Evaluate Stepwise Models
    print("Evaluating models stepwise...")
    methods = {
        "Pearson Corr": lambda k: pearson_rank_order[:k],
        "Spearman Corr": lambda k: spearman_rank_order[:k],
        "F-test Reg": lambda k: f_rank_order[:k],
        "Mutual Info": lambda k: mi_rank_order[:k],
        "RFE": lambda k: rfe_rank_order[:k],
        "SFS (Forward)": lambda k: sfs_f_rank_order[:k],
        "SBS (Backward)": lambda k: sfs_b_rank_order[:k],
        "Lasso (L1)": lambda k: lasso_rank_order[:k],
        "Random Forest": lambda k: rf_rank_order[:k],
        "Hill Climbing": lambda k: hill_climbing_rank_order[:k],
        "Genetic Algorithm": lambda k: ga_rank_order[:k]
    }

    eval_results = {name: {"R2": [], "MSE": [], "RMSE": [], "MAE": []} for name in methods}
    ks = list(range(1, num_features + 1))

    for m_name, get_indices in methods.items():
        for k in ks:
            indices = get_indices(k)
            X_tr = X_train_processed[:, indices]
            X_te = X_test_processed[:, indices]
            
            model = LinearRegression()
            model.fit(X_tr, y_train)
            y_pred = model.predict(X_te)
            
            r2 = r2_score(y_test, y_pred)
            mse = mean_squared_error(y_test, y_pred)
            rmse = np.sqrt(mse)
            mae = mean_absolute_error(y_test, y_pred)
            
            eval_results[m_name]["R2"].append(r2)
            eval_results[m_name]["MSE"].append(mse)
            eval_results[m_name]["RMSE"].append(rmse)
            eval_results[m_name]["MAE"].append(mae)

    summary_rows = []
    for m_name in methods:
        best_idx = int(np.argmax(eval_results[m_name]["R2"]))
        summary_rows.append({
            "Method": m_name,
            "Best k": ks[best_idx],
            "Test R2": eval_results[m_name]["R2"][best_idx],
            "Test MAE": eval_results[m_name]["MAE"][best_idx],
            "Test RMSE": eval_results[m_name]["RMSE"][best_idx],
            "Selected Features": ", ".join(feature_names[methods[m_name](ks[best_idx])])
        })
    summary_df = pd.DataFrame(summary_rows).sort_values("Test R2", ascending=False)
    summary_path = os.path.join(output_dir, "feature_selection_summary_hillclimbing_ga.csv")
    summary_df.to_csv(summary_path, index=False)
    print("\nBest result for each feature-selection method:")
    print(summary_df.to_string(index=False))
    print(f"\nSaved result table to '{summary_path}'.")

    # 7. Generate Plot
    print("Generating publication-quality visualization...")
    sns.set_theme(style="whitegrid")
    
    fig = plt.figure(figsize=(18, 10.5))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.2, 0.65], hspace=0.35, wspace=0.22)

    ax1 = fig.add_subplot(gs[0, 0])  # Top Left: R2
    ax2 = fig.add_subplot(gs[0, 1])  # Top Right: RMSE
    ax3 = fig.add_subplot(gs[1, :])   # Bottom: Table

    import matplotlib
    color_palette = matplotlib.colormaps['tab20']
    colors = {name: color_palette(i) for i, name in enumerate(methods)}

    markers = {
        "Pearson Corr": "o", "Spearman Corr": "v", "F-test Reg": "<", "Mutual Info": ">",
        "RFE": "s", "SFS (Forward)": "p", "SBS (Backward)": "*", "Lasso (L1)": "D",
        "Random Forest": "h", "Hill Climbing": "X", "Genetic Algorithm": "P"
    }

    # Plot lines
    for m_name in methods:
        ax1.plot(ks, eval_results[m_name]["R2"], label=m_name, color=colors[m_name], 
                 marker=markers[m_name], markersize=5, linewidth=1.8, alpha=0.85)
        ax2.plot(ks, eval_results[m_name]["RMSE"], label=m_name, color=colors[m_name],
                 marker=markers[m_name], markersize=5, linewidth=1.8, alpha=0.85)

    # Format Subplot 1
    ax1.set_title("Test R-squared Score by Feature Subset Size", fontsize=13, fontweight='bold', pad=10)
    ax1.set_xlabel("Number of Features in Model", fontsize=11, fontweight='semibold', labelpad=8)
    ax1.set_ylabel("Test R-squared ($R^2$)", fontsize=10, fontweight='semibold')
    ax1.set_xticks(ks)
    ax1.set_xlim(1, num_features)
    ax1.grid(True, linestyle="--", alpha=0.6)

    # Format Subplot 2
    ax2.set_title("Test RMSE by Feature Subset Size", fontsize=13, fontweight='bold', pad=10)
    ax2.set_xlabel("Number of Features in Model", fontsize=11, fontweight='semibold', labelpad=8)
    ax2.set_ylabel("Test RMSE ($)", fontsize=10, fontweight='semibold')
    ax2.set_xticks(ks)
    ax2.set_xlim(1, num_features)
    ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda value, _: f"${value/1000:.0f}k"))
    ax2.grid(True, linestyle="--", alpha=0.6)

    # Performance Frontier
    best_r2_per_k = []
    best_mse_per_k = []
    for k in ks:
        r2_vals = [eval_results[m]["R2"][k-1] for m in methods]
        mse_vals = [eval_results[m]["RMSE"][k-1] for m in methods]
        best_r2_per_k.append(max(r2_vals))
        best_mse_per_k.append(min(mse_vals))

    # Sweet spot: smallest model reaching at least 98% of the best frontier R2.
    sweet_spot_ratio = 0.98
    absolute_best_r2 = max(best_r2_per_k)
    sweet_spot_threshold = absolute_best_r2 * sweet_spot_ratio
    sweet_spot_idx = next(
        idx for idx, frontier_r2 in enumerate(best_r2_per_k)
        if frontier_r2 >= sweet_spot_threshold
    )
    sweet_spot_k = ks[sweet_spot_idx]
    sweet_spot_method = max(
        methods,
        key=lambda method: eval_results[method]["R2"][sweet_spot_idx]
    )
    sweet_spot_r2 = eval_results[sweet_spot_method]["R2"][sweet_spot_idx]
    sweet_spot_rmse = eval_results[sweet_spot_method]["RMSE"][sweet_spot_idx]
    sweet_spot_features = feature_names[methods[sweet_spot_method](sweet_spot_k)]

    sweet_spot_df = pd.DataFrame([{
        "Rule": f"Smallest k reaching {sweet_spot_ratio:.0%} of maximum frontier R2",
        "Sweet Spot k": sweet_spot_k,
        "Method": sweet_spot_method,
        "Test R2": sweet_spot_r2,
        "Test RMSE": sweet_spot_rmse,
        "Maximum Frontier R2": absolute_best_r2,
        "R2 Retained": sweet_spot_r2 / absolute_best_r2,
        "Selected Features": ", ".join(sweet_spot_features)
    }])
    sweet_spot_path = os.path.join(output_dir, "sweet_spot_summary_hillclimbing_ga.csv")
    sweet_spot_df.to_csv(sweet_spot_path, index=False)
    print("\nSweet spot analysis:")
    print(sweet_spot_df.to_string(index=False))
    print(f"Saved sweet spot analysis to '{sweet_spot_path}'.")

    ax1.plot(ks, best_r2_per_k, color="#f59e0b", linewidth=2.5, linestyle="--",
             marker="D", markersize=6, zorder=10, label="Best (Frontier)", alpha=0.95)
    ax2.plot(ks, best_mse_per_k, color="#f59e0b", linewidth=2.5, linestyle="--",
             marker="D", markersize=6, zorder=10, label="Best (Frontier)", alpha=0.95)

    for ax in [ax1, ax2]:
        ax.axvline(
            sweet_spot_k,
            color="#be123c",
            linestyle=":",
            linewidth=2.2,
            alpha=0.9,
            label=f"Sweet Spot (k={sweet_spot_k})"
        )

    ax1.scatter(
        sweet_spot_k, sweet_spot_r2, s=150, marker="*", color="#be123c",
        edgecolor="white", linewidth=1.0, zorder=15
    )
    ax2.scatter(
        sweet_spot_k, sweet_spot_rmse, s=150, marker="*", color="#be123c",
        edgecolor="white", linewidth=1.0, zorder=15
    )
    ax1.annotate(
        f"Sweet spot: k={sweet_spot_k}\n{sweet_spot_method}\nR2={sweet_spot_r2:.4f}",
        xy=(sweet_spot_k, sweet_spot_r2),
        xytext=(-92, -78),
        textcoords="offset points",
        fontsize=8.5,
        fontweight="bold",
        color="#881337",
        bbox={"boxstyle": "round,pad=0.35", "fc": "#fff1f2", "ec": "#be123c", "alpha": 0.95},
        arrowprops={"arrowstyle": "->", "color": "#be123c"}
    )
    ax2.annotate(
        f"Sweet spot: k={sweet_spot_k}\nRMSE=${sweet_spot_rmse/1000:.1f}k\nRetains {sweet_spot_r2/absolute_best_r2:.1%} of max R2",
        xy=(sweet_spot_k, sweet_spot_rmse),
        xytext=(-38, 48),
        textcoords="offset points",
        fontsize=8.5,
        fontweight="bold",
        color="#881337",
        bbox={"boxstyle": "round,pad=0.35", "fc": "#fff1f2", "ec": "#be123c", "alpha": 0.95},
        arrowprops={"arrowstyle": "->", "color": "#be123c"}
    )

    ax1.legend(loc='lower right', ncol=2, frameon=True, facecolor='white', edgecolor='lightgray', fontsize=8.5)
    ax2.legend(loc='upper right', ncol=2, frameon=True, facecolor='white', edgecolor='lightgray', fontsize=8.5)

    # Bottom table details (only print top 10 ranks for readability if features are many)
    table_ranks = min(num_features, 10)
    
    # Table headers
    headers = [
        "Rank", "Pearson", "Spearman", "F-test", "Mutual Info", "RFE",
        "SFS (Fwd)", "SBS (Bwd)", "Lasso (L1)", "Random Forest", "Hill Climb", "GA"
    ]
    table_feature_names = np.array([
        name.replace("ocean_proximity_", "ocean_").replace("housing_median_age", "housing_age")
        for name in feature_names
    ])
    row_data = []
    for r in range(table_ranks):
        row_data.append([
            f"Rank {r+1}",
            table_feature_names[pearson_rank_order[r]] if r < len(pearson_rank_order) else "",
            table_feature_names[spearman_rank_order[r]] if r < len(spearman_rank_order) else "",
            table_feature_names[f_rank_order[r]] if r < len(f_rank_order) else "",
            table_feature_names[mi_rank_order[r]] if r < len(mi_rank_order) else "",
            table_feature_names[rfe_rank_order[r]] if r < len(rfe_rank_order) else "",
            table_feature_names[sfs_f_rank_order[r]] if r < len(sfs_f_rank_order) else "",
            table_feature_names[sfs_b_rank_order[r]] if r < len(sfs_b_rank_order) else "",
            table_feature_names[lasso_rank_order[r]] if r < len(lasso_rank_order) else "",
            table_feature_names[rf_rank_order[r]] if r < len(rf_rank_order) else "",
            table_feature_names[hill_climbing_rank_order[r]] if r < len(hill_climbing_rank_order) else "",
            table_feature_names[ga_rank_order[r]] if r < len(ga_rank_order) else ""
        ])

    ax3.axis('off')
    table = ax3.table(cellText=row_data, colLabels=headers, loc='center', cellLoc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(7.0)
    table.scale(1.0, 1.25)

    for (row, col), cell in table.get_celld().items():
        if row == 0:
            cell.set_text_props(weight='bold', color='white')
            cell.set_facecolor('#1e293b')
        else:
            if row in [1, 2, 3]:
                cell.set_text_props(weight='bold', color='#1e293b')
                cell.set_facecolor('#f1f5f9')
            else:
                cell.set_facecolor('#ffffff')
        cell.set_linewidth(0.8)
        cell.set_edgecolor('#cbd5e1')

    plt.suptitle("California Housing: 11 Feature Selection Methods with Hill Climbing and GA", fontsize=15, fontweight='bold', y=0.96)
    
    plot_path = os.path.join(output_dir, "feature_selection_performance_hillclimbing_ga.png")
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"\nSuccessfully generated and saved plot to '{plot_path}'!")
    print(f"Visual shows R2 and RMSE metrics for features 1 to {num_features}.")

    # 8. Fit the best configuration and generate prediction diagnostics
    best_row = summary_df.iloc[0]
    best_method = best_row["Method"]
    best_k = int(best_row["Best k"])
    best_indices = methods[best_method](best_k)
    best_model = LinearRegression()
    best_model.fit(X_train_processed[:, best_indices], y_train)
    best_predictions = best_model.predict(X_test_processed[:, best_indices])

    residuals = y_test.to_numpy() - best_predictions
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    axes[0].scatter(y_test, best_predictions, alpha=0.25, s=14, color="#2563eb")
    line_min = min(float(y_test.min()), float(best_predictions.min()))
    line_max = max(float(y_test.max()), float(best_predictions.max()))
    axes[0].plot([line_min, line_max], [line_min, line_max], "--", color="#dc2626", linewidth=2)
    axes[0].set_title(f"Actual vs Predicted\n{best_method}, k={best_k}")
    axes[0].set_xlabel("Actual Median House Value ($)")
    axes[0].set_ylabel("Predicted Median House Value ($)")

    sns.histplot(residuals, bins=40, kde=True, ax=axes[1], color="#7c3aed")
    axes[1].axvline(0, linestyle="--", color="#dc2626", linewidth=2)
    axes[1].set_title("Residual Distribution")
    axes[1].set_xlabel("Actual - Predicted ($)")
    axes[1].set_ylabel("Count")

    fig.suptitle(
        f"Best California Housing Linear Model | R2={best_row['Test R2']:.4f}, "
        f"RMSE=${best_row['Test RMSE']:,.0f}",
        fontsize=14,
        fontweight="bold"
    )
    fig.tight_layout()
    diagnostics_path = os.path.join(output_dir, "best_model_diagnostics.png")
    fig.savefig(diagnostics_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved best-model diagnostic plot to '{diagnostics_path}'.")

if __name__ == "__main__":
    main()
