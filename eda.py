import ast
import os

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from scipy.stats import chi2_contingency, ttest_ind
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_predict,
    train_test_split,
)


# Create the assets folder if it does not already exist.
os.makedirs("assets", exist_ok=True)

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 1000)

df = pd.read_csv("movies.csv")

print("Dataset shape (rows, columns):")
print(df.shape)

print("\nColumn names:")
print(df.columns.tolist())

print("\nFirst five rows:")
print(df.head())

print("\nColumn information:")
df.info()

print("\nSummary statistics:")
print(df.describe())

print("\nMissing values in each column:")
print(df.isna().sum())

print("\nZero values in budget and revenue:")
print((df[["budget", "revenue"]] == 0).sum())
# These two lines count how many movies have a budget of 0
# and how many have revenue of 0.


# Stage 1, Question 3: Create the target column
df["success"] = (df["revenue"] > df["budget"]).astype(int)

print("\nSuccess counts (0 = not successful, 1 = successful):")
print(df["success"].value_counts().sort_index())

print("\nSuccess percentages:")
print(
    (
        df["success"].value_counts(normalize=True).sort_index() * 100
    ).round(2)
)

print("\nFirst five movies with the success label:")
print(df[["title", "budget", "revenue", "success"]].head())


# Stage 1, Question 4: Process the genres column

# This list will store the genre names for every movie.
all_genre_lists = []

# Go through the genres column one movie at a time.
for value in df["genres"]:
    # Convert text into an actual Python list.
    genres = ast.literal_eval(value)

    # This list will store only the names for the current movie.
    names = []

    # Go through each genre dictionary for this movie.
    for genre in genres:
        names.append(genre["name"])

    # Save this movie's genre names.
    all_genre_lists.append(names)

# Add the cleaned genre lists as a new column.
df["genre_list"] = all_genre_lists

# Count how many genres each movie has.
genre_counts = []

for names in df["genre_list"]:
    genre_counts.append(len(names))

df["genre_count"] = genre_counts

print("\nRaw genres for the first five movies:")
print(df["genres"].head())

print("\nParsed genres for the first five movies:")
print(df[["title", "genre_list", "genre_count"]].head())

print("\nMovies with no listed genre:")
print((df["genre_count"] == 0).sum())

print("\nNumber of genres per movie:")
print(df["genre_count"].value_counts().sort_index())


# Stage 2, Question 1: Budget versus revenue

# Calculate how strongly budget and revenue move together.
budget_revenue_correlation = df["budget"].corr(df["revenue"])

print("\nBudget-revenue correlation:")
print(round(budget_revenue_correlation, 3))

# Convert budget and revenue into millions for readable axes.
budget_millions = df["budget"] / 1_000_000
revenue_millions = df["revenue"] / 1_000_000

plt.figure(figsize=(10, 6))

plt.scatter(
    budget_millions,
    revenue_millions,
    alpha=0.45,
    s=18,
)

# Draw the break-even line: revenue = budget.
max_budget = budget_millions.max()
plt.plot(
    [0, max_budget],
    [0, max_budget],
    color="red",
    linestyle="--",
    label="Break-even line (revenue = budget)",
)

plt.xlabel("Budget (millions)")
plt.ylabel("Revenue (millions)")
plt.title("Movie Budget vs Revenue")
plt.legend()
plt.grid(alpha=0.25)
plt.tight_layout()

plt.savefig("assets/budget_vs_revenue.png", dpi=300)
plt.close()


# Stage 2, Question 2: Genre trends

# Create one simple genre column.
primary_genres = []

for names in df["genre_list"]:
    if len(names) > 0:
        primary_genres.append(names[0])
    else:
        primary_genres.append("Unknown")

df["primary_genre"] = primary_genres

# Prepare an empty list for the summary table.
genre_rows = []

# Calculate statistics for one genre at a time.
for genre in sorted(df["primary_genre"].unique()):
    genre_movies = df[df["primary_genre"] == genre]

    movie_count = len(genre_movies)
    success_rate = genre_movies["success"].mean() * 100
    average_budget = genre_movies["budget"].mean() / 1_000_000
    average_revenue = genre_movies["revenue"].mean() / 1_000_000

    genre_rows.append(
        [
            genre,
            movie_count,
            success_rate,
            average_budget,
            average_revenue,
        ]
    )

# Convert the rows into a table.
genre_summary = pd.DataFrame(
    genre_rows,
    columns=[
        "genre",
        "movie_count",
        "success_rate_percent",
        "average_budget_millions",
        "average_revenue_millions",
    ],
)

# Sort from most common genre to least common.
genre_summary = genre_summary.sort_values(
    by="movie_count",
    ascending=False,
).reset_index(drop=True)

print("\nGenre summary:")
print(genre_summary.round(2).to_string(index=False))

# Chart 1: Number of movies in each genre.
plt.figure(figsize=(11, 6))

plt.bar(
    genre_summary["genre"],
    genre_summary["movie_count"],
)

plt.xlabel("Genre")
plt.ylabel("Number of movies")
plt.title("Number of Movies by Genre")
plt.xticks(rotation=45, ha="right")
plt.grid(axis="y", alpha=0.25)
plt.tight_layout()

plt.savefig("assets/genre_counts.png", dpi=300)
plt.close()

# Prepare known genres for the success-rate chart.
known_genre_summary = genre_summary[
    genre_summary["genre"] != "Unknown"
].copy()

known_genre_summary = known_genre_summary.sort_values(
    by="success_rate_percent",
    ascending=True,
)

overall_success_rate = df["success"].mean() * 100

# Chart 2: Success rate by genre.
plt.figure(figsize=(10, 6))

plt.barh(
    known_genre_summary["genre"],
    known_genre_summary["success_rate_percent"],
)

plt.axvline(
    overall_success_rate,
    color="red",
    linestyle="--",
    label=f"Overall success rate ({overall_success_rate:.1f}%)",
)

plt.xlabel("Successful movies (%)")
plt.ylabel("Genre")
plt.title("Movie Success Rate by Genre")
plt.xlim(0, 100)
plt.legend()
plt.grid(axis="x", alpha=0.25)
plt.tight_layout()

plt.savefig("assets/genre_success_rate.png", dpi=300)
plt.close()

print("\nSaved genre charts to the assets folder.")


# Stage 2, Question 3: Popularity, runtime and vote average by success

successful_movies = df[df["success"] == 1]
unsuccessful_movies = df[df["success"] == 0]

features_to_compare = ["popularity", "runtime", "vote_average"]

comparison_rows = []

for feature in features_to_compare:
    successful_average = successful_movies[feature].mean()
    unsuccessful_average = unsuccessful_movies[feature].mean()
    difference = successful_average - unsuccessful_average
    correlation = df[feature].corr(df["success"])

    comparison_rows.append(
        [
            feature,
            unsuccessful_average,
            successful_average,
            difference,
            correlation,
        ]
    )

feature_comparison = pd.DataFrame(
    comparison_rows,
    columns=[
        "feature",
        "unsuccessful_average",
        "successful_average",
        "difference",
        "correlation_with_success",
    ],
)

print("\nFeature comparison by success:")
print(feature_comparison.round(3).to_string(index=False))

# Create one box plot for each feature.
for feature in features_to_compare:
    plt.figure(figsize=(8, 5))

    plt.boxplot(
        [
            unsuccessful_movies[feature],
            successful_movies[feature],
        ],
        tick_labels=["Unsuccessful", "Successful"],
    )

    readable_name = feature.replace("_", " ").title()

    plt.ylabel(readable_name)
    plt.title(f"{readable_name} by Movie Success")
    plt.grid(axis="y", alpha=0.25)
    plt.tight_layout()

    plt.savefig(
        f"assets/{feature}_by_success.png",
        dpi=300,
    )
    plt.close()

print("\nSaved feature comparison charts to the assets folder.")


# Stage 2, Question 4: Correlation heatmap

numeric_columns = [
    "budget",
    "revenue",
    "popularity",
    "runtime",
    "vote_average",
    "success",
]

correlation_matrix = df[numeric_columns].corr()

print("\nCorrelation matrix:")
print(correlation_matrix.round(2).to_string())

plt.figure(figsize=(9, 7))

sns.heatmap(
    correlation_matrix,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    vmin=-1,
    vmax=1,
)

plt.title("Correlation Heatmap")
plt.tight_layout()

plt.savefig("assets/correlation_heatmap.png", dpi=300)
plt.close()

print("\nSaved correlation heatmap to the assets folder.")


# Stage 3, Question 1: T-test for popularity by success

successful_popularity = successful_movies["popularity"]
unsuccessful_popularity = unsuccessful_movies["popularity"]

t_statistic, p_value = ttest_ind(
    successful_popularity,
    unsuccessful_popularity,
    equal_var=False,
)

print("\nPopularity t-test:")
print(
    "Successful average popularity:",
    round(successful_popularity.mean(), 3),
)
print(
    "Unsuccessful average popularity:",
    round(unsuccessful_popularity.mean(), 3),
)
print("T-statistic:", round(t_statistic, 3))
print("P-value:", p_value)


# Stage 3, Question 2: Chi-square test for genre and success

known_genre_movies = df[df["primary_genre"] != "Unknown"]

genre_success_table = pd.crosstab(
    known_genre_movies["primary_genre"],
    known_genre_movies["success"],
)

(
    chi_square,
    chi_square_p_value,
    degrees_of_freedom,
    expected_counts,
) = chi2_contingency(genre_success_table)

print("\nGenre versus success counts:")
print(genre_success_table)

print("\nChi-square test:")
print("Chi-square statistic:", round(chi_square, 3))
print("Degrees of freedom:", degrees_of_freedom)
print("P-value:", chi_square_p_value)
print("Minimum expected count:", round(expected_counts.min(), 2))


# Stage 4, Questions 1-2: Select features and split the data

model_data = df[
    [
        "budget",
        "popularity",
        "runtime",
        "vote_average",
        "primary_genre",
    ]
].copy()

# Convert genre into numeric one-hot columns.
X = pd.get_dummies(
    model_data,
    columns=["primary_genre"],
    dtype=int,
)

y = df["success"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y,
)

print("\nModel data:")
print("Feature columns:", X.columns.tolist())
print("Training shape:", X_train.shape)
print("Test shape:", X_test.shape)

print("\nTraining success percentage:")
print(round(y_train.mean() * 100, 2))

print("\nTest success percentage:")
print(round(y_test.mean() * 100, 2))


# Stage 4, Question 3: Train the Random Forest model

model = RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    n_jobs=-1,
)

model.fit(X_train, y_train)

print("\nRandom Forest trained successfully.")
print("Number of trees:", len(model.estimators_))
print("Model classes:", model.classes_)


# Stage 4, Question 4: Evaluate the model

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

baseline_accuracy = y_test.mean()

print("\nModel evaluation:")
print(
    "Baseline accuracy (always predict successful):",
    round(baseline_accuracy, 3),
)
print("Accuracy:", round(accuracy, 3))
print("Precision (successful class):", round(precision, 3))
print("Recall (successful class):", round(recall, 3))
print("F1-score (successful class):", round(f1, 3))

matrix = confusion_matrix(y_test, y_pred)

print("\nConfusion matrix:")
print(matrix)

print("\nClassification report:")
print(
    classification_report(
        y_test,
        y_pred,
        target_names=["Unsuccessful", "Successful"],
        digits=3,
    )
)

# Save the confusion matrix as a chart.
plt.figure(figsize=(7, 6))

sns.heatmap(
    matrix,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Predicted unsuccessful", "Predicted successful"],
    yticklabels=["Actual unsuccessful", "Actual successful"],
)

plt.title("Random Forest Confusion Matrix")
plt.tight_layout()

plt.savefig("assets/confusion_matrix.png", dpi=300)
plt.close()

print("\nSaved confusion matrix chart to the assets folder.")


# Try class weighting because the classes are imbalanced.
balanced_model = RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    n_jobs=-1,
    class_weight="balanced_subsample",
)

balanced_model.fit(X_train, y_train)

balanced_y_pred = balanced_model.predict(X_test)

print("\nBalanced Random Forest evaluation:")
print("Accuracy:", round(accuracy_score(y_test, balanced_y_pred), 3))
print(
    "Balanced accuracy:",
    round(balanced_accuracy_score(y_test, balanced_y_pred), 3),
)
print(
    "Precision (successful class):",
    round(
        precision_score(
            y_test,
            balanced_y_pred,
            zero_division=0,
        ),
        3,
    ),
)
print(
    "Recall (successful class):",
    round(recall_score(y_test, balanced_y_pred), 3),
)
print(
    "F1-score (successful class):",
    round(
        f1_score(
            y_test,
            balanced_y_pred,
            zero_division=0,
        ),
        3,
    ),
)

print("\nBalanced model confusion matrix:")
print(confusion_matrix(y_test, balanced_y_pred))

print("\nBalanced model classification report:")
print(
    classification_report(
        y_test,
        balanced_y_pred,
        target_names=["Unsuccessful", "Successful"],
        digits=3,
        zero_division=0,
    )
)


# Choose a probability threshold using training cross-validation.
cross_validation = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42,
)

training_probabilities = cross_val_predict(
    balanced_model,
    X_train,
    y_train,
    cv=cross_validation,
    method="predict_proba",
)[:, 1]

thresholds_to_try = [
    0.35,
    0.40,
    0.45,
    0.50,
    0.55,
    0.60,
    0.65,
    0.70,
    0.75,
    0.80,
    0.85,
]

best_threshold = 0.50
best_balanced_accuracy = 0

print("\nThreshold results from training cross-validation:")

for threshold in thresholds_to_try:
    threshold_predictions = (
        training_probabilities >= threshold
    ).astype(int)

    threshold_score = balanced_accuracy_score(
        y_train,
        threshold_predictions,
    )

    print(
        "Threshold:",
        threshold,
        "Balanced accuracy:",
        round(threshold_score, 3),
    )

    if threshold_score > best_balanced_accuracy:
        best_balanced_accuracy = threshold_score
        best_threshold = threshold

print("\nBest threshold:", best_threshold)
print(
    "Best cross-validation balanced accuracy:",
    round(best_balanced_accuracy, 3),
)


# Apply the chosen threshold to the test set.
test_probabilities = balanced_model.predict_proba(X_test)[:, 1]

final_y_pred = (
    test_probabilities >= best_threshold
).astype(int)

print("\nFinal threshold model evaluation:")
print("Accuracy:", round(accuracy_score(y_test, final_y_pred), 3))
print(
    "Balanced accuracy:",
    round(balanced_accuracy_score(y_test, final_y_pred), 3),
)
print(
    "Precision (successful class):",
    round(
        precision_score(
            y_test,
            final_y_pred,
            zero_division=0,
        ),
        3,
    ),
)
print(
    "Recall (successful class):",
    round(recall_score(y_test, final_y_pred), 3),
)
print(
    "F1-score (successful class):",
    round(
        f1_score(
            y_test,
            final_y_pred,
            zero_division=0,
        ),
        3,
    ),
)

print("\nFinal confusion matrix:")
print(confusion_matrix(y_test, final_y_pred))

print("\nFinal classification report:")
print(
    classification_report(
        y_test,
        final_y_pred,
        target_names=["Unsuccessful", "Successful"],
        digits=3,
        zero_division=0,
    )
)


# Stage 4, Question 5: Examine feature importance
# Use the original Random Forest for this section.
feature_importance = pd.DataFrame(
    {
        "feature": X.columns,
        "importance": model.feature_importances_,
    }
)

feature_importance = feature_importance.sort_values(
    by="importance",
    ascending=False,
)

print("\nIndividual feature importance:")
print(feature_importance.to_string(index=False))

# Combine the one-hot genre columns into one genre importance.
grouped_importance = {
    "budget": 0,
    "popularity": 0,
    "runtime": 0,
    "vote_average": 0,
    "genre": 0,
}

for index, row in feature_importance.iterrows():
    feature_name = row["feature"]
    importance_value = row["importance"]

    if feature_name.startswith("primary_genre_"):
        grouped_importance["genre"] += importance_value
    else:
        grouped_importance[feature_name] += importance_value

grouped_importance_table = pd.DataFrame(
    {
        "feature": list(grouped_importance.keys()),
        "importance": list(grouped_importance.values()),
    }
)

grouped_importance_table = grouped_importance_table.sort_values(
    by="importance",
    ascending=True,
)

print("\nGrouped feature importance:")
print(grouped_importance_table.to_string(index=False))

# Save the grouped feature-importance chart.
plt.figure(figsize=(9, 5))

plt.barh(
    grouped_importance_table["feature"],
    grouped_importance_table["importance"],
)

plt.xlabel("Importance")
plt.ylabel("Feature")
plt.title("Random Forest Feature Importance")
plt.tight_layout()

plt.savefig(
    "assets/feature_importance.png",
    dpi=300,
    bbox_inches="tight",
)
plt.close()

print("\nSaved feature importance chart to the assets folder.")
