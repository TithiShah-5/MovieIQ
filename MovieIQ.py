import ast

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.ensemble import RandomForestClassifier


st.set_page_config(
    page_title="MovieIQ",
    layout="wide"
)


@st.cache_data
def load_data():
    data = pd.read_csv("movies.csv")

    data["success"] = (
        data["revenue"] > data["budget"]
    ).astype(int)

    primary_genres = []

    for genre_text in data["genres"]:
        genre_list = ast.literal_eval(genre_text)

        if len(genre_list) > 0:
            primary_genres.append(genre_list[0]["name"])
        else:
            primary_genres.append("Unknown")

    data["primary_genre"] = primary_genres

    return data


@st.cache_resource
def train_model(data):
    model_data = data[
        [
            "budget",
            "popularity",
            "runtime",
            "vote_average",
            "primary_genre"
        ]
    ].copy()

    X = pd.get_dummies(
        model_data,
        columns=["primary_genre"],
        dtype=int
    )

    y = data["success"]

    model = RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        n_jobs=-1
    )

    model.fit(X, y)

    return model, X.columns.tolist()


df = load_data()
model, model_feature_columns = train_model(df)

st.title("MovieIQ: Predicting Film Success")
st.write(
    "A movie is labelled successful when its revenue "
    "is greater than its budget."
)


# Sidebar filters
st.sidebar.header("Filters")

genre_options = ["All genres"] + sorted(
    df["primary_genre"].unique().tolist()
)

selected_genre = st.sidebar.selectbox(
    "Genre",
    genre_options
)

minimum_vote = st.sidebar.slider(
    "Minimum vote average",
    min_value=3.0,
    max_value=9.0,
    value=3.0,
    step=0.1
)


# Apply the filters
filtered_df = df[
    df["vote_average"] >= minimum_vote
].copy()

if selected_genre != "All genres":
    filtered_df = filtered_df[
        filtered_df["primary_genre"] == selected_genre
    ]


# Summary metrics
st.subheader("Filtered movie summary")

if len(filtered_df) > 0:
    success_rate = filtered_df["success"].mean() * 100
    average_budget = filtered_df["budget"].mean() / 1_000_000
    average_revenue = filtered_df["revenue"].mean() / 1_000_000
else:
    success_rate = 0
    average_budget = 0
    average_revenue = 0

column1, column2, column3, column4 = st.columns(4)

column1.metric("Movies", len(filtered_df))
column2.metric("Success rate", f"{success_rate:.1f}%")
column3.metric("Average budget", f"{average_budget:.1f}M")
column4.metric("Average revenue", f"{average_revenue:.1f}M")


# Charts based on the filtered data
st.subheader("Exploratory charts")

if len(filtered_df) == 0:
    st.warning("No movies match the selected filters.")
else:
    chart_data = filtered_df.copy()
    chart_data["budget_millions"] = chart_data["budget"] / 1_000_000
    chart_data["revenue_millions"] = chart_data["revenue"] / 1_000_000
    chart_data["result"] = chart_data["success"].map({
        0: "Unsuccessful",
        1: "Successful"
    })

    chart_column1, chart_column2 = st.columns(2)

    with chart_column1:
        st.write("**Budget vs revenue**")

        figure1, axis1 = plt.subplots(figsize=(7, 5))

        sns.scatterplot(
            data=chart_data,
            x="budget_millions",
            y="revenue_millions",
            hue="result",
            alpha=0.65,
            ax=axis1
        )

        axis1.plot(
            [0, 220],
            [0, 220],
            color="red",
            linestyle="--",
            label="Break-even"
        )

        axis1.set_xlim(0, 220)
        axis1.set_ylim(0, 600)
        axis1.set_xlabel("Budget (millions)")
        axis1.set_ylabel("Revenue (millions)")
        axis1.set_title("Budget vs Revenue")
        axis1.legend()

        st.pyplot(figure1)
        plt.close(figure1)

    with chart_column2:
        st.write("**Success rate by genre**")

        genre_success = (
            chart_data
            .groupby("primary_genre")["success"]
            .mean()
            .mul(100)
            .reset_index()
            .rename(columns={"success": "success_rate"})
            .sort_values(by="success_rate", ascending=False)
        )

        figure2, axis2 = plt.subplots(figsize=(7, 5))

        sns.barplot(
            data=genre_success,
            x="success_rate",
            y="primary_genre",
            ax=axis2
        )

        axis2.set_xlabel("Success rate (%)")
        axis2.set_ylabel("Genre")
        axis2.set_title("Success Rate by Genre")
        axis2.set_xlim(0, 100)

        st.pyplot(figure2)
        plt.close(figure2)


# Statistical test results
st.subheader("Statistical test results")

test_column1, test_column2 = st.columns(2)

with test_column1:
    st.write("**Popularity t-test**")
    st.write("Successful average popularity: **50.733**")
    st.write("Unsuccessful average popularity: **47.404**")
    st.write("T-statistic: **2.062**")
    st.write("P-value: **0.03968**")
    st.info(
        "At the 0.05 significance level, average popularity "
        "differs between successful and unsuccessful movies. "
        "The difference is statistically significant but small."
    )

with test_column2:
    st.write("**Genre chi-square test**")
    st.write("Chi-square statistic: **1.736**")
    st.write("Degrees of freedom: **8**")
    st.write("P-value: **0.98807**")
    st.info(
        "At the 0.05 significance level, there is no evidence "
        "that genre is associated with movie success."
    )


# Random Forest results
st.subheader("Random Forest performance")

model_column1, model_column2, model_column3, model_column4 = st.columns(4)

model_column1.metric("Accuracy", "0.810")
model_column2.metric("Precision (successful)", "0.810")
model_column3.metric("Recall (successful)", "1.000")
model_column4.metric("F1-score (successful)", "0.895")

st.warning(
    "Accuracy is misleading because 80.75% of the test movies "
    "were successful. The model identified only 1 of 77 "
    "unsuccessful movies, giving unsuccessful recall of 0.013."
)

result_column1, result_column2 = st.columns(2)

with result_column1:
    st.write("**Confusion matrix**")
    st.image(
        "assets/confusion_matrix.png",
        use_container_width=True
    )

with result_column2:
    st.write("**Feature importance**")
    st.image(
        "assets/feature_importance.png",
        use_container_width=True
    )


# Movie success prediction
st.subheader("Predict a movie's success")

input_column1, input_column2, input_column3 = st.columns(3)

with input_column1:
    input_budget_millions = st.number_input(
        "Budget (millions)",
        min_value=1.0,
        max_value=200.0,
        value=100.0,
        step=1.0
    )

    input_popularity = st.number_input(
        "Popularity",
        min_value=1.0,
        max_value=100.0,
        value=50.0,
        step=1.0
    )

with input_column2:
    input_runtime = st.number_input(
        "Runtime (minutes)",
        min_value=80,
        max_value=179,
        value=130,
        step=1
    )

    input_vote_average = st.number_input(
        "Vote average",
        min_value=3.0,
        max_value=9.0,
        value=6.0,
        step=0.1
    )

with input_column3:
    prediction_genre_options = sorted(
        df["primary_genre"].unique().tolist()
    )

    input_genre = st.selectbox(
        "Movie genre",
        prediction_genre_options
    )

if st.button("Predict success"):
    prediction_row = {}

    for feature_column in model_feature_columns:
        prediction_row[feature_column] = 0

    prediction_row["budget"] = input_budget_millions * 1_000_000
    prediction_row["popularity"] = input_popularity
    prediction_row["runtime"] = input_runtime
    prediction_row["vote_average"] = input_vote_average

    genre_column = "primary_genre_" + input_genre
    prediction_row[genre_column] = 1

    prediction_data = pd.DataFrame([prediction_row])
    prediction_data = prediction_data[model_feature_columns]

    success_probability = model.predict_proba(
        prediction_data
    )[0][1]

    if success_probability >= 0.50:
        st.success("Prediction: Successful")
    else:
        st.error("Prediction: Unsuccessful")

    st.metric(
        "Estimated success probability",
        f"{success_probability * 100:.1f}%"
    )

    st.caption(
        "This estimate should be treated cautiously because "
        "the model performed poorly at identifying unsuccessful movies."
    )


# Filtered data preview
st.subheader("Movies")

st.dataframe(
    filtered_df[
        [
            "title",
            "primary_genre",
            "budget",
            "revenue",
            "popularity",
            "runtime",
            "vote_average",
            "success"
        ]
    ].head(20),
    use_container_width=True
)