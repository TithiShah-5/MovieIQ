# MovieIQ

MovieIQ explores whether basic movie details can predict financial success. A movie is labelled successful when its revenue is greater than its budget.

**Live app:** https://movieiq-5k9c8w7odvk6crio8gq8sg.streamlit.app

## Project overview

I analysed a dataset of 2,000 movies to understand which factors are related to financial success and whether those factors can be used for prediction.

The project includes:

- Data cleaning and genre parsing
- Exploratory data analysis
- Statistical testing
- A Random Forest classification model
- An interactive Streamlit dashboard with filters, charts and a prediction form

## Dataset

The dataset contains 2,000 movies and the following fields:

| Field | Meaning |
|---|---|
| `budget` | Movie budget in millions |
| `revenue` | Movie revenue in millions |
| `popularity` | Popularity score |
| `runtime` | Runtime in minutes |
| `vote_average` | Average audience vote |
| `title` | Anonymised movie title |
| `genres` | Genre information stored as text |

I created the target variable as:

```python
success = 1 if revenue > budget else 0
```

Revenue was excluded from the model features because it is used to create the target. Including it would cause data leakage.

## Key findings

- 80.7% of the movies were successful, so the dataset is imbalanced.
- Budget and revenue had a strong positive correlation of 0.76.
- A bigger budget generally meant higher revenue, but it did not guarantee success.
- Successful movies were slightly more popular on average.
- Genre showed no significant relationship with success.
- Popularity had the highest feature importance, while genre had the lowest.

## Model results

I trained a Random Forest classifier using budget, popularity, runtime, vote average and one-hot encoded genre.

The model achieved 0.810 accuracy on the test set. However, predicting every movie as successful already gave 0.8075 accuracy because most movies were successful.

The model identified all 323 successful test movies but only 1 of the 77 unsuccessful movies. This showed me that accuracy alone can be misleading when the classes are imbalanced.

## Limitations

The available features do not capture many things that affect a movie's success, such as cast, director, marketing spend, release timing, competition and franchise status.

Because of this, the model should not be trusted for a real studio decision. Its predictions are shown in the dashboard only as an estimate, with a caution note.

## Technologies used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- SciPy
- Scikit-learn
- Streamlit

## Project files

- `eda.py` - data preparation, EDA, statistical tests and model training
- `MovieIQ.py` - Streamlit dashboard
- `movies.csv` - dataset
- `assets/` - charts generated during the analysis
- `requirements.txt` - required Python libraries

## Run the project

Install the libraries:

```bash
pip install -r requirements.txt
```

Run the analysis:

```bash
python eda.py
```

Run the dashboard:

```bash
streamlit run MovieIQ.py
```

## Future improvements

- Compare Random Forest with Logistic Regression
- Add ROC and precision-recall curves
- Add richer pre-release features such as marketing budget and franchise status
- Check probability calibration
- Add more dashboard filters and a CSV download option