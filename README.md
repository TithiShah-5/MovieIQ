# MovieIQ

MovieIQ is my internship project on predicting whether a movie will be financially successful. A movie is labelled successful when its revenue is greater than its budget.

**Live app:** https://movieiq-5k9c8w7odvk6crio8gq8sg.streamlit.app

## What I did

- Explored a dataset of 2,000 movies
- Cleaned and parsed the genre information
- Compared successful and unsuccessful movies
- Ran statistical tests for popularity and genre
- Trained a Random Forest classifier
- Built a Streamlit dashboard with filters, charts and a prediction form

## Main findings

- 80.7% of the movies were successful.
- Budget and revenue had a strong positive correlation of 0.76.
- Successful movies were slightly more popular on average.
- Genre did not show a significant relationship with success.
- The model achieved 0.810 accuracy, but the dataset was imbalanced, so accuracy alone was misleading.

## Files

- `eda.py` - analysis, statistical tests and model training
- `MovieIQ.py` - Streamlit dashboard
- `movies.csv` - dataset
- `assets/` - charts
- `movieiq-answers-report.pdf` - written project answers
- `requirements.txt` - required Python libraries

## Run the project

Install the libraries:

    pip install -r requirements.txt

Run the analysis:

    python eda.py

Run the dashboard:

    streamlit run MovieIQ.py