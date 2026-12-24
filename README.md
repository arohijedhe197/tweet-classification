# Tweet classification with TF-IDF

This project compares predicted labels with the two classes in a [Twitter training dataset](https://github.com/dD2405/Twitter_Sentiment_Analysis). It keeps labels 0 and 1 as supplied. Their meaning should be confirmed before interpreting them as sentiment.

## Run with Python 3.12

    python -m pip install -r requirements.txt
    python analysis.py

The default command reads the upstream CSV. For offline use, run `python analysis.py train.csv` with columns `tweet` and `label` and examples from both classes.

## Method

Clean text, strip URLs and punctuation, and retain negation words. Split the data into stratified training and test sets (80/20). Fit a 5,000-feature TF-IDF vocabulary on training text only, then train logistic regression.

The terminal shows accuracy, precision, recall and F1 by class. Inspect `confusion_matrix.png` for the two types of errors. Compare class recall before relying on overall accuracy, especially with imbalanced labels.
