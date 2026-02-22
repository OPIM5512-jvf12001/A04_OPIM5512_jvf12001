# This is my A04 Feature Importance Assignment. 

This project analyzes and identifies the 5 most important features among the train_loan_imbalanced housing data that contribute to loan approval.

## How to Run:

1. Clone the repository

2. Install dependencies using pip install -r requirements.txt

3. Run loan_status_predictor.py


## Expected Output:
sampling_compare.py will output a short review of the data contained within the train_loan_imbalanced dataset, classification reports on the performance of the RandomForestClassifier model chosen, and two figures. top_5_features.png is a box plot showing the impact that each of the 5 most impactful features has on the f1 score
of the model when those features are shuffled. pdp_plot.png displays Partial Dependence Plots, which depict the marginal effect of each feature on the probability of loan approval.