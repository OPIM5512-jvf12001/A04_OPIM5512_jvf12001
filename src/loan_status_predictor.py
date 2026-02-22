import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import warnings
warnings.simplefilter(action='ignore', category=FutureWarning)
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import GridSearchCV
from sklearn.inspection import permutation_importance
from sklearn.inspection import PartialDependenceDisplay
from collections import Counter

df = pd.read_csv("train_loan_imbalanced.csv")
print(df.head())

# Checking target variable balance, the dataset is moderately imbalanced. In the interest of not having to scale the data and decrease
# readability, I am not going to use SMOTE.
print("\nImbalanced Data Count")
df['Loan_Status'] = np.where(df['Loan_Status'] == 'Y', 1, 0)
print(df['Loan_Status'].value_counts())

# Split into X and Y and drop Loan_ID as it is not useful for the model.
X = df.drop(['Loan_Status', 'Loan_ID'], axis = 1)
y = df['Loan_Status']

print(X.describe())

# Splitting the data into train and test as well as checking the resulting array shapes. Added the setting to stratify the data
# since the first split resulted in an inconsistent ratio of Ys to Ns between the training and test data.
# Using one-hot encoding to create numeric values out of the categorical features.
X_encoded = pd.get_dummies(X, drop_first=True)
X_train, X_test, y_train, y_test = train_test_split(X_encoded, y, test_size = 0.2, random_state = 14, stratify = y)
print('\n', '*' * 90)
print(X_train.shape, X_test.shape)
print(y_train.shape, y_test.shape)

# Checking the distribution of y values in the training set.
print('\n', '*' * 90)
print('y_train Distribution: ',Counter(y_train))
print('y_test Distribution: ',Counter(y_test))\

# Setting parameters for grid search
param_grid = {
    'n_estimators': [100, 300, 500],
    'max_depth': [5, 10, 15, None],
    'min_samples_split': [2, 10, 20],
    'min_samples_leaf': [1, 5, 10],
    'max_features': ['sqrt', 0.5, None]
}

# Initialize grid search
grid_search = GridSearchCV(estimator = RandomForestClassifier(random_state = 14), 
                           param_grid = param_grid, 
                           cv = 5, 
                           scoring = 'f1', 
                           n_jobs = -1)

# Fit the model and identify the best model parameters.
grid_search.fit(X_train, y_train)
best_model = grid_search.best_estimator_
print("Optimal Model Parameters:", grid_search.best_params_)

# Generate Predictions
train_preds = best_model.predict(X_train)
test_preds = best_model.predict(X_test)

# Review accuracy scores for the model
print('\n', '*' * 90)
print("Training Prediction Accuracy (RFC):")
print(classification_report(y_train, train_preds))
print("Test Prediction Accuracy (RFC):")
print(classification_report(y_test, test_preds))


# Run permutation importance 20 times to identify feature importance.
perm_import = permutation_importance(
    best_model, X_test, y_test, n_repeats = 20, random_state = 14, n_jobs = -1
)
perm_sorted_idx = perm_import.importances_mean.argsort()[-5:]

# Create box plot.
feature_names = X_test.columns
top_5_feature_names = feature_names[perm_sorted_idx].tolist()
fig, ax1 = plt.subplots(1, 1, figsize=(6, 4))
ax1.boxplot(perm_import.importances[perm_sorted_idx].T, vert=False,
            labels=top_5_feature_names)
fig.suptitle('RFC Feature Importance', y=1.05)
fig.tight_layout()
plt.savefig('figs/top_5_features.png', dpi=300, bbox_inches='tight')
plt.show()


# Create Partial Dependence Plot
fig, ax = plt.subplots(figsize=(15, 10))

display = PartialDependenceDisplay.from_estimator(
    best_model, 
    X_train, 
    features=top_5_feature_names, 
    ax=ax,
    grid_resolution=50
)

for axis in display.axes_.flatten():
    if axis is not None:
        axis.set_ylim(0, 1)
        axis.set_ylabel("Prob. of Approval")
        axis.grid(True, linestyle='--', alpha=0.6)

plt.suptitle("Partial Dependence Plots (Top 5 Features)", fontsize=16)
plt.tight_layout(rect=[0, 0.03, 1, 0.95])
plt.savefig('figs/pdp_plot.png', dpi=300, bbox_inches='tight')
plt.show()



################ Comments about results ####################
# The X and Y axes in the top_5_features box plot represent the size of the change in the f1 score (X) by the feature that is being shuffled by the permutation importance
# loop (Y). 
# The X and Y axes in the pdp_plot figure represent the magnitude of the feature (X) and the probability of loan approval (Y).

# 1. Looking at the box plot, it is interesting to see that credit history appears to the naked eye as the only feature that has a real impact on loan approval.
# logically, this does make some sense, however I did expect to see that other features would also have some impact.

# 2. I am also a little surprised at the features that ended up being the most important. They are predominately qualitative data points that are being used to infer
# risk rather than quantitative data that could assess whether or not the borrower could "afford" the loan. I expected applicant and coapplicant income to be more important.

# 3. Looking at the pdp plot provides a little more detailed insight into how the input features affect the outcome. Whereas the box plots were impossible to differentiate
# by eye after credit history, the pdp plot shows that there is a measurable impact on loan approval based on other features.

# 4. Interestingly all of the sub-plots in the pdp plot figure are completely straight lines. This looks to be due to all of the features being binary inputs, so realistically
# the plots can only display loan approval chance at either 0 or 1. I had not expected that the original "Dependents" feature would have been caught up in the one-hot encoding
# I used as it appears to be a numeric field. However it seems to have been processed as a categorical variable and therefore the model identified 3+ dependents as the 
# threshold for noticeably increased risk.

# 5. Although the other features do show some impact, credit history is still by far the dominant factor in predicting whether or not a loan will be approved. Besides credit
# history, the other features barely move the needle on loan approval rate, less than 10% for any one feature. Conversely, a positive flag on credit history jumps the success
# chance from roughly 30% to almost 80%.
