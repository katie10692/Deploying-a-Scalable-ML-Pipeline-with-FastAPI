# Model Card

For additional information see the Model Card paper: https://arxiv.org/pdf/1810.03993.pdf

## Model Details: 
This model is a 'RandomForestClassifier' trained in Python using scikit-learn to predict whether an individual earns more than $50,000 per year ('>50K') or $5,000 or less ('<=50K') based on demographic and employment attributes. Categorical features ('workclass', 'education', 'marital-status', 'occupation', 'relationship', 'race', 'sex', and 'native-country') are encoded with 'OneHotEncoder', and the targetcolumn ('salary') is encoded with 'LabelBinarizer'.

## Intended Use:
This model is intended for educational and exploratory analysis of income classification on tabular census data as part of the Udacity Machine Learning DevOps project. It is not intended for production decision-making,  lending, hiring, or other high-stakes applications affecting individuals.

## Training Data:
The model was trained on Census Income dataset ('data/census.csv'), which contains 32,561 rows and 15 columns. The data was loaded with 'skipinitialspace=True' and split into an 80% training set and a 20% test set using 'train_test_split' with 'random_state=42'.

## Evaluation Data:
The model was evaluated on the held-out 20% test split generated from 'data/census.csv'. In addition to overall evaluation, performance was measured across individual slices of every categorical feature ('workclass', 'education', 'marital-status', 'occupation', 'relationship', 'race', 'sex', and 'native-country'), with results recorded in 'slice_out.txt'.

## Metrics:
The model is evaluated using presision, recall, and F1 score ('fbeta_score' with 'beta=1'). On the full test set, the model achieved the following preformance:
- Precision: 0.7419
- Recall: 0.6384
- F1: 0.6863

Preformance varies across categorical slices. For example, on the 'workclass' slices:
- 'Private' (Count: 4,578): Precision 0.7376 | Recall 0.6404 | F1 0.6856
- 'Self-emp-not-inc' (Count: 498):Precision 0.7064 | Recall 0.0.4904 | F1 0.5789
- 'Local-gov' (Count: 387): Precision 0.7576 | Recall 0.6818 | F1 0.7177
- 'State-gov' (Count: 254): Precision 0.7424 | Recall 0.6712 | F1 0.7050
- "Federal-gov' (Count: 191): Precision 0.7971 | Recall 0.7857 | F1 0.7914
- '?' (Count: 389): Precision 0.6538 | Recall 0.4048 | F1 0.5000
- 'Without-pay' (Count: 4): Precision 1.0000 | Recall 1.0000 | F1 1.0000

## Ethical Considerations:
Because the dataset includes sensitive demographic attributes such as 'race', 'sex', 'native-country', and 'education', the model can reflect or amlify historical socioeconomic biases present in the training data. Disparities in recall and precision across group mean the model should not be used for automated decisions about individuals without through fairness auditing and human oversight.

## Caveats and Recommendations:
Some categorical slices have very small sample sizes (for example, 'Without-pay' with only 4 examples in the test set), which makes their metric values unstable and not statistically reliable. Additionally, the default 'RandomForestClassifier' hyperparameters have not been tuned, and continuous features are unscaled. Before any real-world use, consider hyperparameter tuning, cross-validation, handling missing/unknown values ('?'), and preforming a formal fairness evaluation across demograpgic slices.
