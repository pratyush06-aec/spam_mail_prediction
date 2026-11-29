import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn import metrics
from sklearn.feature_extraction.text import TfidfVectorizer

dataframe= pd.read_csv("D:\\spam_mail_prediction\\spam_mails.csv")

# print(dataframe.head())
# print(dataframe.tail())
# print(dataframe.isnull().sum())
# print(dataframe.isnull().sum().sum())
# print(dataframe.shape)
# print(dataframe.describe())
# print(dataframe.info())

x= dataframe.drop(["Unnamed: 0", "label_num", "label"], axis= 1)
y= dataframe["label_num"]

# print(x)
# print(y)
# print(y.value_counts())

x_train, x_test, y_train, y_test= train_test_split(x, y, test_size= 0.1, random_state=2)
# print(x_train.shape)
# print(x_test.shape)


## Now, we used to proceed with declaring all the parameters of TFidfvectorizer and then fittig-transforming the x_train and transforming the x_test.
## Tfidf vectorizes the input features and we are ready to initialize our model and proceed with training and evaluating our model and building a predictive system on it. 

