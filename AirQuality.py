# Transcribed from the Jupyter notebook screenshots (Figures 4.3.1 - 4.3.13).
# Cells are separated with "# %%" so this can also be opened as a notebook in VS Code / Spyder.

# %% Fig 4.3.1 - import packages and classes
import os
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn import svm
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn_extensions.extreme_learning_machines import elm
from keras.models import Sequential, load_model
from keras.layers import Dense, LSTM, Dropout, Bidirectional
from keras.callbacks import ModelCheckpoint

from GAKELM import GeneticELMRegressor  # genetic algorithm based ELM

# %% Fig 4.3.2 - scalers and interpolation function
np.set_printoptions(suppress=True)

sc1 = MinMaxScaler(feature_range=(0, 1))  # normalize training data
sc2 = MinMaxScaler(feature_range=(0, 1))  # normalize label data


# interpolate function to deal with missing values and outliers
def interpolate_nans(X):
    """Overwrite NaNs with column value interpolations."""
    for j in range(X.shape[1]):
        mask_j = np.isnan(X[:, j])
        X[mask_j, j] = np.interp(np.flatnonzero(mask_j),
                                 np.flatnonzero(~mask_j),
                                 X[~mask_j, j])
    return X


# %% Fig 4.3.3 - loading and displaying dataset values
dataset = pd.read_csv("Dataset/Dataset.csv")
dataset.fillna(0, inplace=True)
print(dataset)

# %% Fig 4.3.4 - date-wise SO2 visualization
plt.figure(figsize=(10, 4), dpi=100)
plt.plot(dataset.Date[0:30], dataset.SO2[0:30], color='tab:red')
plt.gca().set(title="Datewise SO2 Air Quality", xlabel='Date', ylabel="SO2 Values")
plt.xticks(rotation=90)
plt.show()

# %% Fig 4.3.5 - preprocessing: extract X and Y, interpolate, normalize
Y = dataset.values[:, 2:3]                       # label column (PM2.5)
dataset.drop(['City'], axis=1, inplace=True)     # removing irrelevant columns
dataset.drop(['Date'], axis=1, inplace=True)
dataset.drop(['PM2.5'], axis=1, inplace=True)
dataset.drop(['AQI_Bucket'], axis=1, inplace=True)
dataset = dataset.values
X = dataset[:, 3:dataset.shape[1] - 1]

# outlier and missing values removal using interpolation
X = interpolate_nans(X)

X = sc1.fit_transform(X)
Y = sc2.fit_transform(Y)
print("Normalized Training Features")
print(X)

# %% Fig 4.3.6 - train/test split and metrics function
X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=0.2)
print("Total records found in dataset = " + str(X.shape[0]))
print("Total features found in dataset = " + str(X.shape[1]))
print("80% dataset for training : " + str(X_train.shape[0]))
print("20% dataset for testing  : " + str(X_test.shape[0]))

mse = []
rmse = []


# function to calculate MSE and other metrics
def calculateMetrics(algorithm, predict, test_labels):
    predict = sc2.inverse_transform(np.abs(predict))
    test_label = sc2.inverse_transform(test_labels)
    predict = predict.ravel()
    test_label = test_label.ravel()
    mse_value = mean_squared_error(test_label, predict) / 100
    rmse_value = math.sqrt(mse_value)
    mse.append(mse_value)
    rmse.append(rmse_value)
    print(algorithm + " MSE  : " + str(mse_value))
    print(algorithm + " RMSE : " + str(rmse_value))
    plt.plot(test_label, color='red', label='Original Air Quality PM10')
    plt.plot(predict, color='green', label='Predicted Air Quality PM10')
    plt.title(algorithm + ' Air Quality Prediction')
    plt.xlabel('Test Data')
    plt.ylabel('Predicted Air Quality')
    plt.legend()
    plt.show()


# %% Fig 4.3.7 - train existing SVR algorithm
svm_cls = svm.SVR()
svm_cls.fit(X_train, y_train.ravel())
predict = svm_cls.predict(X_test)
predict = predict.reshape(-1, 1)
calculateMetrics("Existing SVR", predict, y_test)

# %% Fig 4.3.8 - propose GA-KELM
elm = GeneticELMRegressor()           # creating object of genetic ELM class
elm.fit(X_train, y_train)             # train genetic ELM on training data
predict = elm.predict(X_test)         # perform prediction on test data
calculateMetrics("Propose GA-KELM", predict, y_test)

# %% Fig 4.3.9 / 4.3.10 - Extension BiLSTM
X_train1 = np.reshape(X_train, (X_train.shape[0], X_train.shape[1], 1))
X_test1 = np.reshape(X_test, (X_test.shape[0], X_test.shape[1], 1))

extension = Sequential()
# adding BiLSTM
extension.add(Bidirectional(LSTM(units=50,
                                 input_shape=(X_train1.shape[1], X_train1.shape[2]),
                                 return_sequences=True)))
extension.add(Dropout(0.5))
# adding another layer to filter data
extension.add(Bidirectional(LSTM(units=50, return_sequences=True)))
extension.add(Dropout(0.5))
# adding another layer
extension.add(Bidirectional(LSTM(units=50, return_sequences=True)))
extension.add(Dropout(0.5))
extension.add(Bidirectional(LSTM(units=50)))
extension.add(Dropout(0.5))
extension.add(Dense(units=1))
extension.compile(optimizer='adam', loss='mean_squared_error')

os.makedirs('model', exist_ok=True)
if os.path.exists('model/extension_weights.hdf5') == False:
    model_check_point = ModelCheckpoint(filepath='model/extension_weights.hdf5',
                                        verbose=1, save_best_only=True)
    extension.fit(X_train1, y_train, epochs=250, batch_size=4,
                  validation_data=(X_test1, y_test),
                  callbacks=[model_check_point])
else:
    extension = load_model('model/extension_weights.hdf5')

predict = extension.predict(X_test1)
calculateMetrics("Extension BI-LSTM", predict, y_test)

# %% Fig 4.3.11 - comparison graph
df = pd.DataFrame([['SVR', 'MSE', mse[0]], ['SVR', 'RMSE', rmse[0]],
                   ['Propose GA-KELM', 'MSE', mse[1]], ['Propose GA-KELM', 'RMSE', rmse[1]],
                   ['Extension BI-LSTM', 'MSE', mse[2]], ['Extension BI-LSTM', 'RMSE', rmse[2]]],
                  columns=['Parameters', 'Algorithms', 'Value'])
df.pivot(index="Parameters", columns="Algorithms", values="Value").plot(kind='bar')
plt.title("Existing SVM, Propose GA-KELM & Extension BI-LSTM Performance Graph")
plt.show()

# %% Fig 4.3.12 - tabular performance
columns = ["Algorithm Name", "MSE", "RMSE"]
values = []
algorithm_names = ["Existing SVR", "Propose GA-KELM", "Extension BI-LSTM"]
for i in range(len(algorithm_names)):
    values.append([algorithm_names[i], mse[i], rmse[i]])
temp = pd.DataFrame(values, columns=columns)
print(temp)

# %% Fig 4.3.13 - predict air quality on test data using extension BiLSTM
dataset = pd.read_csv("Dataset/testData.csv")
dataset.fillna(0, inplace=True)
dataset.drop(['City'], axis=1, inplace=True)     # removing irrelevant columns
dataset.drop(['Date'], axis=1, inplace=True)
dataset.drop(['PM2.5'], axis=1, inplace=True)
dataset.drop(['AQI_Bucket'], axis=1, inplace=True)
dataset = dataset.values
X = dataset[:, 3:dataset.shape[1] - 1]

# outlier and missing values removal using interpolation
X = interpolate_nans(X)
X1 = sc1.transform(X)
X1 = np.reshape(X1, (X1.shape[0], X1.shape[1], 1))
predict = extension.predict(X1)  # perform air quality prediction using extension BiLSTM object
predict = sc2.inverse_transform(predict)
for i in range(len(predict)):
    print("Test Data = " + str(X[i]) + "=====> Predicted Air Quality : " + str(predict[i, 0]))
