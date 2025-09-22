from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display

#create lists to be used for a dataframe table later
trees = [3, 10, 30, 100, 300]
train_errors = []   # misclassification errors on training set
test_errors  = []  # misclassification errors on test set

#create lists for training and test data sets. The first on the list is the description
datasets = [
    "MADELON",
    "Gisette",
    "hill-valley",
    "satimage",
]
X_trains = [
    "data/MADELON/madelon_train.data",
    "data/Gisette/gisette_train.data",
    "data/hill-valley/X.dat",
    "data/satimage/X.dat",
]
y_trains = [
    "data/MADELON/madelon_train.labels",
    "data/Gisette/gisette_train.labels",
    "data/hill-valley/Y.dat",
    "data/satimage/Y.dat",
]
X_tests = [
    "data/MADELON/madelon_valid.data",
    "data/Gisette/gisette_valid.data",
    "data/hill-valley/Xtest.dat",
    "data/satimage/Xtest.dat",
]
y_tests = [
    "data/MADELON/madelon_valid.labels",
    "data/Gisette/gisette_valid.labels",
    "data/hill-valley/Ytest.dat",
    "data/satimage/Ytest.dat",
]

for i in range(1,3): #len(datasets)

    #handle value error on wilt data set
    if datasets[i] != "wilt":
        #load training and test data
        X_train = np.loadtxt(X_trains[i], dtype=str)
        y_train = np.loadtxt(y_trains[i], dtype=str)
        X_test = np.loadtxt(X_tests[i], dtype=str)
        y_test = np.loadtxt(y_tests[i], dtype=str)

    else:
        # read .csv file properly
        X_train = pd.read_csv(X_trains[i], header=None)
        y_train = np.loadtxt(y_trains[i], dtype=str)
        X_test = pd.read_csv(X_tests[i], header=None)
        y_test = np.loadtxt(y_tests[i], dtype=str)

    for tree in trees:

        # create instance of random forest
        rf = RandomForestClassifier(
            n_estimators=tree,
            criterion='entropy',
            max_features=22,
        )

        #fit training data
        rf.fit(X_train, y_train)

        #make prediction on training set
        y_pred_train = rf.predict(X_train)

        #make prediction on test set
        y_pred_test = rf.predict(X_test)

        #calculate misclassification error on training set
        error_train = 1 - accuracy_score(y_train, y_pred_train)

        #calculate misclassification error on test set
        error_test = 1 - accuracy_score(y_test, y_pred_test)

        #append test scores to lists
        train_errors.append(error_train)
        test_errors.append(error_test)

    # Build dataframe
    df = pd.DataFrame({
        "# of Trees": trees,
        "Training Misclassification Error": train_errors,
        "Test Misclassification Error": test_errors
    })

    # Add a new field with the same dataset value everywhere
    df["Dataset"] = datasets[i]

    # plot dataframe
    plt.figure()
    plt.plot(df['# of Trees'], df['Training Misclassification Error'], marker="x", label="Training Misclassification Error")
    plt.plot(df['# of Trees'], df['Test Misclassification Error'], marker="o", label="Test Misclassification Error")

    #add labels
    plt.xlabel("# of Trees")
    plt.ylabel("Misclassification Error")
    plt.title(f"{datasets[i]} Training vs Test Misclassification Error by # of Trees")
    plt.legend()

    plt.show()
    display(df)

    #clear list before loop ends
    trees.clear()
    train_errors.clear()
    test_errors.clear()

    # determine the minimum test error
    index = df["Test Misclassification Error"].idxmin()
    trees_min_test_error = df.loc[index, "# of Trees"]
    min_test_error = df.loc[index, "Test Misclassification Error"]
    print(f"Minimum test error: {min_test_error}")
    print(f"# of Trees: {trees_min_test_error}")
