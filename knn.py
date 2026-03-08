#-------------------------------------------------------------------------
# AUTHOR: Daniel Caceres
# FILENAME: knn.py
# SPECIFICATION: Computes the Leave-One-Out Cross-Validation (LOO-CV) error rate for a
#                1-Nearest Neighbor classifier using Euclidean distance on an email spam/ham
#                classification dataset with 20 word-frequency features.
# FOR: CS 4210- Assignment #2
# TIME SPENT: 2 hours
#-----------------------------------------------------------*/

#IMPORTANT NOTE: YOU ARE ALLOWED TO USE ANY PYTHON LIBRARY TO COMPLETE THIS PROGRAM

#Importing some Python libraries
from sklearn.neighbors import KNeighborsClassifier
import pandas as pd

#Reading the data in a csv file using pandas
db = []
df = pd.read_csv('email_classification.csv')
for _, row in df.iterrows():
    db.append(row.tolist())

errors = 0

#Loop your data to allow each instance to be your test set
for i, test_instance in enumerate(db):

    #Add the training features to the 20D array X removing the instance that will be used for testing in this iteration.
    #For instance, X = [[1, 2, 3, 4, 5, ..., 20]].
    #Convert each feature value to float to avoid warning messages
    #--> add your Python code here
    X = [[float(db[j][k]) for k in range(20)] for j in range(len(db)) if j != i]

    #Transform the original training classes to numbers and add them to the vector Y.
    #Do not forget to remove the instance that will be used for testing in this iteration.
    #For instance, Y = [1, 2, ,...].
    #Convert each feature value to float to avoid warning messages
    #--> add your Python code here
    Y = [1.0 if db[j][20] == 'ham' else 2.0 for j in range(len(db)) if j != i]

    #Store the test sample of this iteration in the vector testSample
    #--> add your Python code here
    testSample = [float(test_instance[k]) for k in range(20)]

    #Fitting the knn to the data using k = 1 and Euclidean distance (L2 norm)
    #--> add your Python code here
    clf = KNeighborsClassifier(n_neighbors=1, p=2)
    clf.fit(X, Y)

    #Use your test sample in this iteration to make the class prediction. For instance:
    #class_predicted = clf.predict([[1, 2, 3, 4, 5, ..., 20]])[0]
    #--> add your Python code here
    class_predicted = clf.predict([testSample])[0]

    #Compare the prediction with the true label of the test instance to start calculating the error rate.
    #--> add your Python code here
    true_label = 1.0 if test_instance[20] == 'ham' else 2.0
    if class_predicted != true_label:
        errors += 1

#Print the error rate
#--> add your Python code here
print(f"LOO-CV error rate: {errors / len(db):.2f}")
