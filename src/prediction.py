from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.linear_model import LogisticRegression


from sklearn.metrics import confusion_matrix
from sklearn.metrics import recall_score
from sklearn.metrics import precision_score
from sklearn.metrics import f1_score
from train import X_train, X_test, y_train, y_test

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

predictions = model.predict(X_test)

print(predictions[:10])

accuracy = accuracy_score(y_test, predictions)
print(accuracy)

cm = confusion_matrix(y_test, predictions)
print(cm)

recall = recall_score(y_test, predictions)
print(recall)

precision = precision_score(y_test, predictions)
print(precision)

f1 = f1_score(y_test, predictions)
print(f1)