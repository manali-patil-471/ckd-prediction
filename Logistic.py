from sklearn.linear_model import LogisticRegression

def logisticRegression(X_train, X_test, y_train, y_test):
    lr = LogisticRegression(max_iter=200)
    lr.fit(X_train, y_train)
    y_pred = lr.predict(X_test)
    
    print("Logistic Regression Results:")
    print(confusion_matrix(y_test, y_pred))
    print(classification_report(y_test, y_pred))

logisticRegression(X_train, X_test, y_train, y_test)