from sklearn.tree import DecisionTreeClassifier

def decisionTree(X_train, X_test, y_train, y_test):
    dt = DecisionTreeClassifier()
    dt.fit(X_train, y_train)
    y_pred = dt.predict(X_test)
    
    print("Decision Tree Results:")
    print(confusion_matrix(y_test, y_pred))
    print(classification_report(y_test, y_pred))

decisionTree(X_train, X_test, y_train, y_test)