from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

def randomForest(X_train, X_test, y_train, y_test):
    rf = RandomForestClassifier()
    rf.fit(X_train, y_train)
    y_pred = rf.predict(X_test)
    
    print("Random Forest Results:")
    print(confusion_matrix(y_test, y_pred))
    print(classification_report(y_test, y_pred))

randomForest(X_train, X_test, y_train, y_test)
