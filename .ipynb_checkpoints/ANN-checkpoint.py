from keras.models import Sequential
from keras.layers import Dense
from sklearn.preprocessing import StandardScaler

# Scale the data
sc = StandardScaler()
X_train_scaled = sc.fit_transform(X_train)
X_test_scaled = sc.transform(X_test)

# Build ANN model
ann = Sequential()
ann.add(Dense(units=16, activation='relu', input_dim=X_train.shape[1]))
ann.add(Dense(units=8, activation='relu'))
ann.add(Dense(units=1, activation='sigmoid'))

# Compile the model
ann.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# Train the model
ann.fit(X_train_scaled, y_train, batch_size=100, epochs=100, validation_split=0.2)

# Save the model
ann.save('ann_model.h5')

from keras.models import load_model
import numpy as np

# Load the model
classifier = load_model('ann_model.h5')

def predict_exit(sample_value):
    sample_value = np.array(sample_value)
    sample_value = sample_value.reshape(1, -1)
    sample_value = sc.transform(sample_value)
    return classifier.predict(sample_value)

# Example usage:
sample_input = X_test.iloc[0]  # pick any sample
print("Predicted value:", predict_exit(sample_input))
