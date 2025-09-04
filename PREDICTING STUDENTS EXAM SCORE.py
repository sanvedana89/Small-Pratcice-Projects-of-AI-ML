import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

data = pd.read_csv("examscore.csv")
print(data.head())
X = data[['Math', 'Science', 'English']]
y = data['Total_Score']
# Training and testing subjects and total score of subject
X_train, X_test, y_train, y_test = train_test_split(X,y ,test_size=0.3, random_state=42)
model = LinearRegression()
model.fit(X_train, y_train)
predictions = model.predict(X_test)
for i in range(len(predictions)):
    print(f"Predicted: {predictions[i]:.1f}, Actual: {y_test.values[i]}")
print("All Predictions:", predictions)
print("Actual Scores:", y_test.values)
results = pd.DataFrame({
    'Math': X_test['Math'].values,
    'Science': X_test['Science'].values,
    'English': X_test['English'].values,
    'Actual_Total_Score': y_test.values,
    'Predicted_Total_Score': predictions
})
results.to_csv("predicted_vs_actual.csv")
print("Results saved to predicted_vs_actual.csv")
