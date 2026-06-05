import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# Load dataset
data = pd.read_csv("house_price.csv")

print(data)

# Input and Output
X = data[['Area']]
y = data['Price']

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Prediction
predictions = model.predict(X_test)

print("\nPredicted Prices:")
print(predictions)

# Predict new house
new_area = pd.DataFrame({'Area': [2700]})
price = model.predict(new_area)

print("\nPredicted Price for 2700 sq.ft:")
print(price[0])

# Graph
plt.scatter(X, y)
plt.plot(X, model.predict(X))
plt.xlabel("Area")
plt.ylabel("Price")
plt.title("House Price Prediction")
plt.show
