from preprocess import preprocess_dataset

X, y = preprocess_dataset()

print("\nFirst five processed records:")
print(X.head())

print("\nFirst five target values:")
print(y.head())