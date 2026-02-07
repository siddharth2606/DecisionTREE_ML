import joblib
import matplotlib.pyplot as plt


model = joblib.load("DecisionTREE_ML/src/decisionTREE.pkl")
prediction = model.predict([[47,25000]])
print(prediction)


from sklearn.tree import plot_tree
plt.figure(figsize=(50,50))
plot_tree(model) 
plt.show()

