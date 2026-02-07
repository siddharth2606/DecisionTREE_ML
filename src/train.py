from data_loader import load_data
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib 
from mlxtend.plotting import plot_decision_regions

data = load_data("DecisionTREE_ML/data/Social_Network_ads.csv")
x = data.iloc[:,:-1]
y = data["Purchased"]

sns.scatterplot(x="Age",y="EstimatedSalary",hue="Purchased",data=data)

from sklearn.preprocessing import StandardScaler

ss= StandardScaler()
ss.fit(x) 
x = pd.DataFrame(ss.transform(x),columns = x.columns) 

from sklearn.model_selection import train_test_split
x_train, x_test, y_train, y_test = train_test_split(x,y,test_size=0.2,random_state=42)

from sklearn.tree import DecisionTreeClassifier

dc = DecisionTreeClassifier()
dc.fit(x_train,y_train)

score = dc.score(x_test,y_test)*100

joblib.dump(dc,"decisionTREE.pkl")

plot_decision_regions(x.to_numpy(),y.to_numpy(),clf = dc)
plt.show()