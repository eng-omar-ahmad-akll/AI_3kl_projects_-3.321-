# ====================================================
# ML Project: Regression – Predict House Prices
# ====================================================

# 1️⃣ استيراد المكتبات
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_squared_error
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from sklearn.ensemble import VotingRegressor

# 2️⃣ إنشاء Dataset (بيانات واضحة وسهلة)
data = pd.DataFrame({
    'area': [50, 70, 100, 40, 120, 60, 90, 150, 80, 110],
    'bedrooms': [1, 2, 3, 1, 4, 2, 3, 5, 2, 4],
    'age': [5, 10, 15, 3, 20, 7, 12, 25, 8, 18],
    'price': [100000, 150000, 200000, 80000, 250000, 120000, 180000, 300000, 160000, 220000]
})

# 3️⃣ استكشاف البيانات
print("Dataset Head:\n", data.head())
sns.pairplot(data)
plt.show()

# 4️⃣ تجهيز X و y
X = data[['area','bedrooms','age']]
y = data['price']

# 5️⃣ تقسيم البيانات
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

# 6️⃣ تدريب نماذج قوية (XGBoost + LightGBM + Ensemble)
xgb_reg = XGBRegressor(n_estimators=500, learning_rate=0.05, max_depth=3)
lgb_reg = LGBMRegressor(n_estimators=500, learning_rate=0.05, max_depth=3)

ensemble_reg = VotingRegressor(estimators=[('xgb', xgb_reg), ('lgb', lgb_reg)])
ensemble_reg.fit(X_train, y_train)

# 7️⃣ التقييم
preds = ensemble_reg.predict(X_test)
rmse = np.sqrt(mean_squared_error(y_test, preds))  # حساب RMSE بدون مشاكل نسخة scikit-learn
print("\nRMSE:", rmse)

# 8️⃣ Cross Validation
cv_scores = cross_val_score(ensemble_reg, X, y, cv=5, scoring='neg_mean_squared_error')
rmse_cv = np.sqrt(-cv_scores)  # نحسب RMSE لكل جزء
print("Cross-Validation RMSE per fold:", rmse_cv)
print("Mean CV RMSE:", rmse_cv.mean())

# 9️⃣ التنبؤ على بيانات جديدة
new_data = pd.DataFrame({
    'area':[85, 130, 200],
    'bedrooms':[2, 4, 3],
    'age':[6, 22, 10]
})

predictions = ensemble_reg.predict(new_data)
print("\nPredicted Prices for New Data:", predictions)
