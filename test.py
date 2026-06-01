import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
import numpy as np

try:
    # 1. Load and train the model just like before
    df = pd.read_csv('data.csv', sep=';')
    df.columns = df.columns.str.strip()
    df_cleaned = df[df['Target'] != 'Enrolled'].copy()
    df_cleaned['Target_Numeric'] = df_cleaned['Target'].map({'Dropout': 0, 'Graduate': 1})
    
    feature_cols = ['Age at enrollment', 'Curricular units 1st sem (grade)', 'Tuition fees up to date']
    X = df_cleaned[feature_cols]
    y = df_cleaned['Target_Numeric']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    model = LogisticRegression()
    model.fit(X_train, y_train)
    
    print("✨ Model is trained and standing by! ✨\n")
    
    # =========================================================================
    # TEST A NEW STUDENT HERE!
    # Format: [Age, 1st_Sem_Grade, Tuition_Fees_Up_To_Date]
    # For Tuition: 1 means Paid/Up-to-date, 0 means Unpaid/Behind
    # =========================================================================
    
    # Student A: 32 years old, failing grade (4.0 out of 20), and behind on tuition fees (0)
    student_a_data = [[32, 4.0, 0]] 
    
    # Student B: 18 years old, great grade (15.5 out of 20), and tuition fees are paid (1)
    student_b_data = [[18, 15.5, 1]]
    
    # Tell the AI to predict for Student A
    prediction_a = model.predict(student_a_data)
    # Tell the AI to calculate the exact percentage chance of dropout vs graduate
    probability_a = model.predict_proba(student_a_data)[0]
    
    # Tell the AI to predict for Student B
    prediction_b = model.predict(student_b_data)
    probability_b = model.predict_proba(student_b_data)[0]
    
    print("---------------------------------------------------------")
    print("🔮 AI PREDICTION FOR NEW CUSTOM STUDENTS:")
    print("---------------------------------------------------------")
    print(f"STUDENT A (Age 32, Grade 4.0, Fees Unpaid):")
    if prediction_a[0] == 1:
        print(f"   ➡️ RESULT: GRADUATE (Confidence: {probability_a[1]*100:.1f}%)")
    else:
        print(f"   ⚠️ RESULT: DROPOUT RISK! (Confidence: {probability_a[0]*100:.1f}%)")
        
    print(f"\nSTUDENT B (Age 18, Grade 15.5, Fees Paid):")
    if prediction_b[0] == 1:
        print(f"   ➡️ RESULT: GRADUATE! (Confidence: {probability_b[1]*100:.1f}%)")
    else:
        print(f"   ⚠️ RESULT: DROPOUT RISK (Confidence: {probability_b[0]*100:.1f}%)")

except Exception as e:
    print(f"An error occurred: {e}")