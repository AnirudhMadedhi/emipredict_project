# generate_synthetic_dataset.py
# Generates a synthetic EMI dataset with 22+ features and two targets.
import argparse
import numpy as np
import pandas as pd
from pathlib import Path

def random_choice_weighted(options, probs, size):
    return np.random.choice(options, size=size, p=probs)

def main(out_path, nrows=400000, seed=42):
    np.random.seed(seed)
    age = np.random.randint(25, 61, size=nrows)
    gender = random_choice_weighted(['Male','Female'], [0.7,0.3], nrows)
    marital_status = random_choice_weighted(['Single','Married'], [0.45,0.55], nrows)
    education = random_choice_weighted(['High School','Graduate','Post Graduate','Professional'], [0.25,0.45,0.25,0.05], nrows)
    monthly_salary = np.round(np.random.normal(loc=50000, scale=20000, size=nrows)).clip(15000,200000)
    employment_type = random_choice_weighted(['Private','Government','Self-employed'], [0.7,0.15,0.15], nrows)
    years_of_employment = np.round(np.abs(np.random.normal(loc=6, scale=4, size=nrows))).astype(int).clip(0,40)
    company_type = random_choice_weighted(['Startup','SME','MNC','Govt'], [0.2,0.35,0.35,0.1], nrows)
    house_type = random_choice_weighted(['Rented','Own','Family'], [0.35,0.55,0.10], nrows)
    monthly_rent = np.round(np.where(house_type=='Rented', np.random.normal(10000,4000,size=nrows), 0)).clip(0,80000)
    family_size = np.random.randint(1,7,size=nrows)
    dependents = np.random.randint(0,5,size=nrows)
    school_fees = np.round(np.random.choice([0,2000,5000,10000], size=nrows, p=[0.5,0.2,0.2,0.1]))
    college_fees = np.round(np.random.choice([0,5000,10000,20000], size=nrows, p=[0.6,0.25,0.1,0.05]))
    travel_expenses = np.round(np.random.normal(3000,1500,size=nrows)).clip(0,20000)
    groceries_utilities = np.round(np.random.normal(8000,3000,size=nrows)).clip(1000,50000)
    other_monthly_expenses = np.round(np.random.normal(3000,2000,size=nrows)).clip(0,30000)
    existing_loans = np.random.poisson(0.4, size=nrows)
    current_emi_amount = np.round(np.random.normal(8000,7000,size=nrows)).clip(0,100000)
    credit_score = np.round(np.random.normal(650,60,size=nrows)).clip(300,850).astype(int)
    bank_balance = np.round(np.random.normal(50000,40000,size=nrows)).clip(0,1000000)
    emergency_fund = np.round(np.random.normal(30000,25000,size=nrows)).clip(0,500000)
    emi_scenario = random_choice_weighted(['E-commerce','Home Appliances','Vehicle','Personal Loan','Education'], [0.2,0.2,0.2,0.2,0.2], nrows)
    requested_amount = np.round(np.where(emi_scenario=='E-commerce', np.random.uniform(10000,200000,size=nrows),
                        np.where(emi_scenario=='Home Appliances', np.random.uniform(20000,300000,size=nrows),
                        np.where(emi_scenario=='Vehicle', np.random.uniform(80000,1500000,size=nrows),
                        np.where(emi_scenario=='Personal Loan', np.random.uniform(50000,1000000,size=nrows),
                                 np.random.uniform(50000,500000,size=nrows)))))).astype(int)
    requested_tenure = np.round(np.where(emi_scenario=='E-commerce', np.random.randint(3,25,size=nrows),
                            np.where(emi_scenario=='Home Appliances', np.random.randint(6,37,size=nrows),
                            np.where(emi_scenario=='Vehicle', np.random.randint(12,85,size=nrows),
                            np.where(emi_scenario=='Personal Loan', np.random.randint(12,61,size=nrows),
                                     np.random.randint(6,49,size=nrows)))))).astype(int)
    debt_to_income = (current_emi_amount + existing_loans * 5000) / (monthly_salary + 1)
    expense_to_income = (monthly_rent + school_fees + college_fees + travel_expenses + groceries_utilities + other_monthly_expenses) / (monthly_salary + 1)
    affordability = monthly_salary * 0.5 - (current_emi_amount + (monthly_rent*0.2))
    risk_score_base = (debt_to_income * 2.5) + (1 - (credit_score - 300)/550) + (expense_to_income * 1.5) - (emergency_fund/(bank_balance+1))*0.5
    risk_score = risk_score_base + np.random.normal(0,0.5,size=nrows)
    emi_eligibility = []
    max_monthly_emi = []
    for i in range(nrows):
        r = risk_score[i]
        if r < 1.2:
            emi_eligibility.append('Eligible')
            max_emi = min(monthly_salary[i]*0.4, requested_amount[i]/max(1, requested_tenure[i])*1.2)
        elif r < 2.5:
            emi_eligibility.append('High_Risk')
            max_emi = min(monthly_salary[i]*0.25, requested_amount[i]/max(1, requested_tenure[i])*0.9)
        else:
            emi_eligibility.append('Not_Eligible')
            max_emi = min(monthly_salary[i]*0.15, requested_amount[i]/max(1, requested_tenure[i])*0.6)
        max_emi = max(500, max_emi + np.random.normal(0, 1000))
        max_monthly_emi.append(int(max_emi))
    df = pd.DataFrame({
        'age': age,
        'gender': gender,
        'marital_status': marital_status,
        'education': education,
        'monthly_salary': monthly_salary,
        'employment_type': employment_type,
        'years_of_employment': years_of_employment,
        'company_type': company_type,
        'house_type': house_type,
        'monthly_rent': monthly_rent,
        'family_size': family_size,
        'dependents': dependents,
        'school_fees': school_fees,
        'college_fees': college_fees,
        'travel_expenses': travel_expenses,
        'groceries_utilities': groceries_utilities,
        'other_monthly_expenses': other_monthly_expenses,
        'existing_loans': existing_loans,
        'current_emi_amount': current_emi_amount,
        'credit_score': credit_score,
        'bank_balance': bank_balance,
        'emergency_fund': emergency_fund,
        'emi_scenario': emi_scenario,
        'requested_amount': requested_amount,
        'requested_tenure': requested_tenure,
        'debt_to_income': debt_to_income,
        'expense_to_income': expense_to_income,
        'affordability': affordability,
        'emi_eligibility': emi_eligibility,
        'max_monthly_emi': max_monthly_emi
    })
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"Wrote {len(df)} rows to {out_path}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', default='data/emi_dataset.csv')
    parser.add_argument('--nrows', type=int, default=400000)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    main(args.out, args.nrows, args.seed)
