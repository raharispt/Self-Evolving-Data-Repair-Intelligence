
import numpy as np
import pandas as pd
from pathlib import Path


def generate_customer_dataset(
    number_of_records=2000,
    random_state=42
):
    rng = np.random.default_rng(random_state)

    # Generate customer features
    customer_id = np.arange(10001, 10001 + number_of_records)

    age = rng.integers(18, 70, number_of_records)

    income = rng.normal(
        loc=55000,
        scale=18000,
        size=number_of_records
    ).clip(15000, 150000)

    score = rng.normal(
        loc=650,
        scale=100,
        size=number_of_records
    ).clip(300, 900)

    visits_last_month = rng.poisson(
        lam=5,
        size=number_of_records
    )

    tenure_months = rng.integers(
        1, 73, number_of_records
    )

    support_calls = rng.poisson(
        lam=2,
        size=number_of_records
    )

    monthly_charges = rng.normal(
        loc=75,
        scale=20,
        size=number_of_records
    ).clip(15, 180)

    contract_type = rng.choice(
        ["Monthly", "One Year", "Two Year"],
        size=number_of_records,
        p=[0.55, 0.25, 0.20]
    )

    # Generate churn probability from customer features.
    # The target is generated independently of customer_id.
    contract_effect = np.select(
        [
            contract_type == "Monthly",
            contract_type == "One Year",
            contract_type == "Two Year"
        ],
        [0.9, -0.25, -0.65],
        default=0
    )

    logit = (
        -1.0
        + 0.025 * (monthly_charges - 75)
        - 0.018 * (tenure_months - 24)
        + 0.35 * support_calls
        - 0.0015 * (income - 55000)
        - 0.002 * (score - 650)
        + contract_effect
    )

    churn_probability = 1 / (1 + np.exp(-logit))

    churn = np.where(
        rng.random(number_of_records) < churn_probability,
        "Yes",
        "No"
    )

    # Assemble the dataset
    dataframe = pd.DataFrame({
        "customer_id": customer_id,
        "age": age,
        "income": income.round(2),
        "score": score.round(2),
        "visits_last_month": visits_last_month,
        "tenure_months": tenure_months,
        "support_calls": support_calls,
        "monthly_charges": monthly_charges.round(2),
        "contract_type": contract_type,
        "churn": churn
    })

    # Introduce controlled missing values in feature columns only.
    missing_columns = [
        "age",
        "income",
        "score",
        "visits_last_month",
        "monthly_charges",
        "contract_type"
    ]

    for column in missing_columns:
        missing_count = int(number_of_records * 0.03)

        missing_indices = rng.choice(
            dataframe.index,
            size=missing_count,
            replace=False
        )

        dataframe.loc[missing_indices, column] = np.nan

    # Introduce controlled numerical outliers.
    outlier_count = max(1, int(number_of_records * 0.01))

    for column, low, high in [
        ("age", 100, 120),
        ("income", 180000, 250000),
        ("monthly_charges", 250, 400)
    ]:
        outlier_indices = rng.choice(
            dataframe.index,
            size=outlier_count,
            replace=False
        )

        dataframe.loc[outlier_indices, column] = rng.uniform(
            low, high, outlier_count
        )

    return dataframe


def main():
    output_directory = Path(__file__).resolve().parent

    output_file = (
        output_directory / "large_customer_churn_dataset.csv"
    )

    dataframe = generate_customer_dataset()

    dataframe.to_csv(output_file, index=False)

    print("\n========== DATASET GENERATED ==========")

    print(f"File: {output_file}")
    print(f"Rows: {dataframe.shape[0]}")
    print(f"Columns: {dataframe.shape[1]}")
    print(f"Total cells: {dataframe.size}")

    print("\nMissing values by column:")
    print(dataframe.isnull().sum())

    print("\nChurn distribution:")
    print(dataframe["churn"].value_counts())

    print("\nChurn percentage:")
    print(
        dataframe["churn"]
        .value_counts(normalize=True)
        .mul(100)
        .round(2)
    )

    print("\nDuplicate rows:")
    print(dataframe.duplicated().sum())

    print("\nDataset preview:")
    print(dataframe.head(10).to_string(index=False))

    print("\n=======================================")


if __name__ == "__main__":
    main()
