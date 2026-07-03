from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


DATA_FILE = Path("books_dataset.csv")
CLEANED_FILE = Path("cleaned_books_dataset.csv")
SUMMARY_FILE = Path("eda_summary.txt")


def load_dataset() -> pd.DataFrame:
    """Load the books dataset."""

    if not DATA_FILE.exists():
        raise FileNotFoundError(
            "books_dataset.csv was not found. "
            "Copy the CSV file into the current project folder."
        )

    return pd.read_csv(DATA_FILE, encoding="utf-8-sig")


def clean_dataset(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Clean price, rating and text columns."""

    cleaned_data = dataframe.copy()

    # Remove duplicate rows
    cleaned_data = cleaned_data.drop_duplicates()

    # Clean the price column and convert it into numbers
    cleaned_data["Price"] = (
        cleaned_data["Price"]
        .astype(str)
        .str.replace(",", "", regex=False)
        .str.replace(r"[^\d.]", "", regex=True)
    )

    cleaned_data["Price"] = pd.to_numeric(
        cleaned_data["Price"],
        errors="coerce"
    )

    # Convert rating words into numbers
    rating_mapping = {
        "One": 1,
        "Two": 2,
        "Three": 3,
        "Four": 4,
        "Five": 5,
    }

    cleaned_data["Rating Number"] = cleaned_data["Rating"].map(
        rating_mapping
    )

    # Remove extra spaces from text columns
    text_columns = [
        "Book Name",
        "Rating",
        "Availability",
        "Book Link",
    ]

    for column in text_columns:
        if column in cleaned_data.columns:
            cleaned_data[column] = (
                cleaned_data[column]
                .astype(str)
                .str.strip()
            )

    return cleaned_data


def generate_analysis(
    original_data: pd.DataFrame,
    cleaned_data: pd.DataFrame
) -> list[str]:
    """Generate the main EDA findings."""

    missing_values = original_data.isnull().sum()
    duplicate_count = original_data.duplicated().sum()

    valid_prices = cleaned_data.dropna(subset=["Price"])

    total_books = len(cleaned_data)
    average_price = valid_prices["Price"].mean()
    median_price = valid_prices["Price"].median()

    highest_price_row = valid_prices.loc[
        valid_prices["Price"].idxmax()
    ]

    lowest_price_row = valid_prices.loc[
        valid_prices["Price"].idxmin()
    ]

    most_common_rating = cleaned_data["Rating"].mode().iloc[0]

    average_price_by_rating = (
        cleaned_data.groupby("Rating Number")["Price"]
        .mean()
        .sort_index()
    )

    correlation_data = cleaned_data[
        ["Price", "Rating Number"]
    ].dropna()

    if len(correlation_data) > 1:
        price_rating_correlation = correlation_data.corr().iloc[0, 1]
    else:
        price_rating_correlation = 0

    analysis_lines = [
        "CODEALPHA BOOKS EXPLORATORY DATA ANALYSIS",
        "=" * 45,
        "",
        "1. DATASET STRUCTURE",
        f"Total rows before cleaning: {len(original_data)}",
        f"Total rows after cleaning: {total_books}",
        f"Total columns: {len(original_data.columns)}",
        f"Column names: {', '.join(original_data.columns)}",
        "",
        "2. DATA QUALITY",
        f"Duplicate rows found: {duplicate_count}",
        "Missing values:",
        missing_values.to_string(),
        "",
        "3. PRICE ANALYSIS",
        f"Average book price: £{average_price:.2f}",
        f"Median book price: £{median_price:.2f}",
        (
            "Highest-priced book: "
            f"{highest_price_row['Book Name']} "
            f"(£{highest_price_row['Price']:.2f})"
        ),
        (
            "Lowest-priced book: "
            f"{lowest_price_row['Book Name']} "
            f"(£{lowest_price_row['Price']:.2f})"
        ),
        "",
        "4. RATING ANALYSIS",
        f"Most common rating: {most_common_rating}",
        "",
        "Average price by rating:",
        average_price_by_rating.to_string(),
        "",
        "5. RELATIONSHIP ANALYSIS",
        (
            "Correlation between price and rating: "
            f"{price_rating_correlation:.3f}"
        ),
        "",
        "6. CONCLUSION",
        (
            "The dataset was inspected for missing values, duplicates, "
            "price patterns and rating patterns."
        ),
        (
            "Book prices vary across the dataset, and the relationship "
            "between price and rating can be understood using the "
            "calculated correlation and visualizations."
        ),
    ]

    return analysis_lines


def create_charts(dataframe: pd.DataFrame) -> None:
    """Create and save EDA charts."""

    # Chart 1: Rating distribution
    rating_counts = (
        dataframe["Rating Number"]
        .value_counts()
        .sort_index()
    )

    plt.figure(figsize=(8, 5))
    rating_counts.plot(kind="bar")
    plt.title("Distribution of Book Ratings")
    plt.xlabel("Rating")
    plt.ylabel("Number of Books")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig("rating_distribution.png", dpi=300)
    plt.close()

    # Chart 2: Price distribution
    plt.figure(figsize=(8, 5))
    dataframe["Price"].dropna().plot(
        kind="hist",
        bins=10,
        edgecolor="black"
    )
    plt.title("Distribution of Book Prices")
    plt.xlabel("Price (£)")
    plt.ylabel("Number of Books")
    plt.tight_layout()
    plt.savefig("price_distribution.png", dpi=300)
    plt.close()

    # Chart 3: Average price by rating
    average_price_by_rating = (
        dataframe.groupby("Rating Number")["Price"]
        .mean()
        .sort_index()
    )

    plt.figure(figsize=(8, 5))
    average_price_by_rating.plot(kind="bar")
    plt.title("Average Book Price by Rating")
    plt.xlabel("Rating")
    plt.ylabel("Average Price (£)")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig("average_price_by_rating.png", dpi=300)
    plt.close()


def main() -> None:
    """Run the complete EDA process."""

    try:
        original_data = load_dataset()
    except FileNotFoundError as error:
        print(error)
        return

    print("Dataset loaded successfully!")

    print("\nFirst five rows:")
    print(original_data.head())

    print("\nDataset information:")
    original_data.info()

    cleaned_data = clean_dataset(original_data)

    cleaned_data.to_csv(
        CLEANED_FILE,
        index=False,
        encoding="utf-8-sig"
    )

    analysis_lines = generate_analysis(
        original_data,
        cleaned_data
    )

    analysis_text = "\n".join(analysis_lines)

    SUMMARY_FILE.write_text(
        analysis_text,
        encoding="utf-8"
    )

    create_charts(cleaned_data)

    print("\n" + analysis_text)

    print("\nEDA completed successfully!")
    print(f"Cleaned dataset saved as: {CLEANED_FILE}")
    print(f"EDA summary saved as: {SUMMARY_FILE}")
    print("Charts saved successfully:")
    print("- rating_distribution.png")
    print("- price_distribution.png")
    print("- average_price_by_rating.png")


if __name__ == "__main__":
    main()