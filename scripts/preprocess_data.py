"""Raw -> interim/processed cleaned datasets, then feature datasets under data/features/."""
from flow_cast.features.feature_builder import build_and_save_features
from flow_cast.preprocessing.pipeline import run_preprocessing


def main() -> None:
    cleaned = run_preprocessing(write=True)
    features = build_and_save_features(cleaned)
    for name, df in features.items():
        print(f"data/features/{name}.csv: {len(df):,} rows")


if __name__ == "__main__":
    main()
