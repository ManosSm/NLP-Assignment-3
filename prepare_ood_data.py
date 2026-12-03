import pickle
from collections import Counter
from datasets import load_dataset


def save_dataset(examples, filename):
    # Load original SST-2 cross-validation structure
    with open("data/cross_validation_sets.pkl", "rb") as f:
        cv_sets = pickle.load(f)

    # Replace validation data with the OOD dataset
    for fold in cv_sets[0]:
        cv_sets[0][fold]["validation"] = examples

    with open(filename, "wb") as f:
        pickle.dump(cv_sets, f)

    print("\nSaved:", filename)
    print("Total examples:", len(examples))
    print("Label distribution:", Counter(y for _, y in examples))


# AMAZON POLARITY

amazon = load_dataset(
    "fancyzhx/amazon_polarity",
    split="test"
)

amazon = amazon.shuffle(seed=0).select(range(12000))

amazon_examples = [
    (x["content"], x["label"])
    for x in amazon
]

save_dataset(
    amazon_examples,
    "data/amazon_polarity_12000.pkl"
)


# TWEETEVAL

tweets = load_dataset(
    "cardiffnlp/tweet_eval",
    "sentiment",
    split="test"
)

tweet_examples = [
    (x["text"], 0 if x["label"] == 0 else 1)
    for x in tweets
    if x["label"] in (0, 2)
]

save_dataset(
    tweet_examples,
    "data/tweet_eval_binary.pkl"
)
