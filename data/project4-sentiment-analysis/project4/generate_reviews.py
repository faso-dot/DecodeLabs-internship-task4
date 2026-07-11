"""
Generates a synthetic product-review dataset for Project 4 (NLP & Sentiment Analysis).

Why synthetic: the provided e-commerce dataset (Dataset_for_Data_Analytics.xlsx) is
order-level transactional data with no review/text column, so it cannot be used
for text classification directly. This script builds realistic reviews using the
actual product catalog from that dataset (Monitor, Phone, Tablet, Chair, Printer,
Laptop, Desk) so the sentiment-analysis exercise stays contextually tied to the
Project 3 e-commerce data, while being explicit that the text itself is generated.
"""
import random
import pandas as pd

random.seed(42)

PRODUCTS = ["Monitor", "Phone", "Tablet", "Chair", "Printer", "Laptop", "Desk"]

POSITIVE_TEMPLATES = [
    "This {p} is absolutely amazing, I love it!",
    "Great {p}, works perfectly and arrived early.",
    "I am very happy with this {p}, highly recommend it.",
    "The {p} exceeded my expectations, excellent build quality.",
    "Fantastic {p}! Fast shipping and works exactly as described.",
    "Best {p} I have ever purchased, worth every rupee.",
    "The {p} is not disappointing at all, really solid performance.",
    "Superb {p}, easy to set up and very reliable.",
    "I'm impressed with this {p}, the quality is outstanding.",
    "Wonderful experience with this {p}, will buy again.",
    "The {p} works great and looks even better in person.",
    "Excellent value for money, this {p} is fantastic.",
    "Really pleased with the {p}, no complaints whatsoever.",
    "The {p} is sturdy, well-designed, and performs beautifully.",
    "Top-notch {p}, customer service was helpful too.",
    "This {p} is not bad, actually it's genuinely great.",
    "Loved the {p} from the moment I unboxed it.",
    "The {p} works flawlessly, couldn't ask for more.",
    "Impressive {p}, exactly what I needed.",
    "Happy customer here, the {p} is well worth it!",
]

NEGATIVE_TEMPLATES = [
    "This {p} is terrible, I regret buying it.",
    "Awful {p}, stopped working within a week.",
    "I am not happy with this {p} at all.",
    "The {p} did not meet my expectations, poor build quality.",
    "Terrible experience, the {p} arrived damaged.",
    "Worst {p} I have ever purchased, waste of money.",
    "The {p} is not good, very disappointing performance.",
    "Bad {p}, difficult to set up and unreliable.",
    "I'm disappointed with this {p}, the quality is subpar.",
    "Horrible experience with this {p}, will not buy again.",
    "The {p} barely works and looks cheap in person.",
    "Poor value for money, this {p} is a letdown.",
    "Really unhappy with the {p}, many complaints so far.",
    "The {p} is flimsy, badly designed, and performs poorly.",
    "Bad {p}, customer service was unhelpful too.",
    "This {p} is not great, actually it's quite bad.",
    "Regretted the {p} from the moment I unboxed it.",
    "The {p} constantly malfunctions, so frustrating.",
    "Underwhelming {p}, not what I needed at all.",
    "Unhappy customer here, the {p} is not worth it!",
]

NEUTRAL_NOISE_SUFFIXES = [
    "", " <br> Delivered on time.", "!!!", " Would consider other brands next time.",
    " Packaging was fine.", " Ordered in size M.", "", " 5 stars." , " 1 star.",
]


def generate_reviews(n_per_class=150):
    rows = []
    for _ in range(n_per_class):
        p = random.choice(PRODUCTS)
        template = random.choice(POSITIVE_TEMPLATES)
        suffix = random.choice(NEUTRAL_NOISE_SUFFIXES)
        text = template.format(p=p.lower()) + suffix
        rows.append({"review_text": text, "product": p, "sentiment": "Positive"})

    for _ in range(n_per_class):
        p = random.choice(PRODUCTS)
        template = random.choice(NEGATIVE_TEMPLATES)
        suffix = random.choice(NEUTRAL_NOISE_SUFFIXES)
        text = template.format(p=p.lower()) + suffix
        rows.append({"review_text": text, "product": p, "sentiment": "Negative"})

    df = pd.DataFrame(rows).sample(frac=1, random_state=42).reset_index(drop=True)
    return df


if __name__ == "__main__":
    df = generate_reviews(n_per_class=150)
    df.to_csv("data/product_reviews.csv", index=False)
    print(df["sentiment"].value_counts())
    print(df.shape)
    print(df.head())
