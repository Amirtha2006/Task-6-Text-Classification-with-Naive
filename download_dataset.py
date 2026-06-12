"""
download_dataset.py — Downloads the SMS Spam Collection from UCI and saves as dataset/spam.csv
"""
import os, urllib.request, zipfile
import pandas as pd


def download_and_extract_spam_dataset():
    """Download, extract, and convert the UCI SMS Spam dataset to CSV."""
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00228/smsspamcollection.zip"
    os.makedirs("dataset", exist_ok=True)
    csv_path = "dataset/spam.csv"

    if os.path.exists(csv_path):
        print("Dataset already exists.")
        return True

    zip_path = "dataset/temp.zip"
    try:
        print(f"Downloading from {url} …")
        urllib.request.urlretrieve(url, zip_path)

        with zipfile.ZipFile(zip_path, 'r') as z:
            z.extractall("dataset")

        raw = os.path.join("dataset", "SMSSpamCollection")
        if os.path.exists(raw):
            df = pd.read_csv(raw, sep='\t', header=None, names=['label', 'message'])
            df.to_csv(csv_path, index=False)
            os.remove(raw)
            print(f"Saved {len(df)} records to {csv_path}")
        else:
            raise FileNotFoundError("SMSSpamCollection not found in zip")

        # Clean up
        if os.path.exists(zip_path):
            os.remove(zip_path)
        readme = os.path.join("dataset", "readme")
        if os.path.exists(readme):
            os.remove(readme)
        return True

    except Exception as e:
        print(f"Download failed: {e}. Creating small fallback dataset.")
        # Fallback so the app still works offline
        fallback = pd.DataFrame({
            "label": (["ham"] * 80 + ["spam"] * 20),
            "message": [
                "Hey, are you coming to the party tonight?",
                "Ok I'll be there in 10 minutes",
                "Can you pick up some groceries on the way home?",
                "Sure, what do you need?",
                "I had a great time yesterday, thanks!",
                "Don't forget our meeting tomorrow at 3pm",
                "Happy birthday! Hope you have an amazing day!",
                "Running late, be there in 20 min",
            ] * 10 + [
                "WINNER! You have been selected for a cash prize! Call 09061234567",
                "Free entry to win £1000 weekly. Text WIN to 80082",
                "URGENT: Your mobile number has won a £2000 prize. Claim NOW!",
                "Congratulations! You've won a free ticket. Call 08001234567",
            ] * 5
        })
        fallback.to_csv(csv_path, index=False)
        if os.path.exists(zip_path):
            os.remove(zip_path)
        return True


if __name__ == "__main__":
    download_and_extract_spam_dataset()
