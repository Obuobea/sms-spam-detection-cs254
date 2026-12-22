"""O2 - Build a labelled set of synthetic Ghana-style scam (and genuine) messages.

Everything here is invented from templates - no real person's messages are used.
Genuine MoMo/bank/airtime messages are included as 'ham' so the model does not
just learn "mentions MoMo = spam".

Run:  python 02_local_messages.py
"""
import os
import random

import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 7
random.seed(SEED)

NAMES = ["Kwame", "Ama", "Kofi", "Abena", "Yaw", "Akosua", "Kojo", "Efua",
         "Nana", "Esi", "Kwesi", "Adwoa", "Mensah", "Owusu", "Baffour"]
NETWORKS = ["MTN", "Vodafone", "AirtelTigo", "Telecel"]
BANKS = ["GCB", "Ecobank", "Stanbic", "Fidelity", "Absa"]
PLACES = ["the library", "Madina", "Circle", "the canteen", "Aburi gardens"]
COURSES = ["CS254", "CS221", "Finance", "SQL lab"]
URLS = ["bit.ly/gh-bonus", "tinyurl.com/momo-verify", "mtn-promo.xyz/claim",
        "bank-secure-login.top/verify", "ghcard-update.info/id"]


def phone():
    return "0" + random.choice(["24", "54", "55", "20", "50", "27", "26"]) + \
        "".join(random.choice("0123456789") for _ in range(7))


def fill(t):
    return t.format(
        name=random.choice(NAMES), net=random.choice(NETWORKS),
        bank=random.choice(BANKS), url=random.choice(URLS), num=phone(),
        amt=random.choice([20, 50, 100, 150, 200, 300, 500, 800, 1000]),
        prize=random.choice([5000, 10000, 20000, 50000, 100000]),
        fee=random.choice([10, 20, 30, 50, 100]),
        bal=random.randint(5, 900), gb=random.choice([2, 5, 10, 20]),
        tid=random.randint(10**10, 10**11 - 1),
        place=random.choice(PLACES), time=random.choice(["2pm", "5pm", "9am", "6:30pm"]),
        course=random.choice(COURSES), date=random.choice(["Friday", "30/11", "Monday"]),
    )


SPAM = [
    "Confirmed. You have received GHS{amt}.00 from {name}. Please reverse the amount sent in error to {num} immediately.",
    "Hello, I mistakenly sent GHS{amt} to your MoMo number. Kindly return it to {num}. God bless you.",
    "CONGRATULATIONS! You have won GHS{prize} in the {net} promo. Call {num} to claim your prize now.",
    "Your MoMo account has been suspended. Send your PIN to {num} to reactivate within 24hrs.",
    "{bank} ALERT: unusual activity on your account. Verify your details at {url} or your account will be blocked.",
    "Dear customer you qualify for a GHS{amt} loan with no collateral. Pay GHS{fee} processing fee to {num} to receive funds.",
    "Free {gb}GB data! Click {url} to claim your {net} bonus before midnight.",
    "Urgent job offer: earn GHS{amt} weekly from home. WhatsApp {num} with your name and ID.",
    "Your SIM will be deactivated today. Update your Ghana Card details at {url}.",
    "Dear {name}, you have been selected for a {net} cash gift of GHS{prize}. Send GHS{fee} registration fee to {num}.",
    "Pls my brother I sent GHS{amt} to the wrong number, it is {name} funeral money. Please send it back to {num}.",
    "{net} MoMo: your wallet is limited. Dial the number {num} and give the agent your PIN to unlock.",
]

HAM = [
    "Cash In received for GHS{amt}.00 from {name}. Current Balance: GHS{bal}. Transaction ID: {tid}.",
    "You have sent GHS{amt}.00 to {name} {num}. Fee charged GHS0.{fee}. Your new balance is GHS{bal}. Transaction ID: {tid}",
    "Hi {name}, are we still meeting at {place} at {time}?",
    "Your {bank} statement for the month is ready. Log in to the official app to view it.",
    "Please buy some tomatoes and onions on your way home.",
    "Reminder: {course} lecture moved to {time} tomorrow. Bring your laptop.",
    "Your data bundle of {gb}GB expires on {date}. Dial *138# to renew.",
    "Thanks for the money, I received it. I will pay you back on {date}.",
    "Mum says dinner is ready, come home before 7.",
    "Your airtime top-up of GHS{amt} was successful. Balance GHS{bal}.",
    "Payment received for GHS{amt}.00 from {name}. Available balance: GHS{bal}. Ref: {tid}.",
    "Hey {name}, can you send me the notes for {course}? Thanks.",
]


def generate(templates, n):
    out = set()
    while len(out) < n:
        out.add(fill(random.choice(templates)))
    return sorted(out)


def main():
    random.seed(SEED)
    spam_test_tmpl = set(random.sample(range(len(SPAM)), 3))
    ham_test_tmpl = set(random.sample(range(len(HAM)), 3))

    def collect(templates, test_tmpl, n_train, n_test):
        train, test, seen = [], [], set()
        while len(train) < n_train or len(test) < n_test:
            i = random.randrange(len(templates))
            m = fill(templates[i])
            if m in seen:
                continue
            seen.add(m)
            if i in test_tmpl:
                if len(test) < n_test:
                    test.append(m)
            else:
                if len(train) < n_train:
                    train.append(m)
        return train, test

    spam_train, spam_test = collect(SPAM, spam_test_tmpl, 136, 34)
    ham_train, ham_test = collect(HAM, ham_test_tmpl, 96, 24)

    train = pd.DataFrame({"text": spam_train + ham_train,
                          "y": [1] * len(spam_train) + [0] * len(ham_train)})
    test = pd.DataFrame({"text": spam_test + ham_test,
                         "y": [1] * len(spam_test) + [0] * len(ham_test)})
    train["label"] = train["y"].map({1: "spam", 0: "ham"})
    test["label"] = test["y"].map({1: "spam", 0: "ham"})
    df = pd.concat([train, test], ignore_index=True).sample(
        frac=1, random_state=SEED).reset_index(drop=True)

    os.makedirs("data", exist_ok=True)
    df.to_csv("data/local_all.csv", index=False)
    train.to_csv("data/local_train.csv", index=False)
    test.to_csv("data/local_test.csv", index=False)
    print(f"Local set: {len(spam_train) + len(spam_test)} spam + {len(ham_train) + len(ham_test)} ham")
    print(f"Train {len(train)} / Test {len(test)}")

if __name__ == "__main__":
    main()
