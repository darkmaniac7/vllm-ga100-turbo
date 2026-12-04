import argparse, json, re, urllib.request

ITEMS = [
    ("What is 17 * 23? Answer with the number only.", "391"),
    ("What is 144 / 12? Answer with the number only.", "12"),
    ("What is 2 to the power of 10? Answer with the number only.", "1024"),
    ("What is 987 + 654? Answer with the number only.", "1641"),
    ("What is 1000 - 357? Answer with the number only.", "643"),
    ("What is 25 * 25? Answer with the number only.", "625"),
    ("What is the square root of 169? Answer with the number only.", "13"),
    ("What is 7 factorial? Answer with the number only.", "5040"),
    ("What is 15% of 200? Answer with the number only.", "30"),
    ("What is 3 cubed? Answer with the number only.", "27"),
    ("How many days are in a leap year? Answer with the number only.", "366"),
    ("How many minutes are in 3 hours? Answer with the number only.", "180"),
    ("What is 12 * 12 * 2? Answer with the number only.", "288"),
    ("What is 81 divided by 9? Answer with the number only.", "9"),
    ("What is 1234 * 2? Answer with the number only.", "2468"),
    ("What is the capital of France? One word.", "paris"),
    ("What is the capital of Japan? One word.", "tokyo"),
    ("What is the capital of Canada? One word.", "ottawa"),
    ("What is the capital of Australia? One word.", "canberra"),
    ("What is the capital of Italy? One word.", "rome"),
    ("What is the capital of Egypt? One word.", "cairo"),
    ("What is the capital of Germany? One word.", "berlin"),
    ("What is the capital of Spain? One word.", "madrid"),
    ("What is the capital of Kenya? One word.", "nairobi"),
    ("What is the capital of Brazil? One word.", "brasilia|brasília"),
    ("What is the chemical symbol for gold? Answer with the symbol only.", "au"),
    ("What is the chemical symbol for sodium? Answer with the symbol only.", "na"),
    ("What is the chemical symbol for iron? Answer with the symbol only.", "fe"),
    ("What gas do plants absorb from the air for photosynthesis? Short answer.", "carbon dioxide|co2"),
    ("What planet is known as the Red Planet? One word.", "mars"),
    ("What is the largest planet in the solar system? One word.", "jupiter"),
    ("How many legs does a spider have? Answer with the number only.", "8|eight"),
    ("What is the boiling point of water in Celsius at sea level? Number only.", "100"),
    ("What is the freezing point of water in Fahrenheit? Number only.", "32"),
    ("Who wrote 'Romeo and Juliet'? Last name only.", "shakespeare"),
    ("Who painted the Mona Lisa? Short answer.", "leonardo|da vinci"),
    ("What is the longest river in Africa? One word.", "nile"),
    ("What is the hardest natural substance? One word.", "diamond"),
    ("How many continents are there? Number only.", "7|seven"),
    ("What is the smallest prime number? Number only.", "2"),
    ("What is the next prime after 13? Number only.", "17"),
    ("In Python, what does len('hello') return? Number only.", "5"),
    ("In Python, what is 7 // 2? Number only.", "3"),
    ("In Python, what is 7 % 3? Number only.", "1"),
    ("In Python, what is 2 ** 5? Number only.", "32"),
    ("What does HTTP status code 404 mean? Two words.", "not found"),
    ("What port does HTTPS use by default? Number only.", "443"),
    ("What port does SSH use by default? Number only.", "22"),
    ("How many bits are in a byte? Number only.", "8|eight"),
    ("What is 0x1F in decimal? Number only.", "31"),
    ("What is binary 1010 in decimal? Number only.", "10"),
    ("What is the opposite of 'hot'? One word.", "cold"),
    ("What is the plural of 'mouse'? One word.", "mice"),
    ("What color do you get by mixing blue and yellow? One word.", "green"),
    ("How many sides does a hexagon have? Number only.", "6|six"),
    ("What is the speed of light in km/s, approximately? Number only, rounded to thousands.", "300000|300,000|299792|299,792|300 000"),
    ("What year did World War II end? Number only.", "1945"),
    ("What year did humans first land on the Moon? Number only.", "1969"),
    ("What is the main language spoken in Brazil? One word.", "portuguese"),
    ("How many hours are in a week? Number only.", "168"),
]


def ask(url, model, prompt):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 24,
        "temperature": 0,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read())["choices"][0]["message"]["content"] or ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", default="bench-model")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows, ok = [], 0
    for prompt, ans in ITEMS:
        out = ask(a.url, a.model, prompt)
        norm = re.sub(r"<think>.*?</think>", "", out, flags=re.S).strip().lower()
        hit = any(alt in norm for alt in ans.split("|"))
        ok += hit
        rows.append({"prompt": prompt, "answer": ans, "output": out, "correct": hit})
    json.dump({"accuracy": ok / len(ITEMS), "n": len(ITEMS), "rows": rows}, open(a.out, "w"), indent=1)
    print(f"QUALITY {a.out}: {ok}/{len(ITEMS)} = {ok / len(ITEMS):.3f}")


if __name__ == "__main__":
    main()
