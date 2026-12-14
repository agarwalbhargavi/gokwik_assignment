import argparse

import httpx2

MESSAGES = [
    "Where is my order #GK98213? It's been a week",
    "Please cancel my order, I ordered by mistake",
    "Paise kat gaye but order confirm nahi hua",
    "Can I change the delivery address to my office? Order GK55102",
    "Is this kurta available in XL?",
    "Received a damaged product, want a replacement",
    "hi",
]


def main() -> int:
    parser = argparse.ArgumentParser(description="Send sample messages to the classifier.")
    parser.add_argument("--url", default="http://127.0.0.1:8000/classify")
    args = parser.parse_args()

    failed = False
    with httpx2.Client(timeout=30) as client:
        for number, message in enumerate(MESSAGES, start=1):
            try:
                response = client.post(args.url, json={"message": message})
            except httpx2.RequestError as exc:
                print(f"{number}. Request failed ({type(exc).__name__}).")
                failed = True
                continue
            print(f"{number}. HTTP {response.status_code} {response.text}")
            failed |= not response.is_success
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
