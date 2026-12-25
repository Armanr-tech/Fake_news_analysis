import requests
from bs4 import BeautifulSoup
from main import predict_news

#ONLY ENGLISH-LANGUAGE URLS, BECAUSE THE MODEL WAS TRAINED ON A DATASET OF ENGLISH NEWS

def fetch_article_text(url):
    headers = {"User-Agent": "Mozilla/5.0"}
    response = requests.get(url, headers=headers, timeout=10)
    response.raise_for_status()

    soup = BeautifulSoup(response.text, "html.parser")

    # Grab the headline and all paragraph text
    title = soup.find("h1").get_text(strip=True) if soup.find("h1") else ""
    paragraphs = [p.get_text(" ", strip=True) for p in soup.find_all("p")]
    body = " ".join(paragraphs)

    return f"{title} {body}".strip()

if __name__ == "__main__":
    url = input("Enter article URL: ").strip()
    article_text = fetch_article_text(url)

    if not article_text:
        print("Could not extract any text from that URL.")
    else:
        print(f"\nExtracted {len(article_text)} characters. Running prediction...")
        predict_news(article_text)
