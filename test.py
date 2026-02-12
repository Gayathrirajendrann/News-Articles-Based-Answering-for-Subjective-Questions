import requests

api_key = "pub_5c7eddb3235e468ab9f50ba8fa61ca66"

def fetch_bbc_news():
    url = "https://newsdata.io/api/1/latest"        #https://newsdata.io/api/1/latest?apikey=pub_5c7eddb3235e468ab9f50ba8fa61ca66&domain=hindu
    params = {
    "apikey": "pub_5c7eddb3235e468ab9f50ba8fa61ca66",
    "domain":"bbc",
    #"language":"ta",
    "q":"sports",
    #"country":"IN",
    "size":5   
    
}


    try:
        response = requests.get(url, params=params, timeout=10)
        response.raise_for_status()
    except requests.exceptions.RequestException as e:
        print(f"⚠️ Request failed: {e}")
        return

    data = response.json()
    if data.get("status") != "success":
        print(f"⚠️ API Error: {data.get('results', {}).get('message')}")
        return

    articles = data.get("results", [])
    if not articles:
        print("No articles found.")
        return

    for idx, article in enumerate(articles, start=1):
        title = article.get("title", "No title")
        link = article.get("link", "")
        pub_date = article.get("pubDate", "")
        print(f"\nArticle {idx}:")
        print(f"Title: {title}")
        print(f"Published: {pub_date}")
        print(f"URL: {link}")

if __name__ == "__main__":
    fetch_bbc_news()
