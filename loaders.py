from langchain_community.document_loaders import WebBaseLoader, SpiderLoader

DEFAULT_URL = "https://www.gamekee.com/zsca2/second/122221"


def load_docs(url: str = DEFAULT_URL):
    """Load documents using WebBaseLoader (current default)."""
    loader = WebBaseLoader(url)
    return loader.load()


def load_docs_spider(api_key: str, url: str = DEFAULT_URL):
    """Optional: Load documents using SpiderLoader (not used by default)."""
    loader = SpiderLoader(
        api_key=api_key,
        url=url,
        mode="crawl",
        params={
            "return_format": "Markdown",
            "readability": True,
            "limit": 1,
            "depth": 5,
            "lite_mode":True
        },
    )
    return loader.load()