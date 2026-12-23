"""UI text in each supported language."""

LANGUAGES = {"ja": "日本語", "en": "English"}

TEXT = {
    "ja": {
        "documents": "文書",
        "upload": "質問したい文書を追加",
        "loading": "{name} を読み込み中...",
        "indexed": "{count} 件を検索対象にしています",
        "ask": "質問を入力",
        "sources": "検索でヒットした箇所",
        "missing_env": "環境変数を設定してください: {names}",
        "answer_failed": "回答を生成できませんでした: {error}",
        "unknown_encoding": "文字コードを判別できません(UTF-8 または Shift_JIS に対応)",
        "no_text": "テキストを抽出できません(スキャン画像のPDFは未対応)",
        "search_documents": "文書を検索しました",
        "web_search": "Webを検索しました",
        "search_wikipedia": "Wikipediaを検索しました",
    },
    "en": {
        "documents": "Documents",
        "upload": "Add documents to ask about",
        "loading": "Reading {name}...",
        "indexed": "Documents being searched: {count}",
        "ask": "Ask a question",
        "sources": "Matching excerpts",
        "missing_env": "Set these environment variables: {names}",
        "answer_failed": "Could not generate an answer: {error}",
        "unknown_encoding": "Unknown text encoding (UTF-8 and Shift_JIS are supported)",
        "no_text": "No text could be extracted (scanned PDFs are not supported)",
        "search_documents": "Searched the documents",
        "web_search": "Searched the web",
        "search_wikipedia": "Searched Wikipedia",
    },
}


def default_language(locale: str | None) -> str:
    """Japanese for Japanese or unknown browsers, English for all others."""
    return "ja" if not locale or locale.lower().startswith("ja") else "en"
