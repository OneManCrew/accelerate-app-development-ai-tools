import os
from transformers import pipeline
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Dict

# Load environment configurations for API keys and model paths
def load_config() -> Dict[str, str]:
    """
    Load configuration from environment variables.
    Returns:
        Dict[str, str]: A dictionary containing configuration settings.
    """
    return {
        'model_name': os.getenv('MODEL_NAME', 'distilbert-base-uncased'),
        'api_key': os.getenv('API_KEY', '')
    }

def analyze_texts(texts: List[str], model_name: str) -> List[Dict[str, str]]:
    """
    Analyze a list of texts using a transformer model pipeline.
    Args:
        texts (List[str]): List of input texts to be analyzed.
        model_name (str): The name of the transformer model to use.
    Returns:
        List[Dict[str, str]]: A list of dictionaries containing the analysis results.
    """
    nlp_pipeline = pipeline('sentiment-analysis', model=model_name)
    results = []
    with ThreadPoolExecutor() as executor:
        future_to_text = {executor.submit(nlp_pipeline, text): text for text in texts}
        for future in as_completed(future_to_text):
            text = future_to_text[future]
            try:
                result = future.result()
                results.append({'text': text, 'result': result})
            except Exception as exc:
                results.append({'text': text, 'error': str(exc)})
    return results

if __name__ == "__main__":
    config = load_config()
    sample_texts = [
        "AI is revolutionizing app development.",
        "There are challenges in integrating AI effectively.",
        "The future of AI in apps looks promising."
    ]
    analysis_results = analyze_texts(sample_texts, config['model_name'])
    for result in analysis_results:
        print(result)